# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 layer-sliced prefill: types shared by the scheduler (rivet/hol-sched) and the workers (rivet/hol-model).

hol-design.md Appendix A (Phase 1 interface contract). While a request decodes, the scheduler stages a non-final
prefill chunk of another request and, in every engine step, sends each PP stage a few layers of it to run after the
step's decode/verify batch ("slices"). The scheduler emits the SAME directive tuple to both stages; each stage runs
the directives whose ``stage`` equals its PP rank, in tuple order:

  (1) the decode/verify batch exactly as today; (2) PP isend of the decode payload; (3) for each own directive in
  order: stage 1 with ``first`` -> irecv the handoff for (req_id, chunk_id) FIRST; ``forward_slice(layer_start,
  layer_end)``; stage 0 with ``last`` -> isend the handoff (after the decode payload).

The scheduler guarantees that stage 0's ``last`` directive of a chunk and stage 1's ``first`` directive of the same
chunk are in the SAME step (so every handoff send has its receive in that step, in the same order on both sides),
that at most one chunk per stage is in flight, and that a chunk's stage-1 ``last`` directive is the only one whose
completion is reported back (``ModelRunnerOutput.ds41_slice_done``, last stage only). ``ds41_slice_aborts`` tells
both stages to drop the per-chunk state of (req_id, chunk_id); KV blocks are owned and freed by the scheduler.

Knobs (engine and workers read the same environment; default off = byte-identical to today):
  VLLM_DS41_SLICED_PREFILL=1    turn the lane on (needs PP2, sync scheduling, VLLM_DS41_FOLD_DRAFTS=1)
  VLLM_DS41_SLICE_LAYERS_S0=N   stage-0 layers per slice (default 3)
  VLLM_DS41_SLICE_LAYERS_S1=N   stage-1 layers per slice; unset/0 = the stage's first layer alone, then the rest in
                                one slice (layer 20, then 21-39 under replay)
  VLLM_DS41_SLICE_POLICY        fixed (default: the two knobs above) | adaptive: the scheduler sizes each slice from
                                the workers' measured costs (ModelRunnerOutput.ds41_slice_ms / ds41_decode_ms) so it
                                fits the stage's idle gap in the decode cycle, stretched by DECODE_KEEP:
                                budget = EMA(decode span) / KEEP - EMA(stage decode fwd) - MARGIN
  VLLM_DS41_SLICE_DECODE_KEEP   adaptive: fraction of the decode-only cycle rate kept while slicing (default 0.75;
                                1.0 = slices only fill the idle gap)
  VLLM_DS41_SLICE_MARGIN_MS     adaptive: safety margin per slice budget (default 3)

Adaptive feedback path (workers -> scheduler): every stage times its slices with CUDA events; its decode steps are
timed by the stage step timer (ds41_stage_timing, built on TP rank 0 with logging off when only this policy needs it).
The last stage reports its own samples in each ModelRunnerOutput. Stage 0's samples ride the chunk handoff as one
extra static f32[SLICE_FB_LEN] tensor (SLICE_FB_KEY, only when the policy is adaptive, on both sides), so they reach
the scheduler with up to one chunk of lag; no new p2p channel and no extra message per step.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from vllm.models.deepseek_v41 import knobs

SLICED_PREFILL_KNOB = "VLLM_DS41_SLICED_PREFILL"
SLICE_LAYERS_S0_KNOB = "VLLM_DS41_SLICE_LAYERS_S0"
SLICE_LAYERS_S1_KNOB = "VLLM_DS41_SLICE_LAYERS_S1"
DEFAULT_SLICE_LAYERS_S0 = 3
SLICE_POLICY_KNOB = "VLLM_DS41_SLICE_POLICY"
SLICE_DECODE_KEEP_KNOB = "VLLM_DS41_SLICE_DECODE_KEEP"
SLICE_MARGIN_KNOB = "VLLM_DS41_SLICE_MARGIN_MS"
SLICE_FB_KEY = "ds41_slice_fb"
SLICE_FB_LEN = 32


@dataclass(frozen=True)
class SliceDirective:
    stage: int                 # PP rank that runs it
    req_id: str
    chunk_id: int              # monotonically increasing per request
    start_pos: int             # first token position of the chunk
    num_tokens: int            # T (<= max_num_batched_tokens)
    token_ids: tuple[int, ...]  # stage 0 only (embed); () on stage 1
    block_ids: tuple[tuple[int, ...], ...]   # per KV-cache group: the request's FULL block table rows needed for [0, start_pos+T)
    layer_start: int           # absolute layer ids, within the stage's range
    layer_end: int             # exclusive
    first: bool                # first slice of this chunk on this stage (build metadata / allocate state / Engram begin_slice)
    last: bool                 # last slice on this stage (stage 0: send handoff; stage 1: report slice_done)
    n_req: int                 # request's total token count (decoder-replay N_req for this chunk)

    @property
    def key(self) -> tuple[str, int]:
        """(req_id, chunk_id): the id used by ds41_slice_done / ds41_slice_aborts."""
        return (self.req_id, self.chunk_id)

    @property
    def end_pos(self) -> int:
        return self.start_pos + self.num_tokens


# SchedulerOutput additions:  ds41_slices: tuple[SliceDirective, ...] = ()
#                             ds41_slice_aborts: tuple[tuple[str, int], ...] = ()   # (req_id, chunk_id): drop state, free nothing
# ModelRunnerOutput addition: ds41_slice_done: tuple[tuple[str, int], ...] = ()     # from the LAST stage only


def sliced_prefill_enabled() -> bool:
    """VLLM_DS41_SLICED_PREFILL (strict boolean; unset = off)."""
    return knobs.env_bool(SLICED_PREFILL_KNOB, False)


def slice_layers_s0() -> int:
    return knobs.env_int(SLICE_LAYERS_S0_KNOB, DEFAULT_SLICE_LAYERS_S0, minimum=1)


def slice_layers_s1() -> int:
    """0 = default plan (first layer alone, then the rest)."""
    return knobs.env_int(SLICE_LAYERS_S1_KNOB, 0, minimum=0)


def slice_policy() -> str:
    return knobs.env_str(SLICE_POLICY_KNOB, "fixed", choices=("fixed", "adaptive"))


def adaptive_feedback_enabled() -> bool:
    """Workers measure and report slice / decode costs (both stages must agree: it changes the handoff schema)."""
    return sliced_prefill_enabled() and slice_policy() == "adaptive"


def slice_decode_keep() -> float:
    return knobs.env_float(SLICE_DECODE_KEEP_KNOB, 0.75, minimum=0.05, maximum=1.0)


def slice_margin_ms() -> float:
    return knobs.env_float(SLICE_MARGIN_KNOB, 3.0, minimum=0.0)


def plan_layer_slices(layer_start: int, layer_end: int, per_slice: int) -> tuple[tuple[int, int], ...]:
    """Split a stage's layer range [layer_start, layer_end) into consecutive slices. ``per_slice`` > 0: slices of that
    many layers (the last may be shorter). ``per_slice`` == 0: the first layer alone, then the rest in one slice."""
    if layer_end <= layer_start:
        raise ValueError(f"empty stage layer range [{layer_start}, {layer_end})")
    if per_slice < 0:
        raise ValueError(f"per_slice must be >= 0, got {per_slice}")
    if per_slice == 0:
        if layer_end - layer_start == 1:
            return ((layer_start, layer_end),)
        return ((layer_start, layer_start + 1), (layer_start + 1, layer_end))
    return tuple((a, min(a + per_slice, layer_end)) for a in range(layer_start, layer_end, per_slice))


def for_stage(slices: Iterable[SliceDirective], stage: int) -> list[SliceDirective]:
    """The directives a PP rank runs, in emission order."""
    return [d for d in slices if d.stage == stage]

