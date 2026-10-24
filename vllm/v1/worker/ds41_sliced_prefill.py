# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 layer-sliced prefill, model/worker half (VLLM_DS41_SLICED_PREFILL=1; hol-design.md §2a + Appendix A).

While a request decodes, the scheduler stages a prefill chunk and emits ``SliceDirective`` s: each engine step a
stage runs layers [layer_start, layer_end) of its staged chunk AFTER the step's decode/verify forward and its PP isend
(the decode batch keeps its CUDA graphs; slices are eager). This module holds the per-stage state and runs the
directives:

* ``SlicedPrefillState`` (one per slot; stage 0 has one slot, later stages ``VLLM_DS41_SLICE_S1_SLOTS``, default 1):
  stream [T_max,4,5120] bf16, pre [T_max,4] f32, positions [T_max] i64, input ids, PRIVATE SharedAttnBuffers, a device
  arena that owns the chunk's attention metadata. All allocated at load_model (before the memory profile).
* ``first``: demand-KV commit of the chunk's blocks, chunk-only attention metadata built once through the runner's
  own builders (num_reqs = 1, the directive's block table) and cloned into the arena, Engram ``begin_slice`` on the
  stage that owns Engram layers. Stage 0 embeds the chunk's ids; later stages wait the handoff irecv.
* every slice: ``set_forward_context(chunk metadata, NONE)`` + ``DeepseekV41Model.forward_slice``.
* handoff (stage k ``last`` -> stage k+1): one static p2p message after the decode payload, in directive order:
  stream, pre, positions (+ kv20 ckv/ik/cand(/crc) when the stage exports source 20). Stage k+1 posts the matching
  irecv when it meets stage k's ``last`` directive in the same step (both stages see every directive), into a free
  slot; its own ``first`` (same or a later step) waits that receive.
* last stage ``last``: (req_id, chunk_id) -> ModelRunnerOutput.ds41_slice_done.
* aborts (SchedulerOutput.ds41_slice_aborts): drain pending p2p, end the Engram slice, free the slot.

VLLM_DS41_SLICE_VERIFY=1 (debug, GPU gate): at ``last`` re-run the whole chunk unsliced on this stage from a copy of its
initial state and compare the chunk's KV blocks + final stream/pre bit for bit; mismatches log
``DS41 slice verify MISMATCH ...``.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import os
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

SLICED_KNOB = "VLLM_DS41_SLICED_PREFILL"
VERIFY_KNOB = "VLLM_DS41_SLICE_VERIFY"
SLOTS_KNOB = "VLLM_DS41_SLICE_S1_SLOTS"              # slots on non-first stages (2 = receive chunk k+1 while k runs)
ARENA_KNOB = "VLLM_DS41_SLICE_MD_ARENA_MIB"          # device arena for one chunk's attention metadata
TIMING_KNOB = "VLLM_DS41_SLICE_TIMING_EVERY"         # log CUDA-event slice timings every N slices (TP rank 0), 0 = off
VERIFY_LOG_EVERY = 16                                # "verify ok" summary line every N verified chunks

HANDOFF_POSITIONS_KEY = "ds41_slice_positions"

# graphs of the attention / builder kernels bind decode-sized batches only (attention.GRAPH_MAX_T): a staged chunk
# must be larger so its eager forward never keys or lazily captures a decode graph
MIN_SLICE_TOKENS = 17


def _env_bool(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    return int(raw) if raw.strip() else default


def sliced_prefill_enabled() -> bool:
    from vllm.v1.ds41_slices import sliced_prefill_enabled as _enabled   # the knob parser the scheduler uses
    return _enabled()


def _h2d(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host -> device without a stream sync (pinned staging from the caching host allocator, which keeps the block
    alive until the async copy is done); the slice's work is queued behind the decode forward, so a pageable copy's
    implicit sync would stall the CPU for the whole decode step."""
    if device.type != "cuda":
        return t.to(device)
    return t.pin_memory().to(device, non_blocking=True)


# ------------------------------------------------------------------------------------------------ device arena
class DeviceArena:
    """Bump allocator over one byte buffer allocated at init: slice-owned copies of a chunk's metadata tensors.
    ``reset()`` per chunk; an overflow falls back to ``clone()`` (logged once)."""

    ALIGN = 256

    def __init__(self, nbytes: int, device: torch.device) -> None:
        self.buf = torch.empty((max(int(nbytes), self.ALIGN),), dtype=torch.uint8, device=device)
        self.off = 0
        self.overflowed = 0
        self._warned = False

    @property
    def nbytes(self) -> int:
        return self.buf.numel()

    def reset(self) -> None:
        self.off = 0

    def owns(self, t: torch.Tensor) -> bool:
        if t.device != self.buf.device or t.numel() == 0:
            return False
        lo = self.buf.data_ptr()
        p = t.data_ptr()
        return lo <= p < lo + self.buf.numel()

    def take(self, t: torch.Tensor) -> torch.Tensor:
        """A contiguous arena copy of ``t`` (same shape/dtype), issued on the current stream."""
        n = t.numel() * t.element_size()
        start = (self.off + self.ALIGN - 1) // self.ALIGN * self.ALIGN
        if n == 0:
            return t.new_empty(t.shape)
        if start + n > self.buf.numel() or t.device != self.buf.device:
            self.overflowed += 1
            if not self._warned:
                self._warned = True
                logger.warning("DS41 sliced prefill: metadata arena (%.1f MiB) overflow; cloning (raise %s)",
                               self.buf.numel() / 2**20, ARENA_KNOB)
            return t.clone()
        self.off = start + n
        out = self.buf[start:start + n].view(t.dtype).view(t.shape)
        out.copy_(t)
        return out


def clone_metadata(md: Any, arena: DeviceArena, memo: dict[int, Any]) -> Any:
    """Copy of one attention-metadata object whose device tensors live in the arena (tensors already in the arena are
    kept) and whose numpy arrays are private copies. Dataclasses only (the DS41 builders return dataclasses)."""
    key = id(md)
    if key in memo:
        return memo[key]
    if not dataclasses.is_dataclass(md):
        raise TypeError(f"sliced prefill: cannot clone attention metadata of type {type(md).__name__}")
    fields = {}
    for f in dataclasses.fields(md):
        if not f.init:
            continue
        v = getattr(md, f.name)
        if isinstance(v, torch.Tensor):
            if v.device == arena.buf.device:
                v = v if arena.owns(v) else arena.take(v)
            else:
                v = v.clone()                 # host-side tensors (e.g. *_cpu) on a GPU arena
        elif isinstance(v, np.ndarray):
            v = v.copy()
        fields[f.name] = v
    out = dataclasses.replace(md, **fields)
    memo[key] = out
    return out


# ------------------------------------------------------------------------------------------------ per-slot state
class SlicedPrefillState:
    """One staged chunk's persisted state on this stage (``DeepseekV41Model.forward_slice`` reads/writes it)."""

    def __init__(self, slot_id: int, max_tokens: int, device: torch.device, stage: Any, verify: bool,
                 arena_bytes: int) -> None:
        from vllm.models.deepseek_v41.common import contracts as C

        self.slot_id = slot_id
        self.max_tokens = max_tokens
        self.device = device
        self.stream = torch.zeros((max_tokens, C.HC, C.HIDDEN), dtype=C.STREAM_DTYPE, device=device)
        self.pre = torch.zeros((max_tokens, C.HC), dtype=C.MIX_DTYPE, device=device)
        self.positions = torch.zeros((max_tokens,), dtype=torch.int64, device=device)
        self.input_ids_dev = torch.zeros((max_tokens,), dtype=torch.int32, device=device)
        self.shared = C.allocate_shared_attn_buffers(max_tokens, stage, device)
        self.arena = DeviceArena(arena_bytes, device)
        # receive buffers for the kv-source-20 records (stages mirroring 20 only)
        self.kv20: dict[str, torch.Tensor] = {}
        if C.CAND_SOURCE in stage.mirrored_kv_sources:
            self.kv20 = {
                C.PP_KEY_KV20_CKV: torch.zeros((max_tokens, C.CKV_PACKED_DIM), dtype=C.CKV_RECORD_DTYPE, device=device),
                C.PP_KEY_KV20_IK: torch.zeros((max_tokens, C.IK_RECORD_DIM), dtype=C.KV_RECORD_DTYPE, device=device),
                C.PP_KEY_CAND20: torch.zeros((max_tokens, C.CAND_TOPK_BLOCKS), dtype=torch.int32, device=device),
            }
        self.verify_ref: SlicedPrefillState | None = None   # VLLM_DS41_SLICE_VERIFY scratch (set by the executor)
        self.verify_block_ids: tuple | None = None
        self.verify = verify
        self.recv_handles: list = []
        self.send_handles: list = []
        self.clear()

    def nbytes(self) -> int:
        ts = [self.stream, self.pre, self.positions, self.input_ids_dev, self.arena.buf, self.shared.topk_indices,
              self.shared.candidate_blocks, *self.kv20.values()]
        ts += [t for t in (self.shared.export_ckv, self.shared.export_ik) if t is not None]
        return sum(t.numel() * t.element_size() for t in ts)

    def clear(self) -> None:
        """Drop the chunk (buffers stay allocated). Pending send handles are kept: the next ``first`` waits them."""
        self.busy = False
        self.req_id: str | None = None
        self.chunk_id = -1
        self.start_pos = 0
        self.num_tokens = 0
        self.rows = 0
        self.n_req = 0
        self.md: dict[str, Any] | None = None
        self.md_active: dict[str, Any] | None = None
        self.needs_init = False
        self.input_ids: torch.Tensor | None = None
        self.handoff: Any = None
        self.replay_done = False
        self.replay_skip = False
        self.engram_handle: int | None = None
        self.engram_service: Any = None
        self.next_layer = -1
        self.started = False          # first directive ran (metadata built)
        self.verify_block_ids = None

    @property
    def key(self) -> tuple[str | None, int]:
        return (self.req_id, self.chunk_id)


# ------------------------------------------------------------------------------------------------ handoff schema
def handoff_schema(model: Any, num_tokens: int) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    """Ordered keys/shapes/dtypes of the staged-chunk handoff from ``model``'s stage to the next one: stream, pre,
    positions, then the kv-source-20 records when this boundary carries them (same order on both sides)."""
    from vllm.models.deepseek_v41.common import contracts as C

    base = model._schema(num_tokens, False)
    out = {C.PP_KEY_HIDDEN: base[C.PP_KEY_HIDDEN], C.PP_KEY_PRE_MIX: base[C.PP_KEY_PRE_MIX],
           HANDOFF_POSITIONS_KEY: ((num_tokens,), torch.int64)}
    return out


def _with_kv20(model: Any, num_tokens: int, schema: dict, with_kv20: bool) -> dict:
    if not with_kv20:
        return schema
    full = model._schema(num_tokens, True)
    out = dict(schema)
    for k, v in full.items():
        if k not in out:
            out[k] = v
    return out


def send_schema(model: Any, num_tokens: int) -> dict:
    from vllm.models.deepseek_v41.common import contracts as C
    return _with_kv20(model, num_tokens, handoff_schema(model, num_tokens),
                      C.CAND_SOURCE in model.stage.exports_kv_sources)


def recv_schema(model: Any, num_tokens: int) -> dict:
    from vllm.models.deepseek_v41.common import contracts as C
    return _with_kv20(model, num_tokens, handoff_schema(model, num_tokens),
                      C.CAND_SOURCE in model.stage.mirrored_kv_sources)


# ------------------------------------------------------------------------------------------------ chunk metadata
def chunk_slot_mapping(block_ids: Sequence[int], block_size: int, start_pos: int, num_tokens: int) -> np.ndarray:
    """[T] int64 rows written by positions start..start+T-1 (BlockTable.compute_slot_mapping for one request)."""
    pos = np.arange(start_pos, start_pos + num_tokens, dtype=np.int64)
    bt = np.asarray(block_ids, dtype=np.int64)
    need = int((start_pos + num_tokens - 1) // block_size) + 1
    if bt.shape[0] < need:
        raise ValueError(f"sliced prefill: {bt.shape[0]} blocks of {block_size} cover < {start_pos + num_tokens} tokens")
    return bt[pos // block_size] * block_size + pos % block_size


def _group_block_size(runner: Any, gid: int) -> int:
    try:
        return int(runner.input_batch.block_table[gid].block_size)
    except Exception:  # noqa: BLE001 - tests / runners without an input batch
        return int(runner.kv_cache_config.kv_cache_groups[gid].kv_cache_spec.block_size)


def _ds41_builder(builder: Any) -> bool:
    from vllm.models.deepseek_v41.sm70 import sparse
    return (isinstance(builder, sparse._DS41BuilderBase)
            and not isinstance(builder, sparse.DS41DraftSWAMetadataBuilder))


@contextlib.contextmanager
def _builders_eager():
    """The chunk's builds run their kernels eagerly: no builder-graph key / lazy capture for slice-owned inputs."""
    from vllm.models.deepseek_v41.sm70 import sparse
    saved = sparse.BUILDER_GRAPHS
    sparse.BUILDER_GRAPHS = False
    try:
        yield
    finally:
        sparse.BUILDER_GRAPHS = saved


def build_chunk_metadata(runner: Any, d: Any, arena: DeviceArena, positions: torch.Tensor,
                         is_builder: Callable[[Any], bool] = _ds41_builder) -> dict[str, Any]:
    """Chunk-only per-layer attention metadata (one request: [start_pos, start_pos + T)) built with the runner's own
    metadata builders, every device tensor owned by ``arena``. ``positions`` [T] int64 (device, slice-owned)."""
    from vllm.v1.attention.backend import CommonAttentionMetadata

    arena.reset()
    T, s = int(d.num_tokens), int(d.start_pos)
    seq = s + T
    groups = runner.kv_cache_config.kv_cache_groups
    if len(d.block_ids) != len(groups):
        raise ValueError(f"sliced prefill {d.req_id}/{d.chunk_id}: {len(d.block_ids)} block-id groups, runner has "
                         f"{len(groups)} KV-cache groups")
    dev = arena.buf.device
    qsl_cpu = torch.tensor([0, T], dtype=torch.int32)
    seq_cpu = torch.tensor([seq], dtype=torch.int32)
    qsl = arena.take(_h2d(qsl_cpu, dev))
    seq_lens = arena.take(_h2d(seq_cpu, dev))
    out: dict[str, Any] = {}
    memo: dict[int, Any] = {}
    with _builders_eager():
        for gid, group in enumerate(groups):
            bs = _group_block_size(runner, gid)
            ids = d.block_ids[gid]
            slots = chunk_slot_mapping(ids, bs, s, T)
            bt = arena.take(_h2d(torch.from_numpy(np.asarray(ids, dtype=np.int32).reshape(1, -1)), dev))
            sm = arena.take(_h2d(torch.from_numpy(slots), dev))
            cm = CommonAttentionMetadata(
                query_start_loc=qsl, query_start_loc_cpu=qsl_cpu, seq_lens=seq_lens, num_reqs=1,
                num_actual_tokens=T, max_query_len=T, max_seq_len=seq, block_table_tensor=bt, slot_mapping=sm,
                causal=True, positions=positions[:T], is_prefilling=torch.tensor([True]),
                seq_lens_cpu_upper_bound=seq_cpu, _seq_lens_cpu=seq_cpu,
                _num_computed_tokens_cpu=torch.tensor([s], dtype=torch.int32))
            for attn_group in runner.attn_groups[gid]:
                builder = attn_group.get_metadata_builder(0)
                if not is_builder(builder):
                    continue
                md = builder.build(common_prefix_len=0, common_attn_metadata=cm)
                md = clone_metadata(md, arena, memo)
                for name in attn_group.layer_names:
                    out[name] = md
    return out


# ------------------------------------------------------------------------------------------------ output plumbing
def attach_slice_done(output: Any, done: Sequence[tuple[str, int]]) -> Any:
    """``output`` (a ModelRunnerOutput, possibly the shared EMPTY constant) with ``ds41_slice_done`` extended."""
    if not done or output is None:
        return output
    prev = tuple(getattr(output, "ds41_slice_done", ()) or ())
    value = prev + tuple((str(r), int(c)) for r, c in done)
    if dataclasses.is_dataclass(output) and any(f.name == "ds41_slice_done" for f in dataclasses.fields(output)):
        return dataclasses.replace(output, ds41_slice_done=value)
    out = copy.copy(output)                  # never mutate EMPTY_MODEL_RUNNER_OUTPUT
    out.ds41_slice_done = value              # pickled with the instance dict (multiproc executor)
    return out


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a, b = a.contiguous(), b.contiguous()
    return bool(torch.equal(a.view(-1).view(torch.uint8), b.view(-1).view(torch.uint8)))


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:
        return float("inf")
    d = (a.float() - b.float()).abs()
    return float(torch.nan_to_num(d, nan=float("inf")).max()) if d.numel() else 0.0


def _layer_of(name: str) -> str:
    parts = name.split(".")
    for i, p in enumerate(parts[:-1]):
        if p == "layers" and parts[i + 1].isdigit():
            return parts[i + 1]
    return "?"


# ------------------------------------------------------------------------------------------------ executor
class SlicedPrefillExecutor:
    """Runs this stage's slice directives inside the worker step. ``model`` = DeepseekV41Model (has forward_slice)."""

    def __init__(self, runner: Any, model: Any, *, pp_rank: int, pp_size: int, max_tokens: int,
                 device: torch.device, comm: Any = None, vllm_config: Any = None,
                 build_metadata: Callable[..., dict] | None = None) -> None:
        self.runner = runner
        self.model = model
        self.pp_rank, self.pp_size = int(pp_rank), int(pp_size)
        self.is_first, self.is_last = self.pp_rank == 0, self.pp_rank == self.pp_size - 1
        self.max_tokens = int(max_tokens)
        self.device = device
        self.comm = comm                              # PP GroupCoordinator (isend/irecv_tensor_dict_static)
        self.vllm_config = vllm_config
        self.build_metadata = build_metadata or build_chunk_metadata
        self.verify = _env_bool(VERIFY_KNOB)
        n_slots = 1 if self.is_first else max(1, _env_int(SLOTS_KNOB, 1))
        arena = _env_int(ARENA_KNOB, 16) << 20
        self.stage_first = int(model.start_layer)
        self.stage_end = int(model.end_layer)
        self.engram_layers = tuple(getattr(model.stage, "engram_layers", ()) or ())
        self.slots = [SlicedPrefillState(i, self.max_tokens, device, model.stage, self.verify, arena)
                      for i in range(n_slots)]
        if self.verify:
            for st in self.slots:
                st.verify_ref = SlicedPrefillState(-1, self.max_tokens, device, model.stage, False, arena)
        self.on_staged: Callable[[str, int, np.ndarray], None] | None = None   # stage 0: Engram planner history
        self.pending_done: list[tuple[str, int]] = []
        self.stats = {"slices": 0, "chunks": 0, "aborts": 0, "verified": 0, "verify_fail": 0}
        self._arena_high = 0
        self.timing_every = _env_int(TIMING_KNOB, 0)
        self._timing: list = []
        self._timing_ms: list[float] = []

    # ---- sizes ----
    def nbytes(self) -> int:
        n = sum(st.nbytes() for st in self.slots)
        if self.verify:
            n += sum(st.verify_ref.nbytes() for st in self.slots if st.verify_ref is not None)
        return n

    # ---- slot lookup ----
    def _slot_for(self, key: tuple[str, int]) -> SlicedPrefillState | None:
        for st in self.slots:
            if st.busy and st.key == key:
                return st
        return None

    def _free_slot(self) -> SlicedPrefillState:
        for st in self.slots:
            if not st.busy:
                return st
        raise RuntimeError(
            f"DS41 sliced prefill: stage {self.pp_rank} has no free slot ({len(self.slots)} slot(s), busy with "
            f"{[st.key for st in self.slots]}); the scheduler must not hand a chunk to a stage still holding one "
            f"(or set {SLOTS_KNOB}=2)")

    @staticmethod
    def _wait(handles: list) -> None:
        for h in handles:
            h.wait()
        handles.clear()

    # ---- the step ----
    def run_step(self, scheduler_output: Any) -> list[tuple[str, int]]:
        """Aborts, then every directive in order: this stage's slices, and on later stages the handoff irecv for the
        previous stage's ``last`` directives. Returns the chunks this (last) stage completed."""
        done: list[tuple[str, int]] = []
        self._drain_timing()
        for req_id, chunk_id in getattr(scheduler_output, "ds41_slice_aborts", ()) or ():
            self.abort(str(req_id), int(chunk_id))
        # handoff receives wait here (in order) until a slot is free: within the step nothing else crosses this
        # stage pair after the decode payload, so a receive may be posted after this stage's own earlier directives,
        # but never in a later step (the next step's decode payload would overtake it)
        pending: list = []
        for d in getattr(scheduler_output, "ds41_slices", ()) or ():
            if d.stage == self.pp_rank - 1 and d.last:
                pending.append(d)
            elif d.stage == self.pp_rank:
                if d.first and not self.is_first:
                    while pending:          # this chunk's handoff (and any before it) must be posted first
                        self._post_handoff_recv(pending.pop(0))
                if self._run_directive(d):
                    done.append((d.req_id, int(d.chunk_id)))
            else:
                continue
            while pending and any(not st.busy for st in self.slots):
                self._post_handoff_recv(pending.pop(0))
        if pending:
            raise RuntimeError(
                f"DS41 sliced prefill: stage {self.pp_rank} cannot receive the handoff of {[(d.req_id, d.chunk_id) for d in pending]} "
                f"this step: {len(self.slots)} slot(s) busy with {[st.key for st in self.slots]} (the scheduler must "
                f"finish this stage's chunk first, or set {SLOTS_KNOB}=2)")
        return done

    def _check_tokens(self, d: Any) -> None:
        T = int(d.num_tokens)
        if not MIN_SLICE_TOKENS <= T <= self.max_tokens:
            raise ValueError(f"DS41 sliced prefill {d.req_id}/{d.chunk_id}: chunk of {T} tokens outside "
                             f"[{MIN_SLICE_TOKENS}, {self.max_tokens}]")

    def _post_handoff_recv(self, d: Any) -> None:
        """Stage k+1 meets stage k's ``last`` directive: post the static irecv of the chunk's handoff into a slot."""
        self._check_tokens(d)
        key = (d.req_id, int(d.chunk_id))
        if self._slot_for(key) is not None:
            raise RuntimeError(f"DS41 sliced prefill: handoff {key} received twice")
        st = self._free_slot()
        self._wait(st.send_handles)
        st.clear()
        st.busy = True
        st.req_id, st.chunk_id = d.req_id, int(d.chunk_id)
        st.start_pos, st.num_tokens, st.rows = int(d.start_pos), int(d.num_tokens), int(d.num_tokens)
        T = st.num_tokens
        views = self._handoff_views(st, recv_schema(self.model, T), T)
        st.handoff = views
        st.recv_handles = list(self.comm.irecv_tensor_dict_static(views)) if self.comm is not None else []

    def _handoff_views(self, st: SlicedPrefillState, schema: dict, T: int) -> dict[str, torch.Tensor]:
        from vllm.models.deepseek_v41.common import contracts as C
        src = {C.PP_KEY_HIDDEN: st.stream, C.PP_KEY_PRE_MIX: st.pre, HANDOFF_POSITIONS_KEY: st.positions, **st.kv20}
        views = {}
        for k, (shape, dtype) in schema.items():
            if k not in src:
                raise RuntimeError(f"DS41 sliced prefill: no receive buffer for handoff key {k!r}")
            v = src[k][:T]
            if tuple(v.shape) != tuple(shape) or v.dtype != dtype:
                raise RuntimeError(f"DS41 sliced prefill: handoff {k} buffer {tuple(v.shape)} {v.dtype} != schema "
                                   f"{tuple(shape)} {dtype}")
            views[k] = v
        return views

    def _begin_chunk(self, d: Any) -> SlicedPrefillState:
        self._check_tokens(d)
        key = (d.req_id, int(d.chunk_id))
        T, s = int(d.num_tokens), int(d.start_pos)
        if self.is_first:
            if self._slot_for(key) is not None:
                raise RuntimeError(f"DS41 sliced prefill: chunk {key} started twice on stage 0")
            st = self._free_slot()
            self._wait(st.send_handles)       # the previous chunk's handoff still reads these buffers
            st.clear()
            st.busy = True
            st.req_id, st.chunk_id, st.start_pos, st.num_tokens, st.rows = d.req_id, int(d.chunk_id), s, T, T
            ids = np.asarray(d.token_ids, dtype=np.int32)
            if ids.shape != (T,):
                raise ValueError(f"DS41 sliced prefill {key}: {ids.shape[0]} token ids for a {T}-token chunk")
            st.input_ids_dev[:T].copy_(_h2d(torch.from_numpy(ids), self.device))
            st.positions[:T].copy_(_h2d(torch.arange(s, s + T, dtype=torch.int64), self.device))
            st.input_ids = st.input_ids_dev[:T]
            st.handoff = None
        else:
            st = self._slot_for(key)
            if st is None:
                raise RuntimeError(f"DS41 sliced prefill: stage {self.pp_rank} got 'first' for {key} without its "
                                   f"handoff (stage {self.pp_rank - 1}'s 'last' directive must come first)")
            if st.start_pos != s or st.num_tokens != T:
                raise RuntimeError(f"DS41 sliced prefill {key}: handoff was [{st.start_pos}+{st.num_tokens}), "
                                   f"directive [{s}+{T})")
            self._wait(st.recv_handles)       # the current stream waits for the handoff
            st.input_ids = None
        st.n_req = int(d.n_req)
        st.needs_init = True
        st.next_layer = self.stage_first
        # KV pages of the chunk's blocks (demand KV), then the chunk-only metadata
        commit = getattr(self.runner, "_ds41_demand_kv_commit", None)
        if commit is not None:
            commit([list(g) for g in d.block_ids], None)
        st.md = self.build_metadata(self.runner, d, st.arena, st.positions)
        st.md_active = st.md
        if st.arena.off > self._arena_high:
            self._arena_high = st.arena.off
            logger.info("DS41 sliced prefill: stage %d chunk metadata (T=%d, %d layer entries, %d objects) uses %.2f MiB "
                        "of the %.1f MiB arena (%d overflow clones)", self.pp_rank, T, len(st.md),
                        len({id(m) for m in st.md.values()}), st.arena.off / 2**20, st.arena.nbytes / 2**20,
                        st.arena.overflowed)
        svc = getattr(self.model, "engram_service", None)
        if svc is not None and self.engram_layers:
            ids = np.asarray(d.token_ids, dtype=np.int32)
            st.engram_service = svc
            st.engram_handle = svc.begin_slice(d.req_id, s, T, num_tokens_padded=T, token_ids=ids)
        if self.on_staged is not None and len(d.token_ids):
            self.on_staged(d.req_id, s, np.asarray(d.token_ids, dtype=np.int32))
        if self.verify and st.verify_ref is not None:
            self._verify_snapshot(st)
            st.verify_block_ids = tuple(tuple(int(x) for x in g) for g in d.block_ids)
        st.started = True
        self.stats["chunks"] += 1
        return st

    def _forward_context(self, st: SlicedPrefillState):
        if self.vllm_config is None:
            return contextlib.nullcontext()
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import set_forward_context
        return set_forward_context(st.md_active, self.vllm_config, num_tokens=st.rows,
                                   cudagraph_runtime_mode=CUDAGraphMode.NONE)

    def _run_directive(self, d: Any) -> bool:
        """One slice of this stage. True when it completed the chunk on the last stage (slice_done)."""
        key = (d.req_id, int(d.chunk_id))
        st = self._begin_chunk(d) if d.first else self._slot_for(key)
        if st is None or not st.started:
            raise RuntimeError(f"DS41 sliced prefill: stage {self.pp_rank} has no staged chunk {key} for "
                               f"[{d.layer_start},{d.layer_end})")
        a, b = int(d.layer_start), int(d.layer_end)
        if a != st.next_layer or not a < b <= self.stage_end:
            raise RuntimeError(f"DS41 sliced prefill {key}: slice [{a},{b}) but the chunk is at layer {st.next_layer} "
                               f"(stage layers [{self.stage_first},{self.stage_end}))")
        ev = self._timing_begin()
        with self._forward_context(st):
            self.model.forward_slice(st, a, b)
        self._timing_end(ev, b - a)
        st.next_layer = b
        self.stats["slices"] += 1
        if st.engram_handle is not None and not self.verify and self.engram_layers and b > max(self.engram_layers):
            st.engram_service.end_slice(st.engram_handle)
            st.engram_handle = None
        if not d.last:
            return False
        if b != self.stage_end:
            raise RuntimeError(f"DS41 sliced prefill {key}: 'last' slice ends at {b}, stage ends at {self.stage_end}")
        if self.verify and st.verify_ref is not None:
            self._verify_chunk(st)
        if st.engram_handle is not None:
            st.engram_service.end_slice(st.engram_handle)
            st.engram_handle = None
        if not self.is_last:
            self._send_handoff(st)
            st.clear()                         # send handles stay on the slot until its next chunk
            return False
        st.clear()
        return True

    def _send_handoff(self, st: SlicedPrefillState) -> None:
        T = st.num_tokens
        schema = send_schema(self.model, T)
        payload = dict(self.model.slice_handoff(st))
        payload[HANDOFF_POSITIONS_KEY] = st.positions[:T]
        send = {}
        for k, (shape, dtype) in schema.items():
            t = payload[k]
            if tuple(t.shape) != tuple(shape) or t.dtype != dtype or not t.is_contiguous():
                raise RuntimeError(f"DS41 sliced prefill handoff {k}: {tuple(t.shape)} {t.dtype} vs schema "
                                   f"{tuple(shape)} {dtype}")
            send[k] = t
        st.send_handles = list(self.comm.isend_tensor_dict_static(send)) if self.comm is not None else []

    def abort(self, req_id: str, chunk_id: int) -> None:
        st = self._slot_for((req_id, chunk_id))
        if st is None:
            return
        # a posted irecv cannot be cancelled: the previous stage sent it (its 'last' directive was emitted)
        self._wait(st.recv_handles)
        if st.engram_handle is not None:
            st.engram_service.end_slice(st.engram_handle)
        st.clear()
        self.stats["aborts"] += 1

    # ---- VLLM_DS41_SLICE_VERIFY ----
    def _chunk_kv_views(self, st: SlicedPrefillState, d_block_ids: Sequence[Sequence[int]]) -> list:
        """[(cache layer name, cache tensor, block index tensor)] for every KV cache of this stage's layers, blocks
        covering [start_pos, start_pos + T)."""
        runner = self.runner
        ctx = runner.compilation_config.static_forward_context
        out = []
        for gid, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            bs = _group_block_size(runner, gid)
            lo, hi = st.start_pos // bs, (st.start_pos + st.num_tokens - 1) // bs + 1
            ids = torch.tensor(list(d_block_ids[gid])[lo:hi], dtype=torch.long, device=self.device)
            for name in group.layer_names:
                layer = ctx.get(name)
                kv = getattr(layer, "kv_cache", None)
                if isinstance(kv, (list, tuple)):
                    kv = kv[0] if kv else None
                if not isinstance(kv, torch.Tensor) or kv.numel() == 0:
                    continue
                out.append((name, kv, ids))
        return out

    def _verify_snapshot(self, st: SlicedPrefillState) -> None:
        """At ``first`` (handoff received, before any slice): copy the chunk's stage inputs into the reference slot."""
        ref = st.verify_ref
        T = st.num_tokens
        ref.positions[:T].copy_(st.positions[:T])
        if self.is_first:
            ref.input_ids_dev[:T].copy_(st.input_ids_dev[:T])
        else:
            ref.stream[:T].copy_(st.stream[:T])
            ref.pre[:T].copy_(st.pre[:T])
            for k, t in st.kv20.items():
                ref.kv20[k][:T].copy_(t[:T])
        st.verify_block_ids = None

    def _verify_chunk(self, st: SlicedPrefillState, block_ids: Sequence[Sequence[int]] | None = None) -> bool:
        """Re-run the chunk unsliced on this stage (layers [stage_first, stage_end) in one forward_slice from the
        snapshot) and compare the chunk's KV blocks and final stream/pre/rows bit for bit with the sliced run."""
        block_ids = block_ids if block_ids is not None else st.verify_block_ids
        T = st.num_tokens
        views = self._chunk_kv_views(st, block_ids) if block_ids is not None else []
        sliced_kv = [(name, kv.index_select(0, ids).clone()) for name, kv, ids in views]
        n = st.rows
        sliced = {"stream": st.stream[:n].clone(), "pre": st.pre[:n].clone()}
        ref = st.verify_ref
        ref.clear()
        ref.busy = True
        ref.req_id, ref.chunk_id, ref.start_pos, ref.num_tokens, ref.rows = st.req_id, st.chunk_id, st.start_pos, T, T
        ref.n_req = st.n_req
        ref.md = ref.md_active = st.md
        ref.needs_init = True
        ref.engram_handle, ref.engram_service = st.engram_handle, st.engram_service
        if self.is_first:
            ref.input_ids = ref.input_ids_dev[:T]
        else:
            ref.handoff = self._handoff_views(ref, recv_schema(self.model, T), T)
        with self._forward_context(ref):
            self.model.forward_slice(ref, self.stage_first, self.stage_end)
        bad: list[str] = []
        if ref.rows != n:
            bad.append(f"rows sliced={n} unsliced={ref.rows}")
        for name, t in (("stream", ref.stream[:ref.rows]), ("pre", ref.pre[:ref.rows])):
            if ref.rows == n and not _bit_equal(sliced[name], t):
                bad.append(f"layer={self.stage_end - 1} tensor={name} max_abs={_max_abs(sliced[name], t):.6g}")
        for (name, kv, ids), (_, a) in zip(views, sliced_kv):
            b = kv.index_select(0, ids)
            if not _bit_equal(a, b):
                bad.append(f"layer={_layer_of(name)} tensor={name} max_abs={_max_abs(a, b):.6g}")
        ref.clear()
        self.stats["verified"] += 1
        if bad:
            self.stats["verify_fail"] += 1
            for line in bad:
                logger.error("DS41 slice verify MISMATCH stage=%d req=%s chunk=%d %s", self.pp_rank, st.req_id,
                             st.chunk_id, line)
            return False
        ok = self.stats["verified"] - self.stats["verify_fail"]
        if ok % VERIFY_LOG_EVERY == 1 or VERIFY_LOG_EVERY == 1:
            logger.info("DS41 slice verify ok: stage %d, %d chunks bit-identical (%d mismatched), last req=%s chunk=%d "
                        "(%d KV tensors + stream/pre)", self.pp_rank, ok, self.stats["verify_fail"], st.req_id,
                        st.chunk_id, len(views))
        return True

    # ---- timing ----
    def _timing_begin(self):
        if not self.timing_every or self.device.type != "cuda":
            return None
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def _timing_end(self, ev, n_layers: int) -> None:
        if ev is None:
            return
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self._timing.append((ev, e, n_layers))

    def _drain_timing(self) -> None:
        keep = []
        for a, b, n in self._timing:
            if b.query():
                self._timing_ms.append(a.elapsed_time(b) / max(n, 1))
            else:
                keep.append((a, b, n))
        self._timing = keep
        if self.timing_every and len(self._timing_ms) >= self.timing_every:
            ms = np.array(self._timing_ms)
            logger.info("DS41 slice timing stage %d: %d slices, per-layer ms p50 %.2f p90 %.2f max %.2f",
                        self.pp_rank, ms.shape[0], np.percentile(ms, 50), np.percentile(ms, 90), ms.max())
            self._timing_ms = []


# ------------------------------------------------------------------------------------------------ construction
def create_executor(runner: Any) -> SlicedPrefillExecutor | None:
    """GPUModelRunner.load_model hook: the stage's executor with its buffers allocated (before the memory profile),
    or None when VLLM_DS41_SLICED_PREFILL is off / the model is not DeepSeek-V4.1."""
    if not sliced_prefill_enabled():
        return None
    model = runner.get_model()
    inner = getattr(model, "model", None)
    if inner is None or not callable(getattr(inner, "forward_slice", None)):
        logger.warning("%s=1 ignored: %s has no forward_slice (DeepSeek-V4.1 only)", SLICED_KNOB,
                       type(model).__name__)
        return None
    cfg = runner.vllm_config
    if cfg.scheduler_config.async_scheduling:
        raise NotImplementedError(f"{SLICED_KNOB}=1 needs synchronous scheduling (exact host token counts)")
    from vllm.models.deepseek_v41.common import dump as ds41_dump
    if ds41_dump.ENABLED:
        raise ValueError(f"{SLICED_KNOB}=1 cannot run with the golden dump ({ds41_dump.DIR_KNOB})")
    from vllm.distributed import get_pp_group

    pp = get_pp_group()
    free0 = torch.cuda.mem_get_info()[0] if runner.device.type == "cuda" else 0
    ex = SlicedPrefillExecutor(runner, inner, pp_rank=pp.rank_in_group, pp_size=pp.world_size,
                               max_tokens=cfg.scheduler_config.max_num_batched_tokens, device=runner.device,
                               comm=pp if pp.world_size > 1 else None, vllm_config=cfg)
    st = ex.slots[0]
    mib = lambda n: n / 2**20
    logger.info(
        "DS41 sliced prefill: stage %d/%d layers [%d,%d), %d slot(s) x %.1f MiB (stream %.1f, shared %.1f, md arena "
        "%.1f, kv20 rx %.1f)%s = %.1f MiB per GPU (driver-free drop %.1f MiB); T_max %d, verify=%s",
        ex.pp_rank, ex.pp_size, ex.stage_first, ex.stage_end, len(ex.slots), mib(st.nbytes()),
        mib(st.stream.numel() * st.stream.element_size()),
        mib(st.shared.topk_indices.numel() * 4 + st.shared.candidate_blocks.numel() * 4),
        mib(st.arena.nbytes), mib(sum(t.numel() * t.element_size() for t in st.kv20.values())),
        " + verify scratch" if ex.verify else "", mib(ex.nbytes()),
        mib(free0 - torch.cuda.mem_get_info()[0]) if runner.device.type == "cuda" else 0.0, ex.max_tokens,
        ex.verify)
    return ex
