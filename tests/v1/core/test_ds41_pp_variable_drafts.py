# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP + synchronous scheduling + speculative decoding with a VARIABLE draft length per request and step.

The DeepSeek-V4.1 port serves DSpark on PP2 with the synchronous batch queue (``step_with_batch_queue`` + ``post_step``).
There the worker's drafts for step N are attached to the request (``post_step`` -> ``take_draft_token_ids``) BEFORE
``update_from_output`` has processed step N. The scheduler then has to wait for that output. With a fixed draft length
the wait was keyed on ``request.spec_token_ids`` being non-empty; a request whose drafter proposed ZERO drafts skipped
that guard and was scheduled with ``num_new_tokens = num_tokens - num_computed_tokens = -len(drafts of step N)``, a
negative count that reached the worker (``_prepare_inputs: assert total_num_scheduled_tokens > 0``, 2026-10-20).

This test drives the real ``Scheduler`` through the real ``EngineCore.step_with_batch_queue`` / ``post_step`` with a
FIFO fake executor (one worker queue, like the multiproc executor: an RPC completes every call queued before it) that
emulates both pipeline stages:

* the non-last stage's token bookkeeping from ``CachedRequestData.new_token_ids`` (``gpu_model_runner._update_states``
  after 7ac1eec1f1: num_new = num_computed + scheduled main tokens - tokens held), whose step input must equal the
  last stage's;
* the last stage's exact verification against a deterministic greedy "target" and a drafter whose drafts are right or
  wrong at random and truncated to a random length 0..k.

Gate: no negative / empty-but-submitted steps, every scheduled step carries its anchor (scheduled >= drafts + 1), both
stages see the same input ids, and every request's output equals the plain greedy continuation (spec decoding is exact).
"""

from __future__ import annotations

import queue
import random
from collections import deque

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, DraftTokenIds, ModelRunnerOutput

pytestmark = pytest.mark.cpu_test

K = 5
VOCAB = 1000


def target_next(seq: list[int]) -> int:
    """Deterministic greedy 'model': next token from the last two tokens and the length."""
    a = seq[-1] if seq else 0
    b = seq[-2] if len(seq) > 1 else 0
    return (a * 31 + b * 17 + len(seq) * 7 + 3) % VOCAB


def greedy_reference(prompt: list[int], n: int) -> list[int]:
    seq = list(prompt)
    for _ in range(n):
        seq.append(target_next(seq))
    return seq[len(prompt):]


class _Fut:
    def __init__(self, ex: "FakePPExecutor", idx: int):
        self.ex, self.idx = ex, idx

    def done(self) -> bool:
        return self.idx < self.ex.completed

    def result(self):
        self.ex.flush(self.idx + 1)
        return self.ex.results[self.idx]


class FakePPExecutor:
    """One FIFO worker queue covering both PP stages; ``take_draft_token_ids`` completes everything queued before it."""

    def __init__(self, length_policy, accuracy: float, seed: int):
        self.rng = random.Random(seed)
        self.length_policy = length_policy
        self.accuracy = accuracy
        self.tasks: list = []
        self.results: list = []
        self.completed = 0
        self.stage0: dict[str, list[int]] = {}   # non-last stage: tokens it holds per request
        self.truth: dict[str, list[int]] = {}    # last stage: prompt + sampled tokens
        self.prompt_len: dict[str, int] = {}
        self.pending_output: ModelRunnerOutput | None = None
        self.last_drafts: DraftTokenIds | None = None
        self.steps: list[dict[str, tuple[int, int]]] = []   # per executed step: req -> (scheduled, drafts)

    # ---- executor API used by EngineCore ----
    def execute_model(self, scheduler_output: SchedulerOutput, non_block: bool = False):
        return self._submit(lambda: self._execute(scheduler_output))

    def sample_tokens(self, grammar_output, non_block: bool = False):
        return self._submit(self._sample)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        self.flush(len(self.tasks))
        return self.last_drafts

    # ---- FIFO machinery ----
    def _submit(self, fn) -> _Fut:
        self.tasks.append(fn)
        self.results.append(None)
        return _Fut(self, len(self.tasks) - 1)

    def flush(self, upto: int) -> None:
        while self.completed < upto:
            i = self.completed
            self.results[i] = self.tasks[i]()
            self.completed += 1

    # ---- the two stages ----
    def _execute(self, so: SchedulerOutput):
        total = so.total_num_scheduled_tokens
        if not total:                       # gpu_model_runner.execute_model: empty step -> EMPTY output
            self.pending_output = None
            return EMPTY_MODEL_RUNNER_OUTPUT
        # gpu_model_runner._prepare_inputs (the 2026-10-20 crash site)
        assert total > 0, f"scheduled a step with total_num_scheduled_tokens={total}: {so.num_scheduled_tokens}"
        assert all(n > 0 for n in so.num_scheduled_tokens.values()), so.num_scheduled_tokens
        for new in so.scheduled_new_reqs:
            self.stage0[new.req_id] = list(new.prompt_token_ids)
            self.truth[new.req_id] = list(new.prompt_token_ids)
            self.prompt_len[new.req_id] = len(new.prompt_token_ids)
        cached = so.scheduled_cached_reqs
        computed_of: dict[str, int] = {new.req_id: new.num_computed_tokens for new in so.scheduled_new_reqs}
        for i, req_id in enumerate(cached.req_ids):
            computed = cached.num_computed_tokens[i]
            computed_of[req_id] = computed
            spec = so.scheduled_spec_decode_tokens.get(req_id, ())
            num_main = so.num_scheduled_tokens.get(req_id, 0) - len(spec)
            held = self.stage0[req_id]
            new_ids = cached.new_token_ids[i]
            num_new = computed + num_main - len(held)
            assert num_new <= len(new_ids), (req_id, num_new, new_ids)
            if num_new > 0:
                held.extend(new_ids[-num_new:])
            num_output = cached.num_output_tokens[i]
            if num_output < len(held) - self.prompt_len[req_id]:
                del held[self.prompt_len[req_id] + num_output:]
        outputs: dict[str, list[int]] = {}
        drafts: dict[str, list[int]] = {}
        step_log: dict[str, tuple[int, int]] = {}
        for req_id, n in so.num_scheduled_tokens.items():
            spec = list(so.scheduled_spec_decode_tokens.get(req_id, ()))
            assert n >= len(spec) + 1, f"{req_id}: {n} scheduled for {len(spec)} drafts (no anchor)"
            step_log[req_id] = (n, len(spec))
            c = computed_of[req_id]
            num_main = n - len(spec)
            truth = self.truth[req_id]
            # both stages must feed the same ids
            in0 = self.stage0[req_id][c:c + num_main] + spec
            in1 = truth[c:c + num_main] + spec
            assert len(in1) == n and in0 == in1, (req_id, c, n, in0, in1)
            if c + num_main < len(truth):   # partial prefill chunk: nothing sampled
                outputs[req_id] = []
                continue
            assert c + num_main == len(truth), (req_id, c, num_main, len(truth))
            sampled = []
            for d in spec:
                exp = target_next(truth + sampled)
                if d != exp:
                    break
                sampled.append(d)
            sampled.append(target_next(truth + sampled))
            truth.extend(sampled)
            outputs[req_id] = sampled
            # drafter: k proposals continuing the accepted sequence, then a 0..k stop
            prop, seq = [], list(truth)
            for _ in range(K):
                tok = target_next(seq) if self.rng.random() < self.accuracy else self.rng.randrange(VOCAB)
                prop.append(tok)
                seq.append(tok)
            drafts[req_id] = prop[: self.length_policy(self.rng)]
        self.steps.append(step_log)
        req_ids = list(so.num_scheduled_tokens)
        self.pending_output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=[outputs[r] for r in req_ids],
        )
        self.last_drafts = DraftTokenIds(req_ids, [drafts.get(r, []) for r in req_ids])
        return None                          # sample_tokens() returns the output

    def _sample(self):
        out, self.pending_output = self.pending_output, None
        assert out is not None
        return out


def _core(scheduler, executor) -> EngineCore:
    core = EngineCore.__new__(EngineCore)
    core.scheduler = scheduler
    core.model_executor = executor
    core.vllm_config = scheduler.vllm_config
    core.batch_queue_size = 2
    core.batch_queue = deque(maxlen=2)
    core.is_ec_consumer = True
    core.is_pooling_model = False
    core.use_spec_decode = True
    core.async_scheduling = False
    core._ds41_pp_prefill_pipeline = False   # rivet/pp-pipeline attribute (set in __init__, which __new__ skips)
    core._ds41_skip_draft_take = False
    core.aborts_queue = queue.Queue()
    core._sm70_async_cpu_trace_step = 0
    return core


def _run(length_policy, *, num_requests: int, max_num_seqs: int, accuracy: float, seed: int,
         prompt_len: int = 37, max_tokens: int = 60, chunk: int = 8192, stagger: int = 0):
    scheduler = create_scheduler(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=chunk,
        max_model_len=4096,
        num_speculative_tokens=K,
        async_scheduling=False,
    )
    # ParallelConfig(pipeline_parallel_size=2) validates against the visible GPUs; the scheduler only reads the size
    # (use_pp: send sampled ids back to the non-last stage; the mixed-prefill budget is off under PP), so set it after.
    object.__setattr__(scheduler.parallel_config, "pipeline_parallel_size", 2)
    scheduler.use_pp = True
    executor = FakePPExecutor(length_policy, accuracy, seed)
    core = _core(scheduler, executor)
    reqs = create_requests(num_requests, num_tokens=prompt_len, max_tokens=max_tokens, ignore_eos=True)
    rng = random.Random(seed + 1)
    for r in reqs:      # distinct prompts
        r.prompt_token_ids[:] = [rng.randrange(VOCAB) for _ in r.prompt_token_ids]
        r._all_token_ids[:] = list(r.prompt_token_ids)
    pending = list(reqs)
    outputs: dict[str, list[int]] = {r.request_id: [] for r in reqs}
    iters = 0
    while pending or scheduler.has_requests() or core.batch_queue:
        iters += 1
        assert iters < 20000, "engine loop did not finish"
        # arrivals: one at a time (sequential prompts) or staggered
        if pending and scheduler.get_num_unfinished_requests() < max_num_seqs and iters % (stagger + 1) == 0:
            scheduler.add_request(pending.pop(0))
        if not scheduler.has_requests() and not core.batch_queue:
            continue
        engine_outputs, model_executed = core.step_with_batch_queue()
        core.post_step(model_executed)
        for eco in (engine_outputs or {}).values():
            for o in eco.outputs:
                outputs[o.request_id].extend(o.new_token_ids)
    for r in reqs:
        ref = greedy_reference(r.prompt_token_ids, max_tokens)
        assert outputs[r.request_id] == ref, (r.request_id, outputs[r.request_id][:20], ref[:20])
    return executor


FIXED = lambda rng: K                            # noqa: E731
RANDOM = lambda rng: rng.randrange(K + 1)        # noqa: E731
ZERO_HEAVY = lambda rng: 0 if rng.random() < 0.5 else rng.randrange(1, K + 1)   # noqa: E731
CAP3 = lambda rng: 3                             # noqa: E731


@pytest.mark.parametrize("seed", range(4))
def test_fixed_k_sequential_prompts(seed):
    _run(FIXED, num_requests=3, max_num_seqs=1, accuracy=0.8, seed=seed)


@pytest.mark.parametrize("policy", [RANDOM, ZERO_HEAVY, CAP3], ids=["random", "zero_heavy", "cap3"])
@pytest.mark.parametrize("seed", range(6))
def test_variable_drafts_b1_sequential_prompts(policy, seed):
    ex = _run(policy, num_requests=4, max_num_seqs=1, accuracy=0.8, seed=seed)
    if policy is CAP3:      # the cap path must really submit 3 drafts per verify step (not ~1)
        drafts = [d for step in ex.steps for (_, d) in step.values() if d]
        assert drafts and all(d == 3 for d in drafts)


@pytest.mark.parametrize("policy", [RANDOM, ZERO_HEAVY], ids=["random", "zero_heavy"])
@pytest.mark.parametrize("seed", range(6))
def test_variable_drafts_b2(policy, seed):
    _run(policy, num_requests=5, max_num_seqs=2, accuracy=0.7, seed=seed, stagger=3)


@pytest.mark.parametrize("seed", range(3))
def test_variable_drafts_chunked_prefill_b2(seed):
    # 300-token prompts in 64-token chunks: prefill chunks of one request interleave with the other's verify steps
    _run(RANDOM, num_requests=3, max_num_seqs=2, accuracy=0.8, seed=seed, prompt_len=300, chunk=64, stagger=2)


def test_rows_really_shrink():
    """With short drafts the verify steps carry fewer rows: scheduled == 1 + len(drafts) per request."""
    ex = _run(RANDOM, num_requests=2, max_num_seqs=1, accuracy=0.9, seed=11)
    lens = {d for step in ex.steps for (n, d) in step.values() if n == d + 1}
    assert len(lens) > 2      # several distinct row counts actually ran
