# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_DS41_INDEXER_FUSED: fused lightning-indexer scoring + top-512 on SM70 (csrc/ds41_indexer_fused_sm70.cu).

* ``fused_candidate_topk`` replaces ``indexer.candidate_topk`` (reindex layers 24-36): keys are gathered in-kernel
  from the index-K cache through the block table, scores [rows, 16,384 slots] come from one WMMA kernel with the
  relu*w head sum in its epilogue, then a radix-select top-512 kernel. No [T, 16K, 128] gather, no [T, 32, 16K]
  FP32 logits, no torch topk / sort.
* ``fused_index_scores`` replaces ``index_scores`` (layer 20 and the scan + mask path): same [Q, n] FP32 output.
* ``fused_topk_sorted`` replaces ``topk_sorted`` where every pick that matters is finite (scores already -inf where
  masked; a row never has fewer than min(512, end) finite entries -- true for the causal bound and for candidate
  masks, which keep >= 2048 visible positions).

Numerics: HMMA FP32 accumulation and an in-order RN head sum (no FMA) -- not bit-identical to cuBLAS, so a near-tie
at rank 512 can swap. Ties at the threshold go to the lowest position (torch.topk's tie order is unspecified).
Gate: tests/models/deepseek_v41/test_indexer_fused_gpu.py (identical top-512 SETS + drift report) and the KL panel.
The extension is PREBUILT (scripts/build_ds41_indexer_fused.py); knob on + missing .so raises at the first call.
.so lookup: VLLM_DS41_INDEXER_FUSED_SO if set, else the serving tree's own build (<tree>/build/indexer-fused/
ds41_indexer_fused.so: ``build_ds41_indexer_fused.py --out <tree>/build/indexer-fused``; build/ is gitignored), else
/nvme/ds41/indexer-fused-build/ds41_indexer_fused.so (the dev build).
Applies to prefill-sized steps only (T > 16, not capturing); decode keeps today's path.
"""

from __future__ import annotations

import importlib.util
import os

import torch

from vllm.models.deepseek_v41 import knobs
from vllm.models.deepseek_v41.common.contracts import CAND_ALL, CAND_BLOCK, CAND_TOPK_BLOCKS, IDX_HEADS, IDX_TOPK

FUSED_ENV = "VLLM_DS41_INDEXER_FUSED"
FUSED_SO_ENV = "VLLM_DS41_INDEXER_FUSED_SO"
FUSED_SO_DEFAULT = "/nvme/ds41/indexer-fused-build/ds41_indexer_fused.so"
TREE_SO = os.path.join(os.path.dirname(os.path.abspath(__file__)), *([os.pardir] * 4), "build", "indexer-fused",
                       "ds41_indexer_fused.so")
CAND_SLOTS = CAND_TOPK_BLOCKS * CAND_BLOCK          # 16,384
SLOTS_PER_CTA = 2048
DENSE_KEYS_PER_CTA = 2048
ROWS_PER_CALL = 1024                                 # candidate scratch: 1024 x 16K x 4 B = 64 MiB
_EXT: list = []


def fused_enabled() -> bool:
    return knobs.env_bool(FUSED_ENV, False)


def so_path() -> str:
    explicit = os.environ.get(FUSED_SO_ENV, "").strip()
    if explicit:
        return explicit
    tree = os.path.normpath(TREE_SO)
    return tree if os.path.isfile(tree) else FUSED_SO_DEFAULT


def load_ext():
    if _EXT:
        return _EXT[0]
    path = so_path()
    if not os.path.isfile(path):
        raise ImportError(f"{FUSED_ENV}=1 but the extension is not built at {path} "
                          f"(run scripts/build_ds41_indexer_fused.py, or set {FUSED_SO_ENV})")
    spec = importlib.util.spec_from_file_location("ds41_indexer_fused", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT.append(mod)
    return mod


def _q_ok(q: torch.Tensor) -> torch.Tensor:
    if q.stride(-1) == 1 and q.stride(1) % 16 == 0 and q.stride(0) % 16 == 0 and q.data_ptr() % 32 == 0:
        return q
    return q.contiguous()


def fused_candidate_topk(q: torch.Tensor, w: torch.Tensor, cand: torch.Tensor, ends: torch.Tensor,
                         keys_all: torch.Tensor, tok2req: torch.Tensor, block_table: torch.Tensor,
                         storage_block_size: int) -> torch.Tensor:
    """``candidate_topk`` contract: q [Q, 32, 128] fp16, w [Q, 32], cand [Q, 2048] int32 (ascending, -1 pad; CAND_ALL
    rows allowed = blocks 0..2047), ends [Q], keys_all [rows, 128] fp16, tok2req [Q] (request of each row),
    block_table [R, W] -> [Q, 512] int32 positions ascending, -1 padding."""
    ext = load_ext()
    Q = q.shape[0]
    out = torch.empty((Q, IDX_TOPK), dtype=torch.int32, device=q.device)
    if Q == 0:
        return out
    q = _q_ok(q)
    w = w.float().contiguous()
    cand = cand if (cand.dtype == torch.int32 and cand.stride(-1) == 1) else cand.to(torch.int32).contiguous()
    ends = ends.to(torch.int64).contiguous()
    tok2req = tok2req.to(torch.int32).contiguous()
    bt = block_table if (block_table.dtype == torch.int32 and block_table.stride(-1) == 1) else \
        block_table.to(torch.int32).contiguous()
    keys_all = keys_all.contiguous()
    rows = min(Q, ROWS_PER_CALL)
    scores = torch.empty((rows, CAND_SLOTS), dtype=torch.float32, device=q.device)
    for a in range(0, Q, rows):
        b = min(Q, a + rows)
        s = scores[:b - a]
        ext.cand_scores(q[a:b], w[a:b], cand[a:b], ends[a:b], keys_all, tok2req[a:b], bt, int(storage_block_size),
                        s, SLOTS_PER_CTA)
        ext.topk512(s, CAND_SLOTS, cand[a:b], out[a:b])
    return out


def fused_index_scores(q: torch.Tensor, weights: torch.Tensor, keys: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``index_scores`` contract: out[:, :n] = sum_h relu(q . k) * w (FP32)."""
    ext = load_ext()
    n = keys.shape[0]
    ext.dense_scores(_q_ok(q), weights.float().contiguous(), keys.contiguous(), out, DENSE_KEYS_PER_CTA)
    return out[:, :n]


def fused_topk_sorted(scores: torch.Tensor, ends: torch.Tensor, k: int = IDX_TOPK) -> torch.Tensor:
    """``topk_sorted`` for k = 512 when the scores are -inf wherever masked (see module doc)."""
    if k != IDX_TOPK:
        raise ValueError(f"fused top-k is fixed at {IDX_TOPK}")
    ext = load_ext()
    Q, n = scores.shape
    out = torch.empty((Q, IDX_TOPK), dtype=torch.int32, device=scores.device)
    if Q:
        s = scores if scores.stride(-1) == 1 else scores.contiguous()
        ext.topk512(s, n, None, out)
    return out


# ----------------------------------------------------------------------------- torch model (CPU tests)
def topk512_emulate(scores: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
    """The kernel's selection rule in torch: the 512 largest finite scores, ties at the threshold to the lowest
    column, output = their positions ascending (pos[col] or col), -1 padding. Implemented as the kernel does it
    (order keys, radix select 4 x 8 bits, ordered compaction) so the CPU test checks the algorithm."""
    Q, L = scores.shape
    sc = torch.where(scores == 0, torch.zeros_like(scores), scores)          # -0 == +0
    b = sc.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    key = torch.where(b >= 0x80000000, (~b) & 0xFFFFFFFF, b | 0x80000000)
    key = torch.where(scores == float("-inf"), torch.zeros_like(key), key)
    out = torch.full((Q, IDX_TOPK), -1, dtype=torch.int32)
    for t in range(Q):
        kr = key[t]
        thr, need = 0, 0
        if L > IDX_TOPK:
            prefix, mask, k = 0, 0, IDX_TOPK
            for shift in (24, 16, 8, 0):
                m = (kr & mask) == prefix
                hist = torch.bincount(((kr[m] >> shift) & 255), minlength=256)
                cum, bb = 0, 255
                while bb > 0:
                    if cum + int(hist[bb]) >= k:
                        break
                    cum += int(hist[bb]); bb -= 1
                prefix |= bb << shift
                k -= cum
                mask |= 0xFF << shift
            thr, need = prefix, (0 if prefix == 0 else k)
        gt = kr > thr
        eq = (kr == thr) & (thr != 0)
        eq_rank = torch.cumsum(eq.to(torch.int64), 0) - eq.to(torch.int64)
        sel = gt | (eq & (eq_rank < need))
        cols = sel.nonzero().squeeze(1)[:IDX_TOPK]
        p = cols if pos is None else pos[t][cols]
        out[t, :cols.numel()] = p.to(torch.int32)
    return out


def cand_positions(cand: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
    """Slot -> position map of the candidate kernel: [Q, 16384] int64, -1 for invalid slots."""
    blocks = torch.arange(CAND_TOPK_BLOCKS, dtype=cand.dtype, device=cand.device)[None, :]
    c = torch.where(cand[:, :1] == CAND_ALL, blocks, cand).to(torch.int64)
    pos = (c[:, :, None] * CAND_BLOCK + torch.arange(CAND_BLOCK, device=cand.device)[None, None, :]).view(
        cand.shape[0], -1)
    ok = (c >= 0)[:, :, None].expand(-1, -1, CAND_BLOCK).reshape(cand.shape[0], -1) & (pos < ends[:, None])
    return torch.where(ok, pos, torch.full_like(pos, -1))


def fused_candidate_emulate(q, w, cand, ends, keys_all, rows_of) -> torch.Tensor:
    """Torch model of fused_candidate_topk (FP32 math; the kernel's head sum is in-order RN, no FMA)."""
    pos = cand_positions(cand, ends)
    rows = rows_of(pos)
    k = keys_all.float().index_select(0, rows.clamp(min=0).view(-1)).view(pos.shape[0], -1, keys_all.shape[1])
    lg = torch.einsum("thd,tkd->thk", q.float(), k)
    s = torch.zeros(pos.shape, dtype=torch.float32)
    for h in range(IDX_HEADS):
        s = s + lg[:, h].relu() * w.float()[:, h:h + 1]
    s = s.masked_fill(pos < 0, float("-inf"))
    return topk512_emulate(s, pos)
