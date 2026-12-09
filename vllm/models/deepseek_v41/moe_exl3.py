# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed experts of DeepSeek-V4.1 from an EXL3 (exllamav3 trellis) checkpoint on SM70.

Checkpoint: per-expert bit widths K = 2..5 (``exl3_moe_plan.json``: ``layers[L]["k"]`` = 384 digits),
codebook ``mul1``, exllamav3's default sm80 tile order, tensors
``layers.L.ffn.experts.E.w{1,2,3}.{trellis,suh,svh,mul1}`` (trellis int16 [in/16, out/16, 16K], y = x @ W).
Kernels: ``csrc/sm70_turbomind/ops/exl3_moe_sm70.cu``.

Expert parallelism inside the TP group: the EXL3 Hadamard blocks are 128 wide and V4.1's expert
intermediate 2304 / TP4 = 576 is not a multiple of 128, so experts are not sliced. Each rank owns
whole experts (load-balanced by the routing histogram when one is given, else by bytes) and computes
only the routes that land on them; the other routes come out as exact zeros. ``V41MoE`` all-reduces
the routed + shared FP32 partial across the TP group with no extra collective.
"""

from __future__ import annotations

import functools
import json
import os

import numpy as np
import torch
from torch.nn import Parameter

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.quantization.exl3 import (
    GROUP_MIN_TOKENS,
    MUL1_MULT,
    exl3_group_slots,
    exl3_strip_major_,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

PLAN_KNOB = "VLLM_DS41_MOE_EXL3_PLAN"
BALANCE_KNOB = "VLLM_DS41_MOE_EXL3_BALANCE"
KSPLIT_KNOB = "VLLM_DS41_MOE_EXL3_KSPLIT"
GROUP_MIN_KNOB = "VLLM_DS41_MOE_EXL3_GROUP_MIN_TOKENS"
PREFILL_KNOB = "VLLM_DS41_MOE_EXL3_PREFILL_KERNEL"
PREFILL_MIN_KNOB = "VLLM_DS41_MOE_EXL3_PREFILL_MIN_TOKENS"
PREFILL_CHUNK_KNOB = "VLLM_DS41_MOE_EXL3_PREFILL_CHUNK"
PREFILL_TIERS_KNOB = "VLLM_DS41_MOE_EXL3_PREFILL_TIERS"
PREFILL_DENSE_KNOB = "VLLM_DS41_MOE_EXL3_PREFILL_DENSE_MIN"
DECODE_KNOB = "VLLM_DS41_MOE_EXL3_DECODE_KERNEL"
DECODE_KSPLIT_KNOB = "VLLM_DS41_MOE_EXL3_DECODE_KSPLIT"
PREFILL_KSPLIT_KNOB = "VLLM_DS41_MOE_EXL3_PREFILL_KSPLIT"
TILED_LAYOUT_KNOB = "VLLM_DS41_MOE_EXL3_TILED_LAYOUT"

MUL1_MARKER = MUL1_MULT - (1 << 32)
CHUNK_TOKENS = 512
ROW_TILES = (16, 32, 64)
CODEBOOK_MUL1 = 1
EXL3_SUFFIXES = ("trellis", "suh", "svh", "mul1")


def _env_str(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return default if v is None else v.strip()


def _env_int(name: str, default: int) -> int:
    v = _env_str(name)
    return default if not v else int(v)


def _env_bool(name: str, default: bool = False) -> bool:
    v = _env_str(name).lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


def plan_path() -> str:
    return _env_str(PLAN_KNOB, "")


def _tile_bounds(S: int, n_experts: int) -> list[int]:
    return [
        min(n_experts, S),
        min(n_experts, S // 17),
        S // 64 + min(n_experts, S // 33),
    ]


def _zero_other_partials(
    y: torch.Tensor, rows: int, ksplit: int, r0: int, c: int
) -> None:
    for z in range(1, ksplit):
        y[z * rows + r0 : z * rows + r0 + c].zero_()


def _ksplit_tiles(k_in: int, limit: int, layout: int) -> int:
    warps = 4 if layout == 1 else 1
    return max(d for d in range(1, limit + 1) if (k_in // 16) % (d * warps) == 0)


def _ksplit(k_in: int, limit: int) -> int:
    per_warp = k_in // 16 // 4
    return max(d for d in range(1, limit + 1) if per_warp % d == 0)


@functools.cache
def load_plan(path: str) -> tuple[str, dict[int, np.ndarray]]:
    with open(path) as f:
        plan = json.load(f)
    if plan.get("format") != "exl3_moe_plan" or plan.get("codebook") != "mul1":
        raise ValueError(
            f"{path}: expected an exl3_moe_plan with the mul1 codebook, got format "
            f"{plan.get('format')!r} codebook {plan.get('codebook')!r}"
        )
    ks = {
        int(layer): np.frombuffer(row["k"].encode(), dtype=np.uint8).astype(np.int64)
        - ord("0")
        for layer, row in plan["layers"].items()
    }
    for layer, k in ks.items():
        if k.min() < 2 or k.max() > 5:
            raise ValueError(f"{path}: layer {layer} has bit widths outside 2..5")
    return plan["codebook"], ks


def assign_experts(k: np.ndarray, counts: np.ndarray | None, ranks: int) -> np.ndarray:
    """Owner rank of each expert (greedy LPT on routing share + weight bytes)."""
    n = k.shape[0]
    size = k / k.sum()
    work = counts / counts.sum() if counts is not None and counts.sum() > 0 else size
    cost = 0.5 * work + 0.5 * size
    owner = np.empty(n, dtype=np.int64)
    load = np.zeros(ranks)
    for e in np.argsort(-cost, kind="stable"):
        r = int(np.argmin(load))
        owner[e] = r
        load[r] += cost[e]
    return owner


def _words(k_in: int, n_out: int, bits: int) -> int:
    return k_in * n_out * bits // 32


@triton.jit
def _exl3_route_sum_kernel(
    slots,
    weights,
    out,
    shared,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    SHARED: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    live = col < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base_slot = token * TOPK
    for r in tl.static_range(TOPK):
        w = tl.load(weights + base_slot + r).to(tl.float32)
        val = tl.load(slots + (base_slot + r) * H + col, live, 0.0).to(tl.float32)
        acc += val * w
    if SHARED:
        acc += tl.load(shared + token * H + col, live, 0.0).to(tl.float32)
    tl.store(out + token * H + col, acc, live)


class DeepseekV41Exl3MoEMethod(FusedMoEMethodBase):
    def __init__(self, moe: FusedMoEConfig, layer_id: int, path: str):
        super().__init__(moe)
        if moe.moe_parallel_config.use_ep or moe.has_bias:
            raise NotImplementedError(
                "DeepSeek-V4.1 EXL3 experts: vLLM EP / expert bias are not supported"
            )
        _, ks = load_plan(path)
        if layer_id not in ks or ks[layer_id].shape[0] != moe.num_experts:
            raise ValueError(
                f"{path}: no {moe.num_experts}-expert plan for layer {layer_id}"
            )
        self.layer_id = layer_id
        self.k_global = ks[layer_id]
        self.tp_rank = moe.moe_parallel_config.tp_rank
        self.tp_size = moe.moe_parallel_config.tp_size
        counts = None
        balance = _env_str(BALANCE_KNOB, "")
        if balance:
            hist = np.load(os.path.join(balance, f"layer{layer_id:02d}.npy"))
            counts = hist[1] if hist.ndim == 2 else hist
            if counts.shape != (moe.num_experts,):
                raise ValueError(
                    f"{balance}/layer{layer_id:02d}.npy: shape {counts.shape}"
                )
        owner = assign_experts(self.k_global, counts, self.tp_size)
        self.owner = owner
        self.local = np.flatnonzero(owner == self.tp_rank).astype(np.int64)
        self.ksplit_limit = max(1, _env_int(KSPLIT_KNOB, 1))
        self.group_min_tokens = max(1, _env_int(GROUP_MIN_KNOB, GROUP_MIN_TOKENS))
        self.prefill_kernel = _env_bool(PREFILL_KNOB, False)
        self.prefill_min_tokens = max(1, _env_int(PREFILL_MIN_KNOB, 64))
        self.prefill_chunk = max(1, _env_int(PREFILL_CHUNK_KNOB, CHUNK_TOKENS))
        tiers = tuple(int(v) for v in _env_str(PREFILL_TIERS_KNOB, "16,32").split(","))
        if len(tiers) != 2 or not (0 <= tiers[0] <= 16 and 0 <= tiers[1] <= 32):
            raise ValueError(
                f"{PREFILL_TIERS_KNOB}: expected 't16,t32' in 0..16, 0..32, got {tiers}"
            )
        self.prefill_tiers = tiers
        self.prefill_dense_min = max(0, _env_int(PREFILL_DENSE_KNOB, 0))
        self.decode_kernel = _env_bool(DECODE_KNOB, False)
        self.decode_ksplit = max(1, _env_int(DECODE_KSPLIT_KNOB, 1))
        self.prefill_ksplit = max(1, _env_int(PREFILL_KSPLIT_KNOB, 1))
        self.tiled_layout = _env_int(TILED_LAYOUT_KNOB, 0)
        if self.tiled_layout not in (0, 1):
            raise ValueError(
                f"{TILED_LAYOUT_KNOB}: expected 0 or 1, got {self.tiled_layout}"
            )

    def get_fused_moe_quant_config(
        self, layer: torch.nn.Module
    ) -> FusedMoEQuantConfig | None:
        return None

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype
        if not ops.exl3_moe_available():
            raise RuntimeError(
                "EXL3 MoE requires SM70 EXL3 kernels (csrc/sm70_turbomind/ops/exl3_moe_sm70.cu)"
            )
        if (self.prefill_kernel or self.decode_kernel) and not ops.exl3_moe_prefill_available():
            raise RuntimeError(
                f"{PREFILL_KNOB} / {DECODE_KNOB} is set, but this vLLM build has no "
                "row-tiled EXL3 MoE kernel"
            )
        H = hidden_size
        inter = intermediate_size_per_partition * self.tp_size
        if H % 128 or inter % 128:
            raise ValueError(
                f"EXL3 experts need hidden / intermediate multiples of 128, got {H} / {inter}"
            )
        kl = self.k_global[self.local]
        n_loc = len(self.local)
        w13 = np.array([_words(H, inter, int(k)) for k in kl], dtype=np.int64)
        w2 = np.array([_words(inter, H, int(k)) for k in kl], dtype=np.int64)
        offs13 = (
            np.concatenate([[0], np.cumsum(w13)[:-1]])
            if n_loc
            else np.zeros(0, np.int64)
        )
        offs2 = (
            np.concatenate([[0], np.cumsum(w2)[:-1]])
            if n_loc
            else np.zeros(0, np.int64)
        )
        layer.exl3_H, layer.exl3_inter = H, inter
        layer.exl3_offs13_host, layer.exl3_offs2_host = offs13, offs2
        layer.exl3_kbits_host = kl.astype(np.int64)
        loc_of = np.full(num_experts, -1, dtype=np.int64)
        loc_of[self.local] = np.arange(n_loc)
        layer.exl3_loc_of_host = loc_of
        spec = {
            "w13_trellis": ((2, int(w13.sum()) * 2), torch.int16),
            "w13_suh": ((2, n_loc, H), torch.float16),
            "w13_svh": ((2, n_loc, inter), torch.float16),
            "w13_mul1": ((2, n_loc), torch.int32),
            "w2_trellis": ((int(w2.sum()) * 2,), torch.int16),
            "w2_suh": ((n_loc, inter), torch.float16),
            "w2_svh": ((n_loc, H), torch.float16),
            "w2_mul1": ((n_loc,), torch.int32),
        }
        attrs = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}
        loader = self._make_weight_loader(layer)
        for name, (shape, dtype) in spec.items():
            param = Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
            layer.register_parameter(name, param)
            for k, v in attrs.items():
                setattr(param, k, v)
            param.weight_loader = loader  # type: ignore[attr-defined]
            param.ds41_name = name  # type: ignore[attr-defined]
        nbytes = sum(
            getattr(layer, n).numel() * getattr(layer, n).element_size() for n in spec
        )
        logger.info_once(
            "DeepSeek-V4.1 EXL3 experts: expert-parallel in the TP group, %d experts "
            "on this rank in layer %d (%.2f GiB)",
            n_loc,
            self.layer_id,
            nbytes / 2**30,
        )

    def owns_expert(self, expert_id: int) -> bool:
        return int(self.owner[expert_id]) == self.tp_rank

    def _make_weight_loader(self, layer: torch.nn.Module):
        method = self

        def ds41_exl3_weight_loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str = "",
            shard_id: str = "",
            expert_id: int = -1,
            return_success: bool = False,
        ):
            method._load(layer, param, loaded_weight, shard_id, int(expert_id))
            return True if return_success else None

        ds41_exl3_weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]
        return ds41_exl3_weight_loader

    def _load(
        self,
        layer: torch.nn.Module,
        param: Parameter,
        t: torch.Tensor,
        shard: str,
        expert: int,
    ) -> None:
        name = param.ds41_name  # type: ignore[attr-defined]
        loc = int(layer.exl3_loc_of_host[expert])
        if loc < 0:
            return
        gate_up = name.startswith("w13")
        if gate_up != (shard in ("w1", "w3")) or (not gate_up and shard != "w2"):
            raise ValueError(f"{name}: shard {shard!r} does not belong here")
        g = (0 if shard == "w1" else 1) if gate_up else None
        H, inter, K = layer.exl3_H, layer.exl3_inter, int(self.k_global[expert])
        if name.endswith("_trellis"):
            k_in, n_out = (H, inter) if gate_up else (inter, H)
            want = (k_in // 16, n_out // 16, 16 * K)
            if tuple(t.shape) != want or t.dtype != torch.int16:
                raise ValueError(
                    f"layer {self.layer_id} expert {expert} {shard}.trellis: "
                    f"{tuple(t.shape)} {t.dtype}, expected {want} int16 (K={K})"
                )
            off = (
                int((layer.exl3_offs13_host if gate_up else layer.exl3_offs2_host)[loc])
                * 2
            )
            dst = (param.data[g] if gate_up else param.data)[off : off + t.numel()]
            dst.copy_(exl3_strip_major_(t.clone()).reshape(-1))
            return
        dst = param.data[g][loc] if gate_up else param.data[loc]
        if tuple(t.shape) != tuple(dst.shape) or t.dtype != dst.dtype:
            raise ValueError(
                f"layer {self.layer_id} expert {expert} {shard}.{name.split('_', 1)[1]}: "
                f"{tuple(t.shape)} {t.dtype}, expected {tuple(dst.shape)} {dst.dtype}"
            )
        dst.copy_(t)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if layer.activation.name.lower() != "silu" or layer.apply_router_weight_on_input:
            raise NotImplementedError(
                "DeepSeek-V4.1 experts are SwiGLU with routing weights applied to outputs"
            )
        if layer.swiglu_limit is None:
            raise ValueError("DeepSeek-V4.1 experts need swiglu_limit (10.0)")
        for name in ("w13_mul1", "w2_mul1"):
            marker = getattr(layer, name)
            if marker.numel() and not bool((marker == MUL1_MARKER).all()):
                raise ValueError(
                    f"layer {self.layer_id}: {name} markers are not the mul1 codebook "
                    "(an expert may be missing from the checkpoint)"
                )
            delattr(layer, name)
        device = layer.w13_trellis.device
        layer.exl3_glob2loc = torch.as_tensor(
            layer.exl3_loc_of_host, dtype=torch.int32, device=device
        )
        layer.exl3_offs13 = torch.as_tensor(
            layer.exl3_offs13_host, dtype=torch.int64, device=device
        )
        layer.exl3_offs2 = torch.as_tensor(
            layer.exl3_offs2_host, dtype=torch.int64, device=device
        )
        layer.exl3_kbits = torch.as_tensor(
            self.k_global[self.local], dtype=torch.int32, device=device
        )
        layer.exl3_limit = float(layer.swiglu_limit)

    def expert_slots(
        self, layer: torch.nn.Module, x: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        num_tokens, top_k = topk_ids.shape
        if (
            x.dtype != torch.float16
            or x.ndim != 2
            or x.shape[0] != num_tokens
            or not x.is_contiguous()
        ):
            raise TypeError(
                f"expert_slots: x must be contiguous fp16 [{num_tokens}, H], "
                f"got {x.dtype} {tuple(x.shape)}"
            )
        if self.prefill_kernel and num_tokens >= self.prefill_min_tokens:
            step = self.prefill_chunk
            if num_tokens <= step:
                return self._expert_slots_tiled(layer, x, topk_ids)
            y = torch.empty(
                (num_tokens * top_k, x.shape[1]), dtype=torch.float16, device=x.device
            )
            for start in range(0, num_tokens, step):
                end = min(num_tokens, start + step)
                y[start * top_k : end * top_k] = self._expert_slots_tiled(
                    layer, x[start:end], topk_ids[start:end].contiguous()
                )
            return y
        if self.decode_kernel and num_tokens <= CHUNK_TOKENS:
            return self._expert_slots_tiled(layer, x, topk_ids, decode=True)
        if num_tokens <= CHUNK_TOKENS:
            return self._expert_slots(layer, x, topk_ids)
        y = torch.empty(
            (num_tokens * top_k, x.shape[1]), dtype=torch.float16, device=x.device
        )
        for start in range(0, num_tokens, CHUNK_TOKENS):
            end = min(num_tokens, start + CHUNK_TOKENS)
            y[start * top_k : end * top_k] = self._expert_slots(
                layer, x[start:end], topk_ids[start:end].contiguous()
            )
        return y

    def _expert_slots(
        self, layer: torch.nn.Module, x: torch.Tensor, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        num_tokens, top_k = topk_ids.shape
        H, inter = layer.exl3_H, layer.exl3_inter
        S = num_tokens * top_k
        f16 = dict(dtype=torch.float16, device=x.device)
        f32 = dict(dtype=torch.float32, device=x.device)
        loc = layer.exl3_glob2loc[topk_ids.long()].contiguous()
        flat = loc.view(-1)
        grouped = num_tokens >= self.group_min_tokens
        ks13 = 1 if grouped else _ksplit(H, self.ksplit_limit)
        ks2 = 1 if grouped else _ksplit(inter, self.ksplit_limit)
        xg, xu = torch.empty((S, H), **f16), torch.empty((S, H), **f16)
        yg, yu = (
            torch.empty((ks13 * S, inter), **f32),
            torch.empty((ks13 * S, inter), **f32),
        )
        hd, yd = torch.empty((S, inter), **f16), torch.empty((ks2 * S, H), **f32)
        out = torch.empty((S, H), **f32)
        ops.exl3_moe_pre_out(xg, xu, x, loc, layer.w13_suh[0], layer.w13_suh[1])
        if grouped:
            ids, rows = exl3_group_slots(loc, layer.exl3_kbits.shape[0] + 1)
            ids, rows = ids.contiguous(), rows.contiguous()
        else:
            ids, rows = flat, None
        ops.exl3_moe_gemv_mixed_out(
            yg,
            yu,
            xg,
            xu,
            layer.w13_trellis[0],
            layer.w13_trellis[1],
            layer.exl3_offs13,
            layer.exl3_kbits,
            ids,
            rows,
            False,
            CODEBOOK_MUL1,
            inter,
            ks13,
        )
        ops.exl3_moe_mid_out(
            hd,
            yg,
            yu,
            loc,
            layer.w13_svh[0],
            layer.w13_svh[1],
            layer.w2_suh,
            layer.exl3_limit,
            ks13,
        )
        ops.exl3_moe_gemv_mixed_out(
            yd,
            None,
            hd,
            None,
            layer.w2_trellis,
            None,
            layer.exl3_offs2,
            layer.exl3_kbits,
            ids,
            rows,
            False,
            CODEBOOK_MUL1,
            H,
            ks2,
        )
        ops.exl3_moe_post_out(
            out, yd, flat.view(S, 1), torch.ones((S, 1), **f32), layer.w2_svh, ks2
        )
        return out.to(torch.float16)

    def _expert_slots_tiled(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        decode: bool = False,
    ) -> torch.Tensor:
        num_tokens, top_k = topk_ids.shape
        H, inter = layer.exl3_H, layer.exl3_inter
        S = num_tokens * top_k
        dev = x.device
        f16 = dict(dtype=torch.float16, device=dev)
        f32 = dict(dtype=torch.float32, device=dev)
        i32 = dict(dtype=torch.int32, device=dev)
        n_loc = layer.exl3_kbits.shape[0]
        loc = layer.exl3_glob2loc[topk_ids.long()].reshape(-1).contiguous()
        capturing = decode or (x.is_cuda and torch.cuda.is_current_stream_capturing())
        dense_min = 0 if capturing else self.prefill_dense_min
        layout = self.tiled_layout
        ks_limit = self.decode_ksplit if decode else self.prefill_ksplit
        ks13 = _ksplit_tiles(H, ks_limit, layout)
        ks2 = _ksplit_tiles(inter, ks_limit, layout)
        ntmax = S // 64 + n_loc + 1
        row_slot, slot_row, row_exp = (torch.empty(S, **i32) for _ in range(3))
        tiles = torch.empty((len(ROW_TILES), ntmax, 4), **i32)
        info = torch.empty(8 + 4 * n_loc, **i32)
        ops.exl3_moe_plan_out(
            row_slot,
            slot_row,
            row_exp,
            tiles,
            info,
            loc,
            n_loc,
            self.prefill_tiers[0],
            self.prefill_tiers[1],
            dense_min,
        )
        if capturing:
            rows, counts, dense = S, _tile_bounds(S, n_loc), []
        else:
            head = info.cpu()
            rows, counts, nd = int(head[0]), head[1:4].tolist(), int(head[4])
            dense = head[8 : 8 + 4 * nd].view(nd, 4).tolist()
        out = torch.empty((S, H), **f16)
        if rows == 0:
            return out.zero_()
        xg, xu = torch.empty((rows, H), **f16), torch.empty((rows, H), **f16)
        yg, yu = (
            torch.empty((ks13 * rows, inter), **f32),
            torch.empty((ks13 * rows, inter), **f32),
        )
        hd, yd = torch.empty((rows, inter), **f16), torch.empty((ks2 * rows, H), **f32)
        ops.exl3_moe_pre_rows_out(
            xg,
            xu,
            x,
            row_slot[:rows],
            row_exp[:rows],
            layer.w13_suh[0],
            layer.w13_suh[1],
            top_k,
        )
        for tier, mt in enumerate(ROW_TILES):
            if counts[tier]:
                ops.exl3_moe_gemm_tiled_out(
                    yg,
                    yu,
                    xg,
                    xu,
                    layer.w13_trellis[0],
                    layer.w13_trellis[1],
                    layer.exl3_offs13,
                    layer.exl3_kbits,
                    tiles[tier, : counts[tier]],
                    mt,
                    CODEBOOK_MUL1,
                    inter,
                    ks13,
                    layout,
                )
        w = torch.empty(H * inter, **f16) if dense else None
        for e, r0, c, _ in dense:
            K, off = int(layer.exl3_kbits_host[e]), int(layer.exl3_offs13_host[e])
            for g, (xs, ys) in enumerate(((xg, yg), (xu, yu))):
                ops.exl3_moe_reconstruct_out(
                    w.view(H, inter), layer.w13_trellis[g], off, K, CODEBOOK_MUL1
                )
                ops.exl3_moe_dense_out(ys[r0 : r0 + c], xs[r0 : r0 + c], w.view(H, inter))
                _zero_other_partials(ys, rows, ks13, r0, c)
        ops.exl3_moe_mid_out(
            hd,
            yg,
            yu,
            row_exp[:rows].view(rows, 1),
            layer.w13_svh[0],
            layer.w13_svh[1],
            layer.w2_suh,
            layer.exl3_limit,
            ks13,
        )
        for tier, mt in enumerate(ROW_TILES):
            if counts[tier]:
                ops.exl3_moe_gemm_tiled_out(
                    yd,
                    None,
                    hd,
                    None,
                    layer.w2_trellis,
                    None,
                    layer.exl3_offs2,
                    layer.exl3_kbits,
                    tiles[tier, : counts[tier]],
                    mt,
                    CODEBOOK_MUL1,
                    H,
                    ks2,
                    layout,
                )
        for e, r0, c, _ in dense:
            K, off = int(layer.exl3_kbits_host[e]), int(layer.exl3_offs2_host[e])
            ops.exl3_moe_reconstruct_out(
                w.view(inter, H), layer.w2_trellis, off, K, CODEBOOK_MUL1
            )
            ops.exl3_moe_dense_out(yd[r0 : r0 + c], hd[r0 : r0 + c], w.view(inter, H))
            _zero_other_partials(yd, rows, ks2, r0, c)
        ops.exl3_moe_post_rows_out(out, yd, slot_row, row_exp, layer.w2_svh, ks2)
        return out

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ) -> torch.Tensor:
        del shared_experts, shared_experts_input
        layer.v41_plan = None
        tokens, top_k = topk_ids.shape
        hidden = x.shape[1]
        if tokens == 0:
            return x.new_zeros((0, hidden), dtype=torch.float32)
        slots = self.expert_slots(
            layer, x.contiguous(), topk_ids.to(torch.int32).contiguous()
        )
        routed = torch.empty((tokens, hidden), dtype=torch.float32, device=x.device)
        join = getattr(layer, "v41_shared_join", None)
        if join is not None:
            shared, event = join
            layer.v41_shared_join = None
            torch.cuda.current_stream().wait_event(event)
        weights = topk_weights.reshape(-1).contiguous()
        _exl3_route_sum_kernel[(tokens, triton.cdiv(hidden, 1024))](
            slots,
            weights,
            routed,
            shared if join is not None else routed,
            TOPK=top_k,
            H=hidden,
            BLOCK=1024,
            SHARED=join is not None,
            num_warps=4,
        )
        if join is not None:
            layer.v41_shared_folded = True
        return routed
