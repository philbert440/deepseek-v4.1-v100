#!/bin/bash
# DeepSeek-V4.1-Flash EXL3 on 8x V100-SXM2-32GB (PP2 x TP4), 1M context, DSpark k=5, Vision.
# Built on 1Cat-vLLM native V4.1 (VLLM_V41_NATIVE=1) + SM70 EXL3 routed experts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/ds41_common.sh"

# ---- EXL3 routed experts ----
export VLLM_DS41_MOE_EXL3_PLAN="${VLLM_DS41_MOE_EXL3_PLAN:-$DS41_MODEL/exl3_moe_plan.json}"
export VLLM_DS41_MOE_EXL3_BALANCE="${VLLM_DS41_MOE_EXL3_BALANCE:-$HERE/balance/v1-ab24}"
export VLLM_DS41_MOE_EXL3_PREFILL_KERNEL="${VLLM_DS41_MOE_EXL3_PREFILL_KERNEL:-1}"
export VLLM_DS41_MOE_EXL3_DECODE_KERNEL="${VLLM_DS41_MOE_EXL3_DECODE_KERNEL:-1}"
export VLLM_DS41_MOE_EXL3_DECODE_KSPLIT="${VLLM_DS41_MOE_EXL3_DECODE_KSPLIT:-4}"
export VLLM_DS41_MOE_EXL3_PREFILL_DENSE_MIN="${VLLM_DS41_MOE_EXL3_PREFILL_DENSE_MIN:-64}"

# ---- Upstream 1Cat-vLLM native V4.1 runtime flags ----
export VLLM_V41_NATIVE=1
export VLLM_V41_BATCH="${VLLM_V41_BATCH:-1}"
export VLLM_V41_KV_SHARD="${VLLM_V41_KV_SHARD:-1}"
export VLLM_V41_WINDOW_RING="${VLLM_V41_WINDOW_RING:-0}"
export VLLM_V41_SESSION_PREFIX="${VLLM_V41_SESSION_PREFIX:-1}"
export VLLM_V41_VISION="${VLLM_V41_VISION:-1}"
export VLLM_V41_FP8_GEMV="${VLLM_V41_FP8_GEMV:-1}"
export VLLM_V41_EM="${VLLM_V41_EM:-1}"
export VLLM_V41_Q8="${VLLM_V41_Q8:-0}"
export VLLM_V41_Q8_GROUPED="${VLLM_V41_Q8_GROUPED:-0}"
export VLLM_V41_H16="${VLLM_V41_H16:-0}"
export VLLM_V41_LL_AR="${VLLM_V41_LL_AR:-1}"
export VLLM_V41_HC_SIDE="${VLLM_V41_HC_SIDE:-1}"
export VLLM_V41_SHARED_STREAM="${VLLM_V41_SHARED_STREAM:-1}"
export VLLM_V41_FUSE_ATTN_PREP="${VLLM_V41_FUSE_ATTN_PREP:-1}"
export VLLM_V41_FUSE_ATTN_POST="${VLLM_V41_FUSE_ATTN_POST:-1}"
export VLLM_V41_PP_RANK0="${VLLM_V41_PP_RANK0:-1}"
export VLLM_V41_PP_TOKEN_NCCL="${VLLM_V41_PP_TOKEN_NCCL:-1}"
export VLLM_V41_MARKOV_SHARD="${VLLM_V41_MARKOV_SHARD:-1}"
export VLLM_V41_ROUTE_CUDA="${VLLM_V41_ROUTE_CUDA:-1}"
export VLLM_V41_BATCH_ATTN_FUSED="${VLLM_V41_BATCH_ATTN_FUSED:-1}"
export VLLM_V41_FUSED_CLIP="${VLLM_V41_FUSED_CLIP:-1}"
export VLLM_V41_PP_SEND_DEFER="${VLLM_V41_PP_SEND_DEFER:-1}"
export VLLM_V41_PP_RECV_EARLY="${VLLM_V41_PP_RECV_EARLY:-0}"
export VLLM_V41_PREP_REGS="${VLLM_V41_PREP_REGS:-1}"
export VLLM_V41_GREEDY_VERIFY="${VLLM_V41_GREEDY_VERIFY:-1}"
export VLLM_V41_ROUTE_MATCH="${VLLM_V41_ROUTE_MATCH:-1}"
export VLLM_V41_W13_SWIGLU="${VLLM_V41_W13_SWIGLU:-1}"
export VLLM_V41_ASYNC="${VLLM_V41_ASYNC:-1}"
export VLLM_FAST_ARGMAX="${VLLM_FAST_ARGMAX:-1}"
export VLLM_SM70_TP4_PUSH_ALLREDUCE="${VLLM_SM70_TP4_PUSH_ALLREDUCE:-0}"
export VLLM_SM70_ADMISSION_MODE="${VLLM_SM70_ADMISSION_MODE:-warn}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_BUFFSIZE="${NCCL_BUFFSIZE:-4194304}"
export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-4}"

# Lock only the selected GPUs to their own supported max SM clock (auto handles mixed SXM2 1530 MHz / PCIe 1380 MHz / V100S 1597 MHz).
# Override with DS41_GPU_SM_CLOCK=<MHz> (clamped per GPU to clocks.max.sm, e.g. 1425 on 180W-capped cards) or DS41_HOST_TUNING=0 to skip all host tuning.
ds41_tune_gpu_clocks() {
  local target="${DS41_GPU_SM_CLOCK:-auto}"
  local gpu idx max_sm max_mem clk
  for gpu in "$@"; do
    IFS=, read -r idx max_sm max_mem < <(
      nvidia-smi -i "$gpu" --query-gpu=index,clocks.max.sm,clocks.max.mem --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true
    )
    idx=${idx// /}; max_sm=${max_sm// /}; max_mem=${max_mem// /}
    [[ "$idx" =~ ^[0-9]+$ && "$max_sm" =~ ^[0-9]+$ ]] || continue
    if [[ "$target" == "auto" ]]; then
      clk="$max_sm"
    elif [[ "$target" =~ ^[0-9]+$ ]]; then
      clk=$(( target < max_sm ? target : max_sm ))
    else
      continue
    fi
    sudo -n nvidia-smi -i "$idx" -lgc "$clk" >/dev/null 2>&1 || true
    if [[ "$max_mem" =~ ^[0-9]+$ ]]; then
      sudo -n nvidia-smi -i "$idx" -ac "${max_mem},${clk}" >/dev/null 2>&1 || true
    fi
  done
}

# Invoked by ds41_main only after pre-flight passes and not under --dry-run.
ds41_pre_launch_hook() {
  DS41_SELECTED_GPUS=("$@")
  if [[ "${DS41_HOST_TUNING:-1}" == 1 ]]; then
    if [ "$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)" != "performance" ]; then
      for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance | sudo -n tee "$c" >/dev/null 2>&1 || true; done
    fi
    ds41_tune_gpu_clocks "$@"
  fi
}

DS41_VARIANT=pp2tp4
DS41_STAGES="A C"
DS41_PARTITION="${DS41_PARTITION_OVERRIDE:-20,20}"
DS41_MAX_MODEL_LEN="${DS41_MAX_MODEL_LEN:-1048576}"
DS41_MAX_BATCHED_TOKENS="${DS41_MAX_BATCHED_TOKENS:-1024}"
DS41_GPU_UTIL="${DS41_GPU_UTIL_OVERRIDE:-0.95}"
DS41_PORT="${DS41_PORT:-8000}"

# Derive per-GPU NUMA nodes from sysfs so single-NUMA hosts (e.g. Threadripper PRO) bind all
# workers to node 0 instead of failing on a nonexistent node 1. Override with DS41_NUMA_NODES
# (space-separated node IDs, or "off" to disable --numa-bind).
ds41_detect_numa_nodes() {
  local board gpu bus bdf node nodes=()
  for board in $DS41_STAGES; do
    for gpu in ${DS41_BOARD[$board]}; do
      node=0
      if bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$gpu" 2>/dev/null | head -n 1 | tr -d ' '); then
        bdf=$(echo "${bus#0000}" | tr '[:upper:]' '[:lower:]')
        if [[ -r "/sys/bus/pci/devices/${bdf}/numa_node" ]]; then
          node=$(cat "/sys/bus/pci/devices/${bdf}/numa_node" 2>/dev/null || echo 0)
        fi
      fi
      if ! [[ "$node" =~ ^[0-9]+$ ]] || [[ ! -d "/sys/devices/system/node/node${node}" ]]; then
        node=0
      fi
      nodes+=("$node")
    done
  done
  echo "${nodes[*]}"
}

DS41_EXTRA_ARGS=()
if [[ "${DS41_NUMA_NODES:-auto}" != "off" ]]; then
  if [[ "${DS41_NUMA_NODES:-auto}" == "auto" ]]; then
    read -r -a _ds41_numa_nodes <<< "$(ds41_detect_numa_nodes)"
  else
    read -r -a _ds41_numa_nodes <<< "$DS41_NUMA_NODES"
  fi
  if (( ${#_ds41_numa_nodes[@]} > 0 )); then
    DS41_EXTRA_ARGS+=(--numa-bind --numa-bind-nodes "${_ds41_numa_nodes[@]}")
  fi
fi

DS41_DSPARK="${DS41_DSPARK:-1}"
if [[ "$DS41_DSPARK" == 1 ]]; then
  DS41_MAX_NUM_SEQS="${DS41_MAX_NUM_SEQS_OVERRIDE:-4}"
  DS41_EXTRA_ARGS+=(
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,18,24],"max_cudagraph_capture_size":24}'
    --speculative-config '{"method":"dspark","num_speculative_tokens":5}'
    --no-async-scheduling
  )
else
  # Note (#17): DS41_DSPARK=0 with --async-scheduling has been reported to deadlock PP2 during
  # startup graph capture on 8x V100. Prefer the default DS41_DSPARK=1 (--no-async-scheduling).
  DS41_MAX_NUM_SEQS="${DS41_MAX_NUM_SEQS_OVERRIDE:-4}"
  DS41_EXTRA_ARGS+=(
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4],"max_cudagraph_capture_size":4}'
    --async-scheduling
  )
fi

ds41_main "$@"

if (( ! DS41_DRY_RUN )) && [[ "${DS41_HOST_TUNING:-1}" == 1 ]] && (( ${#DS41_SELECTED_GPUS[@]} > 0 )); then
  ds41_tune_gpu_clocks "${DS41_SELECTED_GPUS[@]}"
  _clk_sel=$(IFS=,; echo "${DS41_SELECTED_GPUS[*]}")
  echo "gpu clocks   : $(nvidia-smi -i "$_clk_sel" --query-gpu=clocks.sm --format=csv,noheader | paste -sd, -) SM (re-locked after ready)"
fi
