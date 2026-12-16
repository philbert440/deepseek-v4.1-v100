# shellcheck shell=bash
# DeepSeek-V4.1-Flash on 8x V100-SXM2 (1Cat-vLLM native V4.1 + EXL3 SM70) --
# shared launch logic for serve_ds41.sh.
# Sourced, not executed. Every check fails loud; --dry-run reports what WOULD refuse and prints the full command.

set -o pipefail

DS41_TREE="${DS41_TREE:-}"                                            # source tree (editable install); empty = installed wheel
DS41_PYTHON="${DS41_PYTHON:-}"                                        # default: $DS41_TREE/.venv/bin/python, else python3 on PATH
DS41_MODEL="${DS41_MODEL:?set DS41_MODEL to the pack directory}"
DS41_TOKENIZER="${DS41_TOKENIZER:-$DS41_MODEL}"
DS41_ENGRAM_DIR="${DS41_ENGRAM_DIR:-$DS41_MODEL}"                     # holds model-00047/48.safetensors or engram-01/14.rows
DS41_LOG_DIR="${DS41_LOG_DIR:-$PWD/logs}"
DS41_SERVED_NAME="${DS41_SERVED_NAME:-deepseek-v4.1-flash}"
DS41_HOST="${DS41_HOST:-0.0.0.0}"
DS41_BUSY_MIB="${DS41_BUSY_MIB:-500}"
DS41_LOAD_FORMAT="${DS41_LOAD_FORMAT:-safetensors}"
DS41_SAFETENSORS_LOAD_STRATEGY="${DS41_SAFETENSORS_LOAD_STRATEGY:-lazy}"   # lazy avoids eager host-RAM OOM & Direct-I/O rank errors on <400 GiB RAM hosts
DS41_KV_OFFLOAD_GB="${DS41_KV_OFFLOAD_GB:-0}"                              # host-RAM KV prefix cache (GiB); 0 for <=384 GiB hosts, 64-96 for 512-768+ GiB hosts
DS41_ALLOW_PCIE="${DS41_ALLOW_PCIE:-0}"                                    # 1 = warn instead of refuse when a TP4 stage is not full NVLink (PCIe / mixed V100 rigs)
DS41_CUSTOM_ALL_REDUCE="${DS41_CUSTOM_ALL_REDUCE:-auto}"                   # auto | 1 | 0 (auto disables custom all-reduce when a stage lacks NVLink P2P)
DS41_ENGRAM_VERSION="${DS41_ENGRAM_VERSION:-1214}"                         # 1214 | 1017 | any (validated against .sha256-ok sidecars written by verify_engram.sh)
DS41_STAGE_HAS_NON_NVLINK=0

# Boards: one 4-card NVLink quad per pipeline stage. A = stage 0, C = stage 1.
declare -A DS41_BOARD=(
  [A]="${DS41_GPUS_A:-0 1 2 3}"
  [C]="${DS41_GPUS_C:-4 5 6 7}"
)

DS41_DRY_RUN=0
DS41_STRICT=0
DS41_DETERMINISTIC=0
DS41_FOREGROUND=0
DS41_PROBLEMS=()

ds41_usage() {
  cat <<USAGE_EOF
usage: $(basename "$0") [--dry-run [--strict]] [--deterministic] [--port N] [--foreground]
                        [--tree DIR] [--model DIR] [--log-dir DIR] [-- extra vllm args]
  --dry-run        run every pre-flight check, report failures as WOULD-REFUSE, print the full command, exit 0
  --strict         with --dry-run: exit 2 if any check would refuse
  --deterministic  --seed 0, temperature 0 by default, CUBLAS_WORKSPACE_CONFIG=:4096:8
  --foreground     run in this terminal instead of a detached tmux session ds41-serve-<variant>
Variant $DS41_VARIANT: boards ${DS41_STAGES}, partition ${DS41_PARTITION}, max-model-len ${DS41_MAX_MODEL_LEN}
USAGE_EOF
}

ds41_problem() {
  DS41_PROBLEMS+=("$1")
  if (( DS41_DRY_RUN )); then
    echo "WOULD-REFUSE: $1" >&2
  else
    echo "REFUSE: $1" >&2
    exit 2
  fi
}

ds41_parse_args() {
  DS41_PASSTHRU=()
  while (( $# )); do
    case "$1" in
      --dry-run) DS41_DRY_RUN=1 ;;
      --strict) DS41_STRICT=1 ;;
      --deterministic) DS41_DETERMINISTIC=1 ;;
      --foreground) DS41_FOREGROUND=1 ;;
      --port) DS41_PORT="$2"; shift ;;
      --tree) DS41_TREE="$2"; shift ;;
      --model) DS41_MODEL="$2"; DS41_TOKENIZER="$2"; shift ;;
      --log-dir) DS41_LOG_DIR="$2"; shift ;;
      -h|--help) ds41_usage; exit 0 ;;
      --) shift; DS41_PASSTHRU=("$@"); break ;;
      *) echo "unknown option: $1" >&2; ds41_usage >&2; exit 64 ;;
    esac
    shift
  done
  [[ "$DS41_PORT" =~ ^[0-9]+$ ]] || { echo "--port must be an integer" >&2; exit 64; }
}

ds41_gpu_list() {
  local board uuids=()
  for board in $DS41_STAGES; do
    [[ -n "${DS41_BOARD[$board]:-}" ]] || { echo "unknown board $board" >&2; exit 64; }
    # shellcheck disable=SC2206
    uuids+=(${DS41_BOARD[$board]})
  done
  local i resolved=() u
  for i in "${uuids[@]}"; do
    if [[ "$i" == GPU-* ]]; then
      resolved+=("$i")
    else
      u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$i" 2>/dev/null | head -n 1 | tr -d ' ')
      [[ -n "$u" ]] || { echo "cannot resolve GPU index $i to UUID" >&2; exit 2; }
      resolved+=("$u")
    fi
  done
  echo "${resolved[*]}"
}

ds41_check_gpus() {
  local uuids=("$@")
  local listing apps topo
  listing=$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits 2>/dev/null) \
    || { ds41_problem "nvidia-smi failed"; return; }
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null)
  topo=$(nvidia-smi topo -m 2>/dev/null)
  declare -A idx_of=()
  local idx uuid used
  while IFS=, read -r idx uuid used; do
    idx=${idx// /}; uuid=${uuid// /}; used=${used// /}
    idx_of[$uuid]=$idx
    for u in "${uuids[@]}"; do
      if [[ "$u" == "$uuid" ]] && (( used > DS41_BUSY_MIB )); then
        ds41_problem "GPU $uuid (index $idx) is busy: ${used} MiB used"
      fi
    done
  done <<< "$listing"
  for u in "${uuids[@]}"; do
    [[ -n "${idx_of[$u]:-}" ]] || ds41_problem "GPU $u is not present (nvidia-smi -L)"
    if grep -q "$u" <<< "$apps"; then
      ds41_problem "GPU $u has running compute processes: $(grep "$u" <<< "$apps" | tr '\n' ' ')"
    fi
  done
  DS41_STAGE_HAS_NON_NVLINK=0
  local s i j a b row cell n=${#uuids[@]}
  for (( s = 0; s < n; s += 4 )); do
    for (( i = s; i < s + 4; i++ )); do
      for (( j = i + 1; j < s + 4; j++ )); do
        a=${idx_of[${uuids[$i]}]:-}; b=${idx_of[${uuids[$j]}]:-}
        [[ -n "$a" && -n "$b" ]] || continue
        row=$(grep -E "^GPU${a}[[:space:]]" <<< "$topo" | sed 's/\x1b\[[0-9;]*m//g')
        cell=$(awk -v col=$((b + 2)) '{print $col}' <<< "$row")
        if [[ "$cell" != NV* ]]; then
          DS41_STAGE_HAS_NON_NVLINK=1
          if [[ "$DS41_ALLOW_PCIE" == "1" ]]; then
            echo "WARN: stage $((s / 4)): GPU$a and GPU$b are not NVLink peers (topo: '$cell'); proceeding over PCIe (DS41_ALLOW_PCIE=1)" >&2
          else
            ds41_problem "stage $((s / 4)): GPU$a and GPU$b are not NVLink peers (topo: '$cell') — set DS41_ALLOW_PCIE=1 for PCIe/mixed V100 rigs"
          fi
        fi
      done
    done
  done
}

ds41_check_ram() {
  [[ -r /proc/meminfo ]] || return 0
  local total_kb avail_kb total_gib avail_gib
  total_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  total_gib=$(( total_kb / 1048576 ))
  avail_gib=$(( avail_kb / 1048576 ))
  echo "host ram     : ${avail_gib} GiB available / ${total_gib} GiB total (load=${DS41_LOAD_FORMAT}/${DS41_SAFETENSORS_LOAD_STRATEGY}, kv_offload=${DS41_KV_OFFLOAD_GB} GiB)"
  if [[ "$DS41_SAFETENSORS_LOAD_STRATEGY" == "eager" ]] && (( total_gib < 420 )); then
    echo "WARN: DS41_SAFETENSORS_LOAD_STRATEGY=eager on a ${total_gib} GiB host can OOM during checkpoint load; use lazy (default)" >&2
  fi
  if [[ "$DS41_KV_OFFLOAD_GB" =~ ^[0-9]+$ ]] && (( DS41_KV_OFFLOAD_GB > 0 )) && (( avail_gib < DS41_KV_OFFLOAD_GB + 64 )); then
    ds41_problem "DS41_KV_OFFLOAD_GB=${DS41_KV_OFFLOAD_GB} leaves too little headroom on ${avail_gib} GiB available RAM (need >= $((DS41_KV_OFFLOAD_GB + 64)) GiB free; lower or set DS41_KV_OFFLOAD_GB=0)"
  fi
  if (( total_gib < 250 )); then
    echo "WARN: ${total_gib} GiB host RAM cannot cache all ~189 GiB of Engram shards in RAM; put DS41_ENGRAM_DIR on fast NVMe and keep DS41_KV_OFFLOAD_GB=0" >&2
  fi
}

ds41_check_env() {
  case "$DS41_ALLOW_PCIE" in
    0|1) ;;
    *) ds41_problem "DS41_ALLOW_PCIE must be 0 or 1 (got '$DS41_ALLOW_PCIE')" ;;
  esac
  case "$DS41_CUSTOM_ALL_REDUCE" in
    auto|0|1) ;;
    *) ds41_problem "DS41_CUSTOM_ALL_REDUCE must be auto, 0, or 1 (got '$DS41_CUSTOM_ALL_REDUCE')" ;;
  esac
  [[ "$DS41_KV_OFFLOAD_GB" =~ ^[0-9]+$ ]] \
    || ds41_problem "DS41_KV_OFFLOAD_GB must be a non-negative integer GiB value (got '$DS41_KV_OFFLOAD_GB')"
  case "$DS41_ENGRAM_VERSION" in
    1214|1017|any) ;;
    *) ds41_problem "DS41_ENGRAM_VERSION must be 1214, 1017, or any (got '$DS41_ENGRAM_VERSION')" ;;
  esac
}

ds41_check_shards() {
  local name absent=()
  [[ -f "$DS41_MODEL/config.json" ]] || ds41_problem "config.json missing in $DS41_MODEL"
  [[ -f "$DS41_MODEL/exl3_moe_plan.json" || -n "${VLLM_DS41_MOE_EXL3_PLAN:-}" ]] \
    || ds41_problem "exl3_moe_plan.json missing in $DS41_MODEL"
  if [[ -f "$DS41_MODEL/model.safetensors.index.json" ]]; then
    local f
    while read -r f; do
      [[ -s "$DS41_MODEL/$f" ]] || absent+=("$f")
    done < <("$DS41_PYTHON" -c 'import json,sys; print("\n".join(sorted(set(json.load(open(sys.argv[1]))["weight_map"].values()))))' "$DS41_MODEL/model.safetensors.index.json")
    (( ${#absent[@]} == 0 )) || ds41_problem "${#absent[@]} index shard files missing/empty in $DS41_MODEL: ${absent[*]:0:6}"
  fi
  if [[ ! -s "$DS41_ENGRAM_DIR/engram-01.rows" ]]; then
    declare -A _want_1017=(
      [model-00047-of-00048.safetensors]=76a05106ece259be83d1bfea0dcb54f23377864ee60fd321690f35e6698a2af5
      [model-00048-of-00048.safetensors]=9dc51433e195bc78b5ad846b68643cc0351d3b174e5e4309222d3b7402c83afd
    )
    declare -A _want_1214=(
      [model-00047-of-00048.safetensors]=d2f2b00b1913d0c508acee1c04051c648ce9dcf4e0328702fc5f0ed4d14dc7bf
      [model-00048-of-00048.safetensors]=56f2a0e34e77d02ced3a9a25569283b1836dd0480faeb5c26811d9fdb70e9ead
    )
    local _seen_ver="" _sidecar _sha _this_ver
    for name in model-00047-of-00048.safetensors model-00048-of-00048.safetensors; do
      if [[ ! -s "$DS41_ENGRAM_DIR/$name" ]]; then
        ds41_problem "Engram shard missing: $DS41_ENGRAM_DIR/$name"
        continue
      fi
      _sidecar="$DS41_ENGRAM_DIR/$name.sha256-ok"
      if [[ ! -s "$_sidecar" ]]; then
        ds41_problem "Engram digest sidecar missing: $_sidecar (run DS41_ENGRAM_VERSION=$DS41_ENGRAM_VERSION DS41_ENGRAM_DIR=$DS41_ENGRAM_DIR v100/verify_engram.sh)"
        continue
      fi
      _sha=$(awk '{print $1; exit}' "$_sidecar")
      _this_ver=""
      if [[ "$_sha" == "${_want_1214[$name]}" ]]; then
        _this_ver="1214"
      elif [[ "$_sha" == "${_want_1017[$name]}" ]]; then
        _this_ver="1017"
      else
        ds41_problem "Engram sidecar $_sidecar has unrecognized sha256 '$_sha'; re-run v100/verify_engram.sh"
        continue
      fi
      if [[ "$DS41_ENGRAM_VERSION" != "any" && "$_this_ver" != "$DS41_ENGRAM_VERSION" ]]; then
        ds41_problem "Engram shard $name is verified as $_this_ver, but DS41_ENGRAM_VERSION=$DS41_ENGRAM_VERSION is required (never mix 1017 and 1214 Engram shards)"
      fi
      if [[ -n "$_seen_ver" && "$_seen_ver" != "$_this_ver" ]]; then
        ds41_problem "Mixed Engram revisions in $DS41_ENGRAM_DIR ($_seen_ver vs $_this_ver) — never mix 1017 and 1214 shards"
      fi
      _seen_ver="$_this_ver"
    done
  fi
}

ds41_check_port() {
  if ss -ltnH "sport = :$DS41_PORT" 2>/dev/null | grep -q .; then
    ds41_problem "port $DS41_PORT is already in use"
  fi
}

ds41_check_tree() {
  [[ -x "$DS41_PYTHON" ]] || ds41_problem "no python at $DS41_PYTHON (set DS41_PYTHON)"
  if [[ -n "$DS41_TREE" ]]; then
    [[ -f "$DS41_TREE/vllm/models/deepseek_v41/model.py" ]] || \
      ds41_problem "$DS41_TREE has no DeepSeek-V4.1 model"
  fi
}

ds41_check_cli_args() {
  local py="$DS41_PYTHON" out
  [[ -x "$py" ]] || return 0
  if out=$(cd "${DS41_TREE:-/}" && PYTHONPATH="${DS41_TREE:-}" CUDA_VISIBLE_DEVICES="" "$py" -W ignore - "$@" 2>&1 <<'PY'
import sys
from vllm.entrypoints.openai.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
ns = make_arg_parser(FlexibleArgumentParser()).parse_args(sys.argv[1:])
print(f"parsed: tp={ns.tensor_parallel_size} pp={ns.pipeline_parallel_size} async_scheduling={ns.async_scheduling} "
      f"tokenizer_mode={ns.tokenizer_mode} reasoning_parser={ns.reasoning_parser} tool_call_parser={ns.tool_call_parser}")
PY
  ); then
    echo "cli-args     : $(tail -1 <<< "$out")"
  else
    ds41_problem "vLLM rejects the arguments: $(tail -3 <<< "$out" | tr '\n' ' ')"
  fi
}

ds41_main() {
  ds41_parse_args "$@"
  if [[ -z "$DS41_PYTHON" ]]; then
    if [[ -n "$DS41_TREE" ]]; then DS41_PYTHON="$DS41_TREE/.venv/bin/python"; else DS41_PYTHON=$(command -v python3); fi
  fi
  local run_dir="${DS41_TREE:-$DS41_LOG_DIR}"
  local uuids ts log session
  read -r -a uuids <<< "$(ds41_gpu_list)"
  local pp=$(( ${#uuids[@]} / 4 ))
  [[ $(tr ',' '\n' <<< "$DS41_PARTITION" | wc -l) -eq $pp ]] || { echo "partition $DS41_PARTITION != $pp stages" >&2; exit 64; }

  ds41_check_env
  ds41_check_tree
  ds41_check_ram
  ds41_check_gpus "${uuids[@]}"
  ds41_check_shards
  ds41_check_port

  local custom_ar_flag="--no-disable-custom-all-reduce"
  if [[ "$DS41_CUSTOM_ALL_REDUCE" == "0" ]] || { [[ "$DS41_CUSTOM_ALL_REDUCE" == "auto" ]] && (( DS41_STAGE_HAS_NON_NVLINK )); }; then
    custom_ar_flag="--disable-custom-all-reduce"
  fi

  local cuda_vis
  cuda_vis=$(IFS=,; echo "${uuids[*]}")
  local args=(
    --model "$DS41_MODEL"
    --tokenizer "$DS41_TOKENIZER"
    --tokenizer-mode deepseek_v41
    --served-model-name "$DS41_SERVED_NAME"
    --host "$DS41_HOST"
    --port "$DS41_PORT"
    --dtype half
    --load-format "$DS41_LOAD_FORMAT"
    --tensor-parallel-size 4
    --pipeline-parallel-size "$pp"
    --distributed-executor-backend mp
    --max-model-len "$DS41_MAX_MODEL_LEN"
    --max-num-seqs "$DS41_MAX_NUM_SEQS"
    --max-num-batched-tokens "$DS41_MAX_BATCHED_TOKENS"
    --gpu-memory-utilization "$DS41_GPU_UTIL"
    --enable-chunked-prefill
    --enable-prefix-caching
    "$custom_ar_flag"
    --enable-auto-tool-choice
    --tool-call-parser deepseek_v41
    --reasoning-parser deepseek_v4
    --default-chat-template-kwargs '{"thinking": true}'
    --model-loader-extra-config '{"engram_path":"'"$DS41_ENGRAM_DIR"'"}'
  )
  if [[ "$DS41_LOAD_FORMAT" == "safetensors" && -n "$DS41_SAFETENSORS_LOAD_STRATEGY" ]]; then
    args+=(--safetensors-load-strategy "$DS41_SAFETENSORS_LOAD_STRATEGY")
  fi
  if [[ "$DS41_KV_OFFLOAD_GB" =~ ^[0-9]+$ ]] && (( DS41_KV_OFFLOAD_GB > 0 )); then
    args+=(--kv-offloading-size "$DS41_KV_OFFLOAD_GB")
  fi
  if (( DS41_DETERMINISTIC )); then
    args+=(--seed 0 --override-generation-config '{"temperature": 0.0, "top_p": 1.0}')
  fi
  args+=("${DS41_EXTRA_ARGS[@]}" "${DS41_PASSTHRU[@]}")

  ds41_check_cli_args "${args[@]}"

  local env_exports=(
    "CUDA_DEVICE_ORDER=PCI_BUS_ID"
    "CUDA_VISIBLE_DEVICES=$cuda_vis"
    "VLLM_WORKER_MULTIPROC_METHOD=spawn"
    "VLLM_PP_LAYER_PARTITION=$DS41_PARTITION"
    "VLLM_V41_NATIVE=1"
  )
  [[ -n "$DS41_TREE" ]] && env_exports+=("PYTHONPATH=$DS41_TREE")
  (( DS41_DETERMINISTIC )) && env_exports+=("CUBLAS_WORKSPACE_CONFIG=:4096:8")
  local k
  for k in $(compgen -e | grep -E '^(VLLM_V41_|VLLM_DS41_|VLLM_FAST_|VLLM_SM70_|NCCL_|PYTORCH_CUDA_ALLOC_CONF)' | sort); do
    env_exports+=("$k=${!k}")
  done

  local cmd="" e
  for e in "${env_exports[@]}"; do
    cmd+="$(printf '%s=%q ' "${e%%=*}" "${e#*=}")"
  done
  cmd+="$(printf '%q ' "$DS41_PYTHON" -m vllm.entrypoints.openai.api_server "${args[@]}")"

  if (( DS41_DRY_RUN )); then
    echo "dry-run cmd  : $cmd"
    if (( DS41_STRICT && ${#DS41_PROBLEMS[@]} > 0 )); then
      echo "STRICT-FAIL  : ${#DS41_PROBLEMS[@]} problem(s)" >&2
      exit 2
    fi
    return 0
  fi

  if declare -F ds41_pre_launch_hook >/dev/null 2>&1; then
    ds41_pre_launch_hook "${uuids[@]}"
  fi

  mkdir -p "$DS41_LOG_DIR"
  ts=$(date +%Y%m%d-%H%M%S)
  log="$DS41_LOG_DIR/ds41-${DS41_VARIANT}-${ts}.log"
  echo "log          : $log"
  if (( DS41_FOREGROUND )); then
    cd "$run_dir"
    exec bash -c "$cmd"
  fi
  session="ds41-serve-${DS41_VARIANT}"
  tmux kill-session -t "$session" 2>/dev/null || true
  tmux new-session -d -s "$session" \
    "cd $(printf '%q' "$run_dir") && $cmd >> $(printf '%q' "$log") 2>&1; echo EXIT=\$? >> $(printf '%q' "$log")"
  echo "launched     : tmux session $session (attach: tmux attach -t $session); waiting for /health ..."
  local t
  for t in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:${DS41_PORT}/health" >/dev/null 2>&1; then
      echo "ready after $(( t * 10 )) s:"; curl -s "http://127.0.0.1:${DS41_PORT}/v1/models"; echo; return 0
    fi
    tmux has-session -t "$session" 2>/dev/null || { echo "server exited; see $log" >&2; tail -40 "$log" >&2; exit 1; }
    sleep 10
  done
  echo "not healthy after 3600 s; still running in tmux $session, log $log" >&2
  exit 1
}
