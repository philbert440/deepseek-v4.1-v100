#!/usr/bin/env bash
# ds41-run script: VLLM_DS41_INDEXER_FUSED_DECODE gate (graph-capturable fused decode indexer, rivet/fused-decode).
#   TREE=/nvme/ds41/wt-fdec ds41-run fused-decode-gpu /nvme/ds41/wt-fdec/scripts/fused_decode_gpu.sh
# 1. GPU 0 only (server stopped first): tests/models/deepseek_v41/test_indexer_fused_decode_gpu.py (kernels vs torch
#    models, sets vs today's decode path or near-ties, CUDA-graph capture/replay == eager) + ds41_fused_decode_bench.py
#    (layer 20 + one reindex layer, today vs fused, T 1..16, n 8K / 128K / 1M). <= 5 min.
# 2. live env (live_env.sh LIVE_ENV, tree swapped to $TREE) + VLLM_DS41_INDEXER_FUSED_DECODE=1 on 127.0.0.1:8041
#    (ATTN_PRECAPTURE as live): KV pool (must stay >= 1,048,576 tokens = max_model_len) and the precapture memory lines,
#    dspark_adapt_bench2 B=1 and --b2, lc_decode 8K / 128K single stream, fp32-oracle native KL (oracle_kl_compare.py)
#    and kl_selfconsistency; access-log clients; tracebacks. RESTORE=0 (default; 1 = restore_live at the end).
set -u
DIR="${1:?run dir}"
S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python
W="${TREE:-/nvme/ds41/wt-fdec}"; RESTORE="${RESTORE:-0}"
U=http://127.0.0.1:8041
mkdir -p "$DIR"
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
source $S/live_env.sh
for f in "$W/build/indexer-fused/ds41_indexer_fused.so" "$W/vllm/_C_ds41_exl3.so" "$W/vllm/_C.abi3.so"; do
  [ -f "$f" ] || { echo "REFUSE: missing $f"; exit 2; }
done
echo "tree: $W @ $(git -C "$W" rev-parse --short HEAD) ($(git -C "$W" status --short --untracked-files=no | wc -l) modified)"
FAIL=0
echo "== 1. unit test + microbench on GPU 0 ($(date -u +%FT%TZ))"
tmux send-keys -t ds41-serve-pp2tp4-dev C-c 2>/dev/null
for i in $(seq 1 90); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  [ "${used:-99999}" -lt 1024 ] && break; sleep 2; done
( cd "$W" && DS41_FDEC_GPU=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$W timeout 300 $PY -m pytest -q -s -p no:cacheprovider \
    tests/models/deepseek_v41/test_indexer_fused_decode_gpu.py 2>&1 | grep -vE "Warning|warnings.warn" | tail -40 ) \
  | tee "$DIR/unit.txt"
grep -qE "[0-9]+ passed" "$DIR/unit.txt" && ! grep -qE "[0-9]+ failed|error" "$DIR/unit.txt" || { echo "UNIT TEST FAILED"; FAIL=1; }
( cd "$W" && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$W timeout 180 $PY scripts/ds41_fused_decode_bench.py \
    --ctx 8192,131072,1048576 --T 1,2,6,12,16 2>&1 | grep -v Warning ) | tee "$DIR/bench.txt"
if [ $FAIL != 0 ]; then echo "GATE STOPPED: unit test failed, server not booted"; exit 1; fi

echo "== 2. server: live env + VLLM_DS41_INDEXER_FUSED_DECODE=1 ($(date -u +%FT%TZ))"
ENV=()
for kv in "${LIVE_ENV[@]}"; do
  case "$kv" in
    DS41_SERVE_TREE=*) ENV+=("DS41_SERVE_TREE=$W") ;;
    VLLM_DS41_EXL3_ADDON=*) ENV+=("VLLM_DS41_EXL3_ADDON=$W/vllm/_C_ds41_exl3.so") ;;
    *) ENV+=("$kv") ;;
  esac
done
if ! ( unset DS41_HOST; for v in $(compgen -e | grep '^VLLM_DS41_'); do unset "$v"; done
       restart "fused decode gate" "${ENV[@]}" DS41_HOST=127.0.0.1 VLLM_DS41_INDEXER_FUSED_DECODE=1 ); then
  echo "BOOT FAILED"; FAIL=1
else
  L=$(grep "^log" /nvme/ds41/logs/launch-exl3.txt | awk '{print $3}')
  echo "serve log: $L"
  grep -m1 "GPU KV cache size" "$L" | sed 's/^.*GPU KV/GPU KV/' | tee "$DIR/kv.txt"
  kv=$(grep -m1 "GPU KV cache size" "$L" | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
  [ -n "$kv" ] && [ "$kv" -ge 1048576 ] && echo "KV pool fits 1M ($kv >= 1048576)" || { echo "KV POOL BELOW 1M ($kv)"; FAIL=1; }
  grep -E "DS41 attn precapture( memory)?:" "$L" | grep -v "Unknown" | sed 's/^.*DS41 attn/DS41 attn/' | sort -u | cut -c1-400 \
    | tee "$DIR/precapture.txt"
  ts=$(date -u +%H%M%S)
  echo "-- dspark_adapt_bench2 B=1"; $PY $S/dspark_adapt_bench2.py fdec "$DIR/fdec-dec1-$ts.json" 2>&1 | tail -4
  echo "-- dspark_adapt_bench2 B=2"; $PY $S/dspark_adapt_bench2.py fdec "$DIR/fdec-dec2-$ts.json" --b2 2>&1 | tail -4
  echo "-- lc decode 8K / 128K"; timeout 1800 $PY $S/lc_decode.py --ctx 8192,131072 --tokens 300 --out "$DIR/lc.json" 2>&1 | tail -6
  echo "-- fp32-oracle native KL"; $PY /nvme/ds41/exl3dev/oracle_kl_compare.py /nvme/ds41/oracle/kl-native $U 2>&1 | grep -v Warning | tail -14
  echo "-- self-consistency"; $PY /nvme/ds41/exl3dev/kl_selfconsistency.py --url $U --tokens 64 2>&1 | tail -n 4
  echo "access-log clients:"; grep -E "POST /v1/" "$L" | grep -oE "INFO: +[0-9.]+" | awk '{print $2}' | sort | uniq -c
  grep -c "Traceback" "$L" | sed "s/^/tracebacks in serve log: /"
  cp "$L" "$DIR/serve.log"
fi
if [ "$RESTORE" = 1 ]; then source $S/restore_live.sh; restore_live; fi
echo "FUSED DECODE GATE $([ $FAIL = 0 ] && echo DONE || echo 'DONE WITH FAILURES') -> $DIR (judge: oracle KL vs live 0.0358, self-consistency PASS, decode tok/s vs live)"
