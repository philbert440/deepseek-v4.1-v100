#!/usr/bin/env bash
# ds41-run script: stage-0 prefill gate for rivet/stage0-prefill (VLLM_DS41_SP_HC sequence-parallel HC glue +
# VLLM_DS41_INDEXER_TOPK_V2 + VLLM_DS41_MOE_RANK_TIMING).
#   TREE=/nvme/ds41/wt-s0 ds41-run stage0-gpu /nvme/ds41/wt-s0/scripts/stage0_gpu.sh
# Arms (live_env.sh LIVE_ENV with the tree swapped to $TREE, server on 127.0.0.1:8041, access log checked):
#   S  live env + VLLM_DS41_SP_HC=1 VLLM_DS41_INDEXER_TOPK_V2=1 VLLM_DS41_MOE_RANK_TIMING=100 at 1M: KV pool (>= 1M),
#      replay_bench (solo 8K/32K/128K + HOL 32K + decode), mixed_prefill_bench2 (seeded, 32K real text), fp32-oracle
#      native KL (judge vs live 0.0358) + kl_selfconsistency, the per-rank MoE timing lines (which rank arrives late)
#   V  the same knobs + SLICED_PREFILL verify at max_model_len 512K (VLLM_DS41_SLICE_VERIFY=1): every stage-0 slice
#      must be bit-identical to its own unsliced re-run (the SP glue runs in both; "slice verify MISMATCH" must be 0)
# RESTORE=0 (default). Env: TREE, ARMS="S V", RESTORE.
set -u
DIR="${1:?run dir}"
S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python
W="${TREE:-/nvme/ds41/wt-s0}"; ARMS="${ARMS:-S V}"; RESTORE="${RESTORE:-0}"
U=http://127.0.0.1:8041
mkdir -p "$DIR"
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
source $S/live_env.sh
for f in "$W/build/indexer-fused/ds41_indexer_fused.so" "$W/vllm/_C_ds41_exl3.so" "$W/vllm/_C.abi3.so"; do
  [ -f "$f" ] || { echo "REFUSE: missing $f"; exit 2; }
done
echo "tree: $W @ $(git -C "$W" rev-parse --short HEAD) ($(git -C "$W" status --short --untracked-files=no | wc -l) modified)"
TEXT=$DIR/realtext.txt
[ -s "$TEXT" ] || find "$W/docs" -name '*.md' | sort | xargs cat > "$TEXT"
ENV=()
for kv in "${LIVE_ENV[@]}"; do
  case "$kv" in
    DS41_SERVE_TREE=*) ENV+=("DS41_SERVE_TREE=$W") ;;
    VLLM_DS41_EXL3_ADDON=*) ENV+=("VLLM_DS41_EXL3_ADDON=$W/vllm/_C_ds41_exl3.so") ;;
    *) ENV+=("$kv") ;;
  esac
done
KNOBS=(DS41_HOST=127.0.0.1 VLLM_DS41_SP_HC=1 VLLM_DS41_INDEXER_TOPK_V2=1 VLLM_DS41_MOE_RANK_TIMING=100
       VLLM_DS41_STAGE_TIMING_EVERY=50)
FAIL=0
serve_log() { grep "^log" /nvme/ds41/logs/launch-exl3.txt | awk '{print $3}'; }
boot() { ( unset DS41_HOST; for v in $(compgen -e | grep '^VLLM_DS41_'); do unset "$v"; done
           restart "stage0 arm $1" "${ENV[@]}" "${KNOBS[@]}" "${@:2}" ); }
common_checks() {   # $1 arm, $2 min KV tokens
  local L; L=$(serve_log); echo "serve log: $L"
  grep -m1 "GPU KV cache size" "$L" | sed 's/^.*GPU KV/GPU KV/'
  local kv; kv=$(grep -m1 "GPU KV cache size" "$L" | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
  [ -n "$kv" ] && [ "$kv" -ge "$2" ] && echo "KV pool ok ($kv >= $2)" || { echo "KV POOL TOO SMALL ($kv < $2)"; FAIL=1; }
  echo "access-log clients:"; grep -E "POST /v1/" "$L" | grep -oE "INFO: +[0-9.]+" | awk '{print $2}' | sort | uniq -c
  grep -c "Traceback" "$L" | sed "s/^/tracebacks in serve log: /"
  echo "-- per-rank MoE timing (last line per layer / rank; smallest 'ar' = last arriver):"
  grep "DS41 moe rank timing" "$L" | sed 's/^.*DS41 moe/DS41 moe/' | sort -t' ' -k5,5n -k7,7n | awk '!seen[$5 $7]++' | head -80 \
    | tee "$DIR/moe-rank-timing-$1.txt" | head -16
  cp "$L" "$DIR/serve-$1.log"
}
arm_S() {
  echo "== arm S $(date -u +%FT%TZ)"
  if ! boot S; then echo "ARM S FAILED to boot"; FAIL=1; return; fi
  ts=$(date -u +%H%M%S)
  echo "-- replay_bench (solo 8K/32K/128K + HOL 32K + decode)"
  timeout 2400 $PY $S/replay_bench.py --url $U --out "$DIR/replay-$ts.json" --label stage0-S 2>&1 | tail -8
  echo "-- mixed_prefill_bench2 32K real text (seeded)"
  timeout 1200 $PY $S/mixed_prefill_bench2.py $U 32768 1 "$TEXT" 2>&1 | tail -3
  echo "-- fp32-oracle native KL (live 0.0358)"
  $PY /nvme/ds41/exl3dev/oracle_kl_compare.py /nvme/ds41/oracle/kl-native $U 2>&1 | grep -v Warning | tail -14
  echo "-- self-consistency"; $PY /nvme/ds41/exl3dev/kl_selfconsistency.py --url $U --tokens 64 2>&1 | tail -n 4
  common_checks S 1048576
}
arm_V() {
  echo "== arm V (SLICE_VERIFY at 512K) $(date -u +%FT%TZ)"
  if ! boot V VLLM_DS41_SLICE_VERIFY=1 DS41_MAX_MODEL_LEN=524288; then echo "ARM V FAILED to boot"; FAIL=1; return; fi
  echo "-- mixed bench 16K + 48K real text (stages a decoder + arrivals -> slices on both stages)"
  for n in 16384 49152; do timeout 1200 $PY $S/mixed_prefill_bench2.py $U $n 1 "$TEXT" 2>&1 | tail -2; done
  timeout 900 $PY $S/replay_bench.py --url $U --skip solo,decode --out "$DIR/replay-V.json" --label stage0-V 2>&1 | tail -3
  sleep 5
  local L; L=$(serve_log)
  local bad ok; bad=$(grep -c "slice verify MISMATCH" "$L"); ok=$(grep -c "DS41 slice verify ok" "$L")
  echo "slice verify: $ok ok lines, $bad MISMATCH lines"
  grep "slice verify MISMATCH" "$L" | head -8 | sed 's/^.*DS41 slice/DS41 slice/' | cut -c1-240
  for r in 0 1; do grep "DS41 slice verify ok: stage $r" "$L" | tail -1 | sed 's/^.*DS41 slice/DS41 slice/' | cut -c1-200; done
  [ "$bad" = 0 ] && [ "$ok" -ge 1 ] || { echo "SLICE VERIFY FAILED"; FAIL=1; }
  common_checks V 524288
}
for a in $ARMS; do case $a in S) arm_S ;; V) arm_V ;; *) echo "unknown arm $a"; FAIL=1 ;; esac; done
if [ "$RESTORE" = 1 ]; then source $S/restore_live.sh; restore_live; fi
echo "STAGE0 GATE $([ $FAIL = 0 ] && echo DONE || echo 'DONE WITH FAILURES') -> $DIR (judge: oracle KL vs 0.0358, self-consistency PASS, solo/HOL prefill vs live 2985/3231/3194 and 1616/56.9, V 0 mismatches)"
