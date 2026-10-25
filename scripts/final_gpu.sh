#!/usr/bin/env bash
# ds41-run script: the FINAL go-live run of rivet/final-1025 (live 8cd75a8359 + DSpark tap fix + fused decode indexer +
# stage-0 SP-HC / top-k v2). Its numbers are the published benchmark; the judge table is RUN_DIR/judge.md.
#   FINAL_KNOBS="VLLM_DS41_DSPARK_TAP_SHIFT=6 VLLM_DS41_INDEXER_FUSED_DECODE=1 ..." TREE=/nvme/ds41/wt-final \
#     ds41-run final-gpu /nvme/ds41/wt-final/scripts/final_gpu.sh
# Arms (live_env.sh LIVE_ENV with the tree swapped to $TREE, + $FINAL_KNOBS; server on 127.0.0.1:8041; access log):
#   F  max_model_len 1M (KV pool >= 1,048,576): replay_bench (solo 8K/32K/128K + HOL 32K + decode), dspark_adapt_bench2
#      B=1 and --b2, dspark_acceptance, lc_decode 8K / 128K, mixed_prefill_bench2 (seeded, 32K real text), oracle KL
#      (per category), kl_selfconsistency, tool-call smoke; precapture memory lines.
#   V  max_model_len 512K + VLLM_DS41_SLICE_VERIFY=1: staged-slice traffic (mixed 16K / 48K arrivals + HOL 32K), every
#      slice bit-identical to its unsliced re-run (0 "slice verify MISMATCH"), smoke. Verify doubles slice work: V's
#      speeds are NOT benchmark numbers (V_FULL=1 runs F's whole set there too).
# Env: TREE (default /nvme/ds41/wt-final), FINAL_KNOBS (space-separated K=V), ARMS="F V", V_FULL=0, RESTORE=0.
set -u
DIR="${1:?run dir}"
S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python; X=/nvme/ds41/exl3dev
W="${TREE:-/nvme/ds41/wt-final}"; ARMS="${ARMS:-F V}"; RESTORE="${RESTORE:-0}"; V_FULL="${V_FULL:-0}"
U=http://127.0.0.1:8041
mkdir -p "$DIR"
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
source $S/live_env.sh
for f in "$W/build/indexer-fused/ds41_indexer_fused.so" "$W/vllm/_C_ds41_exl3.so" "$W/vllm/_C.abi3.so"; do
  [ -f "$f" ] || { echo "REFUSE: missing $f"; exit 2; }
done
dirty=$(git -C "$W" status --short --untracked-files=no | wc -l)
# shellcheck disable=SC2206
FK=(${FINAL_KNOBS:-})
{
  echo "tree      $W @ $(git -C "$W" rev-parse --short HEAD) (branch $(git -C "$W" rev-parse --abbrev-ref HEAD), $dirty modified files)"
  echo "base      live $LIVE_COMMIT env (live_env.sh) + FINAL_KNOBS: ${FINAL_KNOBS:-<none>}"
  echo "hardware  8x V100-SXM2-32GB, PP2 x TP4, $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) driver"
  echo "model     $(grep -m1 -o 'ds41-exl3-[a-z0-9]*' /rivet-shared/ds41-v100/scripts/serve_gpubox_exl3.sh || echo franken4)"
  echo "started   $(date -u +%FT%TZ)"
} | tee "$DIR/meta.txt"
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
FAIL=0
serve_log() { grep "^log" /nvme/ds41/logs/launch-exl3.txt | awk '{print $3}'; }
boot() { ( unset DS41_HOST; for v in $(compgen -e | grep '^VLLM_DS41_'); do unset "$v"; done
           restart "final arm $1" "${ENV[@]}" DS41_HOST=127.0.0.1 "${FK[@]}" "${@:2}" ); }
run_set() {   # $1 = arm prefix
  local a=$1
  echo "-- replay_bench (solo 8K/32K/128K + HOL 32K + decode)"
  timeout 3000 $PY $S/replay_bench.py --url $U --out "$DIR/$a-replay.json" --label "final-$a" 2>&1 | tail -6
  echo "-- dspark_adapt_bench2 B=1";  timeout 1800 $PY $S/dspark_adapt_bench2.py "final-$a" "$DIR/$a-dec1.json" 2>&1 | tail -5
  echo "-- dspark_adapt_bench2 B=2";  timeout 1800 $PY $S/dspark_adapt_bench2.py "final-$a" "$DIR/$a-dec2.json" --b2 2>&1 | tail -5
  echo "-- dspark_acceptance";        timeout 1800 $PY $S/dspark_acceptance.py "$DIR/$a-accept.json" $U 2>&1 | tail -6
  echo "-- lc_decode 8K / 128K";      timeout 2400 $PY $S/lc_decode.py --ctx 8192,131072 --tokens 300 --out "$DIR/$a-lc.json" 2>&1 | tail -4
  echo "-- mixed_prefill_bench2 32K real text (MPB_SEED=1234)"
  MPB_SEED=1234 timeout 1200 $PY $S/mixed_prefill_bench2.py $U 32768 1 "$TEXT" 2>&1 | grep '^{' | tee "$DIR/$a-mixed.jsonl"
  echo "-- oracle KL (fp32 native reference, per category)"
  $PY $X/oracle_kl_compare.py /nvme/ds41/oracle/kl-native $U 2>&1 | grep -v Warning | tail -14 | tee "$DIR/$a-kl.txt"
  echo "-- self-consistency"
  $PY $X/kl_selfconsistency.py --url $U --tokens 64 2>&1 | tail -n 6 | tee "$DIR/$a-selfcons.txt"
}
smoke() { echo "-- tool-call smoke"; timeout 600 $PY $S/smoke.py $U 2>&1 | tail -6 | tee "$DIR/$1-smoke.txt"; }
checks() {   # $1 arm, $2 min KV tokens
  local L; L=$(serve_log); echo "serve log: $L"
  grep -m1 "GPU KV cache size" "$L" | sed 's/^.*GPU KV/GPU KV/' | tee "$DIR/$1-kv.txt"
  local kv; kv=$(grep -m1 "GPU KV cache size" "$L" | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
  [ -n "$kv" ] && [ "$kv" -ge "$2" ] && echo "KV pool ok ($kv >= $2)" || { echo "KV POOL TOO SMALL ($kv < $2)"; FAIL=1; }
  grep -E "DS41 attn precapture( memory)?:|DS41 fused decode scratch" "$L" | sed 's/^.*DS41 /DS41 /' | sort -u | cut -c1-400 \
    > "$DIR/$1-precapture.txt"; head -6 "$DIR/$1-precapture.txt"
}
post() {   # $1 arm
  local L; L=$(serve_log)
  echo "access-log clients ($1):"; grep -E "POST /v1/" "$L" | grep -oE "INFO: +[0-9.]+" | awk '{print $2}' | sort | uniq -c \
    | tee "$DIR/$1-clients.txt"
  grep -vqE "127\.0\.0\.1" "$DIR/$1-clients.txt" && [ -s "$DIR/$1-clients.txt" ] && { echo "NON-LOCAL CLIENTS SEEN"; FAIL=1; }
  grep -c "Traceback" "$L" | sed "s/^/tracebacks in serve log: /"
  cp "$L" "$DIR/serve-$1.log"
}
arm_F() {
  echo "== arm F (1M) $(date -u +%FT%TZ)"
  if ! boot F; then echo "ARM F FAILED to boot"; FAIL=1; return; fi
  checks F 1048576; run_set F; smoke F; post F
}
arm_V() {
  echo "== arm V (512K + SLICE_VERIFY) $(date -u +%FT%TZ)"
  if ! boot V VLLM_DS41_SLICE_VERIFY=1 DS41_MAX_MODEL_LEN=524288; then echo "ARM V FAILED to boot"; FAIL=1; return; fi
  checks V 524288
  if [ "$V_FULL" = 1 ]; then run_set V; else
    for n in 16384 49152; do MPB_SEED=1234 timeout 1200 $PY $S/mixed_prefill_bench2.py $U $n 1 "$TEXT" 2>&1 | grep '^{'; done
    timeout 1200 $PY $S/replay_bench.py --url $U --skip solo,decode --out "$DIR/V-hol.json" --label final-V 2>&1 | tail -2
  fi
  smoke V
  sleep 5
  local L; L=$(serve_log)
  local bad ok; bad=$(grep -c "slice verify MISMATCH" "$L"); ok=$(grep -c "DS41 slice verify ok" "$L")
  echo "$([ "$bad" = 0 ] && [ "$ok" -ge 1 ] && echo PASS || echo FAIL): $bad MISMATCH lines, $ok ok lines" | tee "$DIR/V-verify.txt"
  for r in 0 1; do grep "DS41 slice verify ok: stage $r" "$L" | tail -1 | sed 's/^.*DS41 slice/DS41 slice/' | cut -c1-200 \
    | tee -a "$DIR/V-verify.txt"; done
  grep "slice verify MISMATCH" "$L" | head -8 | sed 's/^.*DS41 slice/DS41 slice/' | cut -c1-240
  [ "$bad" = 0 ] && [ "$ok" -ge 1 ] || { echo "SLICE VERIFY FAILED"; FAIL=1; }
  post V
}
for a in $ARMS; do case $a in F) arm_F ;; V) arm_V ;; *) echo "unknown arm $a"; FAIL=1 ;; esac; done
echo "finished  $(date -u +%FT%TZ)" >> "$DIR/meta.txt"
$PY "$W/scripts/final_judge.py" "$DIR"
if [ "$RESTORE" = 1 ]; then source $S/restore_live.sh; restore_live; fi
echo "FINAL RUN $([ $FAIL = 0 ] && echo DONE || echo 'DONE WITH FAILURES') -> $DIR/judge.md"
