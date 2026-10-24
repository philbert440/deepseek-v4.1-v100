#!/usr/bin/env bash
# ds41-run script (hol-design.md Phase 1, model/worker half): layer-sliced prefill bit-identity gate + bench.
#   TREE=/nvme/ds41/<merged worktree> ds41-run hol-phase1-gpu <TREE>/scripts/hol_phase1_gpu.sh
# Needs a tree with BOTH halves merged (rivet/hol-sched: scheduler emits SliceDirectives; rivet/hol-model: this branch,
# forward_slice + vllm/v1/worker/ds41_sliced_prefill.py; rivet/hol-engram: Engram slice lane). Refuses otherwise.
# Arms (live launch env + VLLM_DS41_FOLD_DRAFTS=1, every server on 127.0.0.1:8041, max_num_seqs=2):
#   O  VLLM_DS41_SLICED_PREFILL=0                        replay_gate record (solo requests: reference for S)
#   V  SLICED_PREFILL=1 SLICE_VERIFY=1, max_model_len 512K (the verify reference buffers, ~50 MiB/GPU, are debug-only
#      and not in the 1M budget)                         every staged chunk re-run unsliced on each stage and compared
#                                                        bit for bit (KV blocks of the chunk + final stream/pre); the serve
#                                                        log must have 0 "slice verify MISMATCH" and >= 1 "slice verify ok"
#   S  SLICED_PREFILL=1                                  mixed bench real-text + random ids (16K/48K x2), replay_bench,
#                                                        replay_gate vs O (solo requests never stage: must be identical)
# Per arm: KV pool ("GPU KV cache size"; O and S must keep max_model_len 1M = 1,048,576 -- a refusal fails the gate at
# once and skips the remaining arms), slice memory line ("DS41 sliced prefill: stage ..."), slice timing, errors,
# access-log clients (must be 127.0.0.1 only). RESTORE=1 (default): relaunch production (wt-integ, live env) at the end.
# Env: TREE (required), ARMS="O V S", EVERY=50, RESTORE=1, S0_LAYERS (VLLM_DS41_SLICE_LAYERS_S0, default unset = 3),
#      EXTRA_ENV (more K=V for the sliced arms; the O arm gets them too, so knobs that change numerics compare fairly).
set -u
DIR="${1:?run dir}"
S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python; WI=/nvme/ds41/wt-integ
W="${TREE:?TREE=<worktree with hol-sched + hol-model + hol-engram merged>}"
ARMS="${ARMS:-O V S}"; EVERY="${EVERY:-50}"; RESTORE="${RESTORE:-1}"
TEXT=$DIR/realtext.txt
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
source $S/live_env.sh                       # LIVE_ENV (canonical live config)
serve_log() { grep "^log" /nvme/ds41/logs/launch-exl3.txt | awk '{print $3}'; }
clients() { echo "access-log clients ($1):"; grep -E "POST /v1/" "$(serve_log)" | grep -oE "INFO: +[0-9.]+" | awk '{print $2}' | sort | uniq -c; }
U=http://127.0.0.1:8041
SLICE_ENV=(VLLM_DS41_FOLD_DRAFTS=1 VLLM_DS41_SLICE_TIMING_EVERY=$EVERY VLLM_DS41_STAGE_TIMING_EVERY=$EVERY)
[ -n "${S0_LAYERS:-}" ] && SLICE_ENV+=(VLLM_DS41_SLICE_LAYERS_S0=$S0_LAYERS)
# EXTRA_ENV="K=V K=V": added to every sliced arm, e.g. Phase 3 sub-layer slices:
#   EXTRA_ENV="VLLM_DS41_SLICE_S1_ATTN_PARTS=auto VLLM_DS41_SLICE_POLICY=adaptive VLLM_DS41_SLICE_SEGMENT_TIMING=50"
# shellcheck disable=SC2206
[ -n "${EXTRA_ENV:-}" ] && SLICE_ENV+=($EXTRA_ENV)
FAIL=0
ABORT=0
kv_pool() {   # KV pool of the current serve log + the 1M check
  local L; L=$(serve_log); local line; line=$(grep -m1 "GPU KV cache size" "$L" 2>/dev/null | sed 's/^.*GPU KV/GPU KV/')
  echo "KV pool: ${line:-<not found>}"
  local n; n=$(echo "$line" | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
  if [ -n "$n" ] && [ "${2:-1048576}" -gt 0 ] && [ "$n" -lt "${2:-1048576}" ]; then
    echo "$1: KV pool $n < ${2:-1048576}"; return 1; fi
  return 0
}

boot() {   # $1 tag, $2.. env
  local tag=$1; shift
  echo; echo "=== $tag $*"
  # LIVE_ENV first: its DS41_SERVE_TREE / EXL3_ADDON point at wt-integ, the later assignments win
  restart "hol-phase1 $tag" "${LIVE_ENV[@]}" DS41_SERVE_TREE=$W VLLM_DS41_EXL3_ADDON=$W/vllm/_C_ds41_exl3.so \
      DS41_HOST=127.0.0.1 DS41_MAX_NUM_SEQS_OVERRIDE=2 "${SLICE_ENV[@]}" "$@" \
    || { echo "$tag: restart FAILED"; L=$(serve_log)
         grep -m1 "GPU KV cache size" "$L" 2>/dev/null | sed 's/^.*GPU KV/GPU KV/'
         grep -E "DS41 sliced prefill: stage" "$L" 2>/dev/null | sed 's/^.*DS41 sliced/DS41 sliced/' | sort -u | cut -c1-300
         if grep -q -i -E "KV cache.*(max.model.len|max_model_len)|max_model_len.*KV cache|larger than the maximum number of tokens" "$L" 2>/dev/null; then
           echo "$tag: REFUSED at max_model_len (KV pool too small) -- failing fast"; ABORT=1; fi
         grep -E "Error|error" "$L" 2>/dev/null | tail -5 | cut -c1-300; FAIL=1; return 1; }
  L=$(serve_log); echo "serve log: $L"; ss -ltnH "sport = :8041" | awk '{print "listen", $4}'
  kv_pool "$tag" "${KV_MIN:-1048576}" || { FAIL=1; ABORT=1; return 1; }
  grep -E "DS41 sliced prefill: stage" "$L" | sed 's/^.*DS41 sliced/DS41 sliced/' | sort -u | cut -c1-300
}

tail_report() {   # $1 tag
  local L; L=$(serve_log)
  echo "-- $1 slice timing (last per stage):"; for r in 0 1; do grep "DS41 slice timing stage $r" "$L" | tail -1 | cut -c1-200; done
  echo "-- $1 per-stage slice memory / low-row save:"
  grep -E "DS41 sliced prefill: stage [0-9]+ (saves|/)" "$L" | sed 's/^.*DS41 sliced/DS41 sliced/' | sort -u | cut -c1-260
  echo "-- $1 slice segments (VLLM_DS41_SLICE_SEGMENT_TIMING; last per stage/part):"
  grep "DS41 slice segments" "$L" | sed 's/^.*DS41 slice segments/DS41 slice segments/' | sort | uniq | tail -12 | cut -c1-300
  echo "-- $1 evacuations (main batch > R0 while a chunk was held): $(grep -c 'evacuating' "$L")"
  echo "-- $1 errors in log: $(grep -c -E 'Traceback|OutOfMemory|EngineDeadError' "$L")"
  grep -E "Traceback|Error" "$L" | grep -v "multiproc_executor.py:888\]   " | sort -u | tail -4 | cut -c1-300
  clients "$1"
}

arm_O() {
  boot O VLLM_DS41_SLICED_PREFILL=0 || return
  $PY $S/replay_gate.py record "$DIR/O-gate.json" --url $U 2>&1 | tail -1
  tail_report O
}

arm_V() {
  KV_MIN=524288 boot V VLLM_DS41_SLICED_PREFILL=1 VLLM_DS41_SLICE_VERIFY=1 DS41_MAX_MODEL_LEN=524288 || return
  echo "-- V mixed bench (verify on: slow by design; numbers not comparable)"
  $PY $S/mixed_prefill_bench.py $U 16384 1 "$TEXT" 2>&1 | tail -2
  $PY $S/mixed_prefill_bench.py $U 16384 1 2>&1 | tail -2
  local L; L=$(serve_log)
  local bad ok
  bad=$(grep -c -i -E "slice.?verify.*(mismatch|differ|FAIL)" "$L")
  ok=$(grep -c "DS41 slice verify ok" "$L")
  echo "-- V verify: mismatch lines=$bad ok lines=$ok"
  grep -i -E "slice.?verify.*(mismatch|differ|FAIL)" "$L" | head -12 | sed 's/^.*DS41 slice/DS41 slice/' | cut -c1-260
  for r in 0 1; do grep "DS41 slice verify ok: stage $r" "$L" | tail -1 | sed 's/^.*DS41 slice/DS41 slice/' | cut -c1-200; done
  if [ "$bad" != 0 ] || [ "$ok" = 0 ]; then echo "V: BIT-IDENTITY GATE FAILED"; FAIL=1; else echo "V: BIT-IDENTITY GATE PASS"; fi
  tail_report V
}

arm_S() {
  boot S VLLM_DS41_SLICED_PREFILL=1 || return
  echo "-- S mixed bench, real text"; for n in 16384 49152; do $PY $S/mixed_prefill_bench.py $U $n 2 "$TEXT" 2>&1 | tail -2; done
  echo "-- S mixed bench, random ids"; for n in 16384 49152; do $PY $S/mixed_prefill_bench.py $U $n 2 2>&1 | tail -2; done
  echo "-- S replay_bench (solo / hol 32K / decode)"
  $PY $S/replay_bench.py --url $U --label hol-phase1-S --out "$DIR/S-replay-bench.json" 2>&1 | tail -1
  $PY $S/replay_gate.py record "$DIR/S-gate.json" --url $U 2>&1 | tail -1
  if [ -f "$DIR/O-gate.json" ]; then echo "--- O vs S"; $PY $S/replay_gate.py compare "$DIR/O-gate.json" "$DIR/S-gate.json" 2>&1 | tail -24; fi
  tail_report S
}

{
  cd "$W" || exit 1
  if [ "$(git status --short | grep -v '^??' | wc -l)" != 0 ]; then echo "ABORT: $W dirty"; exit 1; fi
  git log --oneline -6 | cut -c1-110
  grep -q "forward_slice" vllm/models/deepseek_v41/sm70/model.py && [ -f vllm/v1/worker/ds41_sliced_prefill.py ] \
    || { echo "ABORT: $W lacks the hol-model half (forward_slice / ds41_sliced_prefill.py)"; exit 1; }
  grep -q "ds41_slices" vllm/v1/core/sched/scheduler.py \
    || { echo "ABORT: $W lacks the hol-sched half (scheduler never emits SliceDirectives: nothing to test)"; exit 1; }
  grep -q "def begin_slice" vllm/models/deepseek_v41/common/engram_host.py \
    || { echo "ABORT: $W lacks the Engram slice lane (rivet/hol-engram)"; exit 1; }
  # Python-only changes on top of wt-integ: reuse its compiled extensions (untracked, *.so ignored)
  for f in $WI/vllm/*.so; do [ -e "$W/vllm/$(basename "$f")" ] || cp -a "$f" "$W/vllm/"; done
  echo "extensions: $(ls $W/vllm/*.so | wc -l) in $W"
  echo "--- CPU unit tests (no GPU)"
  CUDA_VISIBLE_DEVICES= PYTHONPATH=$W $PY -m pytest -q -p no:cacheprovider tests/models/deepseek_v41/test_sliced_prefill.py \
      tests/models/deepseek_v41/test_engram_slice.py 2>&1 | tail -1
  [ -s "$TEXT" ] || find $W/docs -name '*.md' | sort | xargs cat > "$TEXT"
  echo "real-text file: $(wc -c < "$TEXT") bytes"
  for a in $ARMS; do
    [ "$ABORT" = 1 ] && { echo "skipping arm $a (fail-fast)"; continue; }
    case $a in O) arm_O ;; V) arm_V ;; S) arm_S ;; *) echo "unknown arm $a" ;; esac
  done
  echo; [ "$FAIL" = 0 ] && echo "PHASE1 MODEL GATE: PASS" || echo "PHASE1 MODEL GATE: FAIL"
  if [ "$RESTORE" = 1 ]; then
    echo; echo "=== restore production (wt-integ $(git -C $WI log --oneline -1 | cut -c1-60), live env, 0.0.0.0)"
    unset DS41_HOST
    restart "PRODUCTION restore" "${LIVE_ENV[@]}" && ss -ltnH "sport = :8041" | awk '{print "listen", $4}'
  fi
} 2>&1 | tee -a "$DIR/summary.txt"
