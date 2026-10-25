#!/usr/bin/env bash
# ds41-run script (rivet/dspark-dbg): DSpark re-tune AFTER the tap-overflow fix (every earlier DSpark number was measured
# with ~42% NaN drafts, see sm70/dspark_taps.py). Usage: ds41-run dspark-retune /nvme/ds41/wt-dspark-dbg/scripts/dspark_retune_gpu.sh
# All arms: LIVE env + this tree + VLLM_DS41_DSPARK_TAP_SHIFT=6 + per-step trace, k = 5. k cannot be re-tuned: the DSpark
# proposer samples one query row per draft (num_query_per_req = k, dflash.py) while the SM70 drafter runs blocks of
# dspark_block_size = 5 and refuses T % 5 != 0 (sm70/dspark.py); k = 10 would run a second, noise-only block the network was
# never trained on. The lever that is left is the p_min truncation (VLLM_DS41_DSPARK_PMIN) and its B=2 gating
# (VLLM_DS41_DSPARK_PMIN_MAX_BATCH=1: truncate only while one request decodes; B=2 verifies the full k).
#   p0        control (k=5, no truncation)
#   p050      p_min 0.5
#   p075      p_min 0.75 (ik_llama default)
#   p075-b1   p_min 0.75, B=1 only
#   p050-b1   p_min 0.5, B=1 only
# Per arm (one boot, ~12 min + ~8 min of benches): dspark_acceptance.py (B=1 tok/s per category, AL, per-position),
# dspark_adapt_bench2.py B=1 and --b2, kl_selfconsistency.py once, trace analysis (NaN-draft steps must be 0).
# Ends with the judge table (scripts/dspark_retune_judge.py) incl. greedy equality of the B=1 texts vs the control.
# RESTORE=0 by default (chain restore_live after it); RESTORE=1 restores LIVE at the end.
set -u
DIR="${1:?run dir}"; G=/nvme/ds41/wt-dspark-dbg; S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python
ARMS="${ARMS:-p0 p050 p075 p075-b1 p050-b1}"
source $S/live_env.sh
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
TREE_ENV=(DS41_SERVE_TREE=$G VLLM_DS41_EXL3_ADDON=$G/vllm/_C_ds41_exl3.so VLLM_DS41_DSPARK_TAP_SHIFT=6)
{ echo "=== dspark-retune $(git -C $G log --oneline -1 | cut -c1-90)  arms: $ARMS"
  for arm in $ARMS; do
    case $arm in
      p0) X=() ;;
      p050) X=(VLLM_DS41_DSPARK_PMIN=0.5) ;;
      p075) X=(VLLM_DS41_DSPARK_PMIN=0.75) ;;
      p075-b1) X=(VLLM_DS41_DSPARK_PMIN=0.75 VLLM_DS41_DSPARK_PMIN_MAX_BATCH=1) ;;
      p050-b1) X=(VLLM_DS41_DSPARK_PMIN=0.5 VLLM_DS41_DSPARK_PMIN_MAX_BATCH=1) ;;
      *) echo "unknown arm $arm"; continue ;;
    esac
    TR="$DIR/trace-$arm.jsonl"
    ( unset DS41_HOST; for v in $(compgen -e | grep '^VLLM_DS41_'); do unset "$v"; done
      restart "dspark-retune arm $arm" "${LIVE_ENV[@]}" "${TREE_ENV[@]}" VLLM_DS41_DSPARK_TRACE=$TR "${X[@]}" ) || { echo "arm $arm: server failed"; continue; }
    L=$(grep "^log" /nvme/ds41/logs/launch-exl3.txt | awk '{print $3}')
    grep -m2 -E "DSpark adaptive draft length|DSpark taps:" "$L" | cut -c1-200
    echo "--- arm $arm: acceptance (B=1, chat, temp 0)"
    python3 $S/dspark_acceptance.py "$DIR/acc-$arm.json" 2>&1 | tail -7
    echo "--- arm $arm: bench2 B=1 / B=2"
    $PY $S/dspark_adapt_bench2.py "$arm" "$DIR/b1-$arm.json" 2>&1 | tail -4
    $PY $S/dspark_adapt_bench2.py "$arm" "$DIR/b2-$arm.json" --b2 2>&1 | tail -4
    echo "--- arm $arm: self-consistency"
    $PY /nvme/ds41/exl3dev/kl_selfconsistency.py --url http://127.0.0.1:8041 2>&1 | tail -4 | tee "$DIR/sc-$arm.txt"
    echo "--- arm $arm: trace ($(ls $DIR/trace-$arm.pp*.jsonl 2>/dev/null | tr '\n' ' '))"
    for f in $DIR/trace-$arm.pp*.jsonl; do $PY -I $G/scripts/dspark_trace_analyze.py "$f" --json "${f%.jsonl}.analysis.json" | grep -E "pos0|NaN-draft|VIOLATION|invariants|non-finite"; done
    echo "errors: $(grep -c -E 'Traceback|OutOfMemory|AssertionError' "$L")"
  done
  echo "=== JUDGE"
  $PY -I $G/scripts/dspark_retune_judge.py "$DIR" $ARMS
} 2>&1 | tee -a "$DIR/summary.txt"
if [ "${RESTORE:-0}" = 1 ]; then source $S/restore_live.sh; restore_live 2>&1 | tee -a "$DIR/summary.txt"; fi
