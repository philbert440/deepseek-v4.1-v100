#!/usr/bin/env bash
# ds41-run script (rivet/dspark-dbg): DSpark pos0-acceptance investigation (AGENT.md "pos0 capped at ~0.49").
# Usage: ds41-run dspark-dbg /nvme/ds41/wt-dspark-dbg/scripts/dspark_dbg_gpu.sh   (or: bash this.sh RUN_DIR)
# Arms (each = one restart of :8041 on the LIVE env + this tree, single stream, scripts/dspark_acceptance.py):
#   T  live config + VLLM_DS41_DSPARK_TRACE (per-step trace; read-only instrumentation, greedy output unchanged)
#   E  T + drafter EAGER (speculative-config enforce_eager): graph-vs-eager drafter A/B
#   F  T + VLLM_DS41_FOLD_DRAFTS=0 (separate take_draft_token_ids RPC; SLICED_PREFILL=0, which requires FOLD)
#   N  T + VLLM_DS41_DSPARK_TAP_SHIFT=6 (FP16 overflow guard on the drafter taps; the fix under test)
#   S8 T + VLLM_DS41_DSPARK_TAP_SHIFT=8 (only if N still reports non-finite rows)
# ARMS="N" by default (T E F ran 2026-10-25 02:14Z: identical, pos0 0.458, 1200/2838 NaN-draft steps); RESTORE=1 (default) restores LIVE at the end via restore_live (skipped while the hold flag exists).
set -u
DIR="${1:?run dir}"; G=/nvme/ds41/wt-dspark-dbg; S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python
ARMS="${ARMS:-N}"
source $S/live_env.sh
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
SIZES='{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,16,24]}'
HF='{"dspark_block_size": 5, "dspark_noise_token_id": 128799, "dspark_target_layer_ids": [37, 38, 39], "dspark_markov_rank": 256, "dspark_n_routed_experts": 128, "dspark_n_activated_experts": 3, "n_mtp_layers": 3}'
printf '%s\n' --hf-overrides "$HF" --speculative-config '{"method": "dspark", "num_speculative_tokens": 5, "enforce_eager": true}' \
  --compilation-config "$SIZES" > "$DIR/cli-eager.txt"
TREE_ENV=(DS41_SERVE_TREE=$G VLLM_DS41_EXL3_ADDON=$G/vllm/_C_ds41_exl3.so)
{ echo "=== dspark-dbg $(git -C $G log --oneline -1 | cut -c1-90)"
  ( cd $G && CUDA_VISIBLE_DEVICES="" PYTHONPATH=$G timeout 600 $PY -m pytest -q -p no:cacheprovider \
      tests/v1/spec_decode/test_ds41_dspark_trace.py tests/v1/spec_decode/test_ds41_dspark_adaptive.py 2>&1 | tail -2 )
  for arm in $ARMS; do
    case $arm in
      T) X=() ;;
      E) X=(DS41_EXTRA_CLI_FILE=$DIR/cli-eager.txt) ;;
      F) X=(VLLM_DS41_FOLD_DRAFTS=0 VLLM_DS41_SLICED_PREFILL=0) ;;
      N) X=(VLLM_DS41_DSPARK_TAP_SHIFT=6) ;;
      S8) X=(VLLM_DS41_DSPARK_TAP_SHIFT=8) ;;
      *) echo "unknown arm $arm"; continue ;;
    esac
    TR="$DIR/trace-$arm.jsonl"
    ( unset DS41_HOST; for v in $(compgen -e | grep '^VLLM_DS41_'); do unset "$v"; done
      restart "dspark-dbg arm $arm" "${LIVE_ENV[@]}" "${TREE_ENV[@]}" VLLM_DS41_DSPARK_TRACE=$TR "${X[@]}" ) || { echo "arm $arm: server failed"; continue; }
    echo "--- arm $arm: acceptance (single stream, chat, temp 0; baseline T 2026-10-25: code .49 struct .49 math .49 chat .45 prose .40)"
    python3 $S/dspark_acceptance.py "$DIR/acc-$arm.json" 2>&1 | tail -7
    echo "--- arm $arm: trace analysis ($(ls $DIR/trace-$arm.pp*.jsonl 2>/dev/null | tr '\n' ' '))"
    for f in $DIR/trace-$arm.pp*.jsonl; do $PY -I $G/scripts/dspark_trace_analyze.py "$f" --json "${f%.jsonl}.analysis.json"; done
  done
} 2>&1 | tee -a "$DIR/summary.txt"
if [ "${RESTORE:-1}" = 1 ]; then source $S/restore_live.sh; restore_live 2>&1 | tee -a "$DIR/summary.txt"; fi
