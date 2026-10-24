#!/usr/bin/env bash
# ds41-run script: is mixed_8k "main" exact in the sliced arm? Boots the phase-3 S configuration (sliced prefill on, the
# same EXTRA_ENV), sends mixed_8k's main prompt SOLO twice and compares with a run's O / S gate recordings
# (hol_mixed_solo_check.py). A solo request never stages (no decoder), so this is the lone-prefill reference.
#   TREE=/nvme/ds41/wt-hol-p3-gate GATES=/nvme/ds41/runs/20261024T200804Z-hol-phase3b EXTRA_ENV="..." \
#     ds41-run hol-mixed-solo $TREE/scripts/hol_mixed_solo_check.sh
set -u
DIR="${1:?run dir}"
S=/rivet-shared/ds41-v100/scripts; PY=/nvme/ds41/venv/bin/python; WI=/nvme/ds41/wt-integ
W="${TREE:?TREE}"; G="${GATES:?GATES=<run dir with O-gate.json and S-gate.json>}"; RESTORE="${RESTORE:-1}"
source <(sed -n '/^restart()/,/^}/p' $S/ab_graph.sh)
source $S/live_env.sh
# shellcheck disable=SC2206
EXTRA=(${EXTRA_ENV:-})
{
  for f in $WI/vllm/*.so; do [ -e "$W/vllm/$(basename "$f")" ] || cp -a "$f" "$W/vllm/"; done
  git -C "$W" log --oneline -1
  restart "hol-mixed-solo S config" "${LIVE_ENV[@]}" DS41_SERVE_TREE=$W VLLM_DS41_EXL3_ADDON=$W/vllm/_C_ds41_exl3.so \
      DS41_HOST=127.0.0.1 DS41_MAX_NUM_SEQS_OVERRIDE=2 VLLM_DS41_FOLD_DRAFTS=1 VLLM_DS41_SLICED_PREFILL=1 "${EXTRA[@]}" \
    || { echo "restart FAILED"; exit 1; }
  $PY $W/scripts/hol_mixed_solo_check.py --gate-o "$G/O-gate.json" --gate-s "$G/S-gate.json" --out "$DIR/solo.json"
  if [ "$RESTORE" = 1 ]; then unset DS41_HOST; restart "PRODUCTION restore" "${LIVE_ENV[@]}"; fi
} 2>&1 | tee -a "$DIR/summary.txt"
