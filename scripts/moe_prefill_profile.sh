#!/usr/bin/env bash
# ds41-run script (single GPU, <= 5 min, server must be down or GPU 0 free): stall profile of the EXL3 row-tiled MoE
# prefill kernel at T=1016 with the LIVE routing (scripts/ds41_moe_prefill_microbench.py: one stage-0 layer, TP rank
# 0's experts, random trellis words, routing from /nvme/ds41/spill-ranking/v1-ab24). Decides whether the persistent
# kernel of docs/moe_prefill_persistent.md is built (diagnosis to confirm: decode-throughput-bound -- warp stalls on
# scattered 16-bit trellis loads / long scoreboard with low achieved occupancy -- not HBM- or tensor-core-bound).
#   TREE=/nvme/ds41/wt-s0 ds41-run moe-prefill-profile /nvme/ds41/wt-s0/scripts/moe_prefill_profile.sh
# Outputs in the run dir: bench.txt (ms per pass vs HBM / decode-ALU / HMMA floors, layers 5 and 14), ncu.txt
# (per-kernel: duration, achieved occupancy, SM / DRAM throughput, issue-slot utilisation, warp-stall breakdown for the
# tiled kernels; --launch-count bounds the time), nsys.txt (kernel time table of one pass).
set -u
DIR="${1:?run dir}"
W="${TREE:-/nvme/ds41/wt-s0}"; PY=/nvme/ds41/venv/bin/python
NCU=/usr/local/cuda-12.8/nsight-compute/ncu; NSYS=/usr/local/cuda-12.8/nsight-systems/nsys
mkdir -p "$DIR"
export CUDA_VISIBLE_DEVICES="${GPU:-0}" PYTHONPATH=$W
B=$W/scripts/ds41_moe_prefill_microbench.py
echo "== microbench $(date -u +%FT%TZ) (tree $W @ $(git -C "$W" rev-parse --short HEAD))"
for L in 5 14; do timeout 300 $PY $B --layer $L --T 1016 --iters 10 2>&1 | grep -v Warning; done | tee "$DIR/bench.txt"
echo "-- dense path off (every expert row-tiled) and 64-row tiers only, for the kernel-shape sensitivity:"
{ timeout 300 $PY $B --layer 5 --dense-min 0 2>&1; timeout 300 $PY $B --layer 5 --tiers 0,0 2>&1; } | grep -v Warning | tee -a "$DIR/bench.txt"
echo "== ncu (tiled kernels, first 6 launches = one pass's gate/up + down tiers) $(date -u +%FT%TZ)"
timeout 600 $NCU --kernel-name regex:exl3_tiled --launch-count 6 \
  --section SpeedOfLight --section Occupancy --section WarpStateStats --section SchedulerStats --section LaunchStats \
  --section MemoryWorkloadAnalysis \
  $PY $B --layer 5 --once 2>&1 | grep -vE "^==PROF==|Warning" > "$DIR/ncu.txt" || echo "ncu failed (see $DIR/ncu.txt)"
grep -E "exl3_tiled|Duration|Achieved Occupancy|Theoretical Occupancy|Registers Per Thread|Block Limit Registers|Memory Throughput|DRAM Throughput|Compute \(SM\) Throughput|Issue Slots Busy|Issued Ipc|Stall|Warp Cycles Per Issued|Eligible Warps|No Eligible|L1/TEX Hit|L2 Hit|Mem Busy" "$DIR/ncu.txt" | head -120
echo "== nsys (one pass) $(date -u +%FT%TZ)"
timeout 300 $NSYS profile -o "$DIR/moe_pass" --force-overwrite true --stats=false $PY $B --layer 5 --once >/dev/null 2>&1 \
  && $NSYS stats --report cuda_gpu_kern_sum --format csv "$DIR/moe_pass.nsys-rep" 2>/dev/null | head -25 | tee "$DIR/nsys.txt"
echo "PROFILE DONE -> $DIR (judge: see docs/moe_prefill_persistent.md 'Go / no-go')"
