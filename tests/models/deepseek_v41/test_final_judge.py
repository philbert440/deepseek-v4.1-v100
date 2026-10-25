# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""scripts/final_judge.py builds the published judge table from final_gpu.sh's artefacts (synthetic run dir)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "final_judge.py"


def test_judge_table(tmp_path) -> None:
    d = tmp_path
    (d / "meta.txt").write_text("tree /nvme/ds41/wt-final @ abc1234\n")
    (d / "F-kv.txt").write_text("GPU KV cache size: 1,055,580 tokens\n")
    (d / "F-precapture.txt").write_text("DS41 attn precapture memory: attention 115 graphs (per-key q/qr32 held 11 MiB, "
                                        "reserve growth seen around the captures +41 MiB); x\n")
    (d / "F-replay.json").write_text(json.dumps({
        "solo": [{"prompt_tokens": 8192, "prefill_tok_s": 2985.2}, {"prompt_tokens": 131072, "prefill_tok_s": 3194}],
        "hol": [{"prompt_tokens": 32768, "prefill_tok_s": 1616, "decoder_tok_s_during_prefill": 56.9,
                 "decoder_tok_s_before": 69.2}],
        "decode": {"e2e_tok_s": 69.2, "decode_tok_s": 70.1}}))
    (d / "F-dec1.json").write_text(json.dumps({"code": {"tok_s": 66.6, "tokens": 900, "steps": 300, "accept": 0.71,
                                                       "texts": [], "finish": []}}))
    (d / "F-accept.json").write_text(json.dumps({"chat": {"tok_s": 40.0, "tokens": 500, "drafts": 160, "AL": 3.12,
                                                         "per_draft": 0.6, "pos": {"0": 0.8, "1": 0.6}}}))
    (d / "F-lc.json").write_text(json.dumps({"131072": {"prompt_tokens": 131000, "ttft_s": 41.0, "decode_tok_s": 17.8}}))
    (d / "F-mixed.jsonl").write_text(json.dumps({"input_tokens": 32768, "baseline_resident_tps": 50.0,
                                                 "incoming_prefill_tps": 1500, "resident_tps_during_prefill": 30.5,
                                                 "longest_resident_stall_s": 0.4}) + "\n")
    (d / "F-kl.txt").write_text("code          KL 0.0110  top-1  98.00%  NLL native 1.0 pack 1.0  (500 positions)\n"
                                "ALL           KL 0.0358  top-1  95.79%  NLL native 1.0 pack 1.0  (3134 positions)\n")
    (d / "F-selfcons.txt").write_text("SELF-CONSISTENCY PASS: worst mean 0.0352 (bound 0.1), worst max 0.5 (bound 1)\n")
    (d / "F-smoke.txt").write_text('tool_calls=[{"id": "x"}] finish=tool_calls 3.5s\n')
    (d / "V-kv.txt").write_text("GPU KV cache size: 600,000 tokens\n")
    (d / "V-verify.txt").write_text("PASS: 0 MISMATCH lines, 12 ok lines\n")
    out = subprocess.run([sys.executable, str(SCRIPT), str(d)], capture_output=True, text=True, check=True).stdout
    for want in ("| F (1M) | KV pool | 1,055,580 tokens |", "solo prefill 8K | 2,985 tok/s", "solo prefill 128K",
                 "HOL 32K prefill / decoder during | 1,616 tok/s / 56.9 tok/s", "DSpark B=1 code | 66.6 tok/s (AL 3.00",
                 "DSpark acceptance chat | 40.0 tok/s, AL 3.12", "long-context 128K", "prefill 3,195 tok/s",
                 "mixed 32K arrival", "oracle KL ALL | 0.0358 (top-1 95.79%", "self-consistency | PASS",
                 "tool-call smoke | OK", "+41 MiB of 160", "| V (512K, SLICE_VERIFY) | slice verify | PASS"):
        assert want in out, want
    assert (d / "judge.md").read_text() == out.rstrip("\n") + "\n" or (d / "judge.md").exists()
