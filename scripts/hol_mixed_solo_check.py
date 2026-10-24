#!/usr/bin/env python3
"""Which side of replay_gate's mixed_8k "main" divergence is exact? (hol-phase3b: S vs O diverged at token 3.)

mixed_8k main = the doc_8k_mixed prompt prefilled while a short request decodes. Its numerics depend on step
composition: on the normal path (arm O) its 1016-token chunks share steps with the decoder's verify rows (mixed
steps, fixed-M GEMM bucketing: not bit-exact vs a lone prefill, replay_gate "NOISE"); with the decode lane / slicing
(arm S) the staged chunks run alone. Sending the SAME prompt SOLO (no decoder, every chunk a lone 1016-token step:
the staged chunk size is max_num_scheduled_tokens = 1016 too) gives the lone-prefill reference:
  solo == S (and != O)  -> the sliced path is exact; O's mixed steps are the deviation (pre-existing since Phase 0 B)
  solo == O             -> the sliced path changed the numerics (a slicing bug)
  neither               -> report both diffs
Usage: hol_mixed_solo_check.py --url U --gate-o O-gate.json --gate-s S-gate.json [--runs 2] [--out solo.json]
"""
import argparse
import json
import os
import sys
import uuid

sys.path.insert(0, "/rivet-shared/ds41-v100/scripts")
from replay_gate import Rec, build_prompts, diff, fmt, sha, wait_idle  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8041")
    ap.add_argument("--gate-o", required=True)
    ap.add_argument("--gate-s", required=True)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--out")
    a = ap.parse_args()
    ref = {k: json.load(open(p))["cases"]["mixed_8k"]["requests"]["main"] for k, p in (("O", a.gate_o), ("S", a.gate_s))}
    P = build_prompts(a.url)
    ids = P["doc_8k_mixed"]
    for k, r in ref.items():
        if r["prompt_sha"] != sha(ids):
            print(f"prompt mismatch vs {k}: {r['prompt_sha']} != {sha(ids)}")
            return 2
    solos = []
    for i in range(a.runs):
        wait_idle(a.url)
        solos.append(Rec(a.url, a.max_tokens, uuid.uuid4().hex).gen(ids))      # fresh salt: cold, alone
    print(f"solo runs agree with each other: {fmt(diff(solos[0], solos[-1], 0.25))}")
    verdict = {}
    for k, r in ref.items():
        m = diff(solos[0], r, 0.25)
        verdict[k] = m["identical"] and m["lp_max"] == 0.0
        print(f"solo vs {k}: {fmt(m)}; first-token lp solo {solos[0]['token_logprobs'][0]:.4f} {k} "
              f"{r['token_logprobs'][0]:.4f}")
    if verdict["S"] and not verdict["O"]:
        print("VERDICT: sliced (S) == lone-prefill solo: the sliced path is exact; O's mixed steps deviate")
    elif verdict["O"] and not verdict["S"]:
        print("VERDICT: O == solo, S differs: the SLICED path changed the numerics")
    else:
        print(f"VERDICT: S exact={verdict['S']} O exact={verdict['O']} (see diffs)")
    if a.out:
        json.dump({"solo": solos, "verdict": verdict}, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
