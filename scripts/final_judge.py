#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Judge table for scripts/final_gpu.sh: final_judge.py RUN_DIR -> prints and writes RUN_DIR/judge.md.

Reads the per-arm artefacts final_gpu.sh leaves in RUN_DIR (arm F = 1M, arm V = 512K + SLICE_VERIFY):
  meta.txt, F-kv.txt, F-precapture.txt, F-replay.json, F-dec1.json, F-dec2.json, F-accept.json, F-lc.json,
  F-mixed.jsonl, F-kl.txt, F-selfcons.txt, F-smoke.txt, V-verify.txt (+ V-* of the same names when V ran the set).
Every number is quoted with its unit; a missing artefact prints "n/a" (the arm or step failed: see run.log)."""

from __future__ import annotations

import json
import os
import re
import sys

D = sys.argv[1]


def read(name: str) -> str | None:
    p = os.path.join(D, name)
    return open(p, errors="replace").read() if os.path.isfile(p) else None


def load(name: str):
    t = read(name)
    if t is None:
        return None
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def fmt(v, nd=0, unit=""):
    if v is None:
        return "n/a"
    return f"{v:,.{nd}f}{unit}" if isinstance(v, (int, float)) else str(v)


rows: list[tuple[str, str, str]] = []          # (section, metric, value)


def add(section, metric, value):
    rows.append((section, metric, value))


meta = read("meta.txt") or ""
for arm in ("F", "V"):
    label = {"F": "F (1M)", "V": "V (512K, SLICE_VERIFY)"}[arm]
    kv = read(f"{arm}-kv.txt")
    if kv is None and arm == "V" and read("V-verify.txt") is None:
        continue
    m = re.search(r"([0-9,]+) tokens", kv or "")
    add(label, "KV pool", f"{m.group(1)} tokens" if m else "n/a")
    pc = read(f"{arm}-precapture.txt") or ""
    g = re.findall(r"reserve growth seen around the captures \+(\d+) MiB", pc)
    if g:
        add(label, "precapture reserve growth (max over ranks)", f"+{max(int(x) for x in g)} MiB of 160")
    rb = load(f"{arm}-replay.json")
    if rb:
        for r in rb.get("solo", []):
            add(label, f"solo prefill {r['prompt_tokens'] // 1024}K", fmt(r.get("prefill_tok_s"), 0, " tok/s"))
        for r in rb.get("hol", []):
            add(label, f"HOL {r['prompt_tokens'] // 1024}K prefill / decoder during",
                f"{fmt(r.get('prefill_tok_s'), 0)} tok/s / {fmt(r.get('decoder_tok_s_during_prefill'), 1)} tok/s "
                f"(before {fmt(r.get('decoder_tok_s_before'), 1)})")
        if rb.get("decode"):
            add(label, "decode (replay_bench)", f"{rb['decode'].get('e2e_tok_s')} tok/s e2e, "
                f"{rb['decode'].get('decode_tok_s')} steady")
    for name, title in (("dec1", "DSpark B=1"), ("dec2", "DSpark B=2 (aggregate)")):
        r = load(f"{arm}-{name}.json")
        if r:
            for wl, v in r.items():
                if isinstance(v, dict) and "tok_s" in v:
                    al = v["tokens"] / max(v.get("steps") or 1, 1)
                    add(label, f"{title} {wl}", f"{v['tok_s']:.1f} tok/s (AL {al:.2f}, per-draft {v['accept'] * 100:.1f}%)")
    acc = load(f"{arm}-accept.json")
    if isinstance(acc, dict):
        for wl, v in acc.items():
            if isinstance(v, dict) and "tok_s" in v:
                pos = " ".join(f"{x:.2f}" for x in (v.get("pos") or {}).values())
                add(label, f"DSpark acceptance {wl}", f"{v['tok_s']:.1f} tok/s, AL {v.get('AL', 0):.2f}, per-draft "
                    f"{v.get('per_draft', 0) * 100:.1f}%" + (f", per-position {pos}" if pos else ""))
    lc = load(f"{arm}-lc.json")
    if isinstance(lc, dict):
        for n, v in sorted(lc.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
            if isinstance(v, dict):
                pt, tt = v.get("prompt_tokens"), v.get("ttft_s")
                pf = f", prefill {pt / tt:,.0f} tok/s" if pt and tt else ""
                add(label, f"long-context {int(n) // 1024}K ({fmt(pt)} tok)" if str(n).isdigit() else f"lc {n}",
                    f"TTFT {fmt(tt, 1, ' s')}{pf}, decode {fmt(v.get('decode_tok_s'), 2, ' tok/s')}")
    mx = read(f"{arm}-mixed.jsonl")
    if mx:
        for line in mx.splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            add(label, f"mixed {r.get('input_tokens', 0) // 1024}K arrival",
                f"prefill {fmt(r.get('incoming_prefill_tps'), 0)} tok/s, resident decoder "
                f"{fmt(r.get('resident_tps_during_prefill'), 1)} tok/s (alone {fmt(r.get('baseline_resident_tps'), 1)}), "
                f"longest stall {fmt(r.get('longest_resident_stall_s'), 2, ' s')}")
    kl = read(f"{arm}-kl.txt") or ""
    for line in kl.splitlines():
        m = re.match(r"\s*(\S+)\s+KL ([0-9.]+)\s+top-1\s+([0-9.]+)%.*\((\d+) positions\)", line)
        if m:
            add(label, f"oracle KL {m.group(1)}", f"{m.group(2)} (top-1 {m.group(3)}%, {m.group(4)} pos)")
    sc = read(f"{arm}-selfcons.txt") or ""
    m = re.search(r"SELF-CONSISTENCY (PASS|FAIL): worst mean ([0-9.]+).*worst max ([0-9.]+)", sc)
    if m:
        add(label, "self-consistency", f"{m.group(1)} (worst mean {m.group(2)}, worst max {m.group(3)})")
    sm = read(f"{arm}-smoke.txt") or ""
    m = re.search(r"tool_calls=(.*?) finish=(\S+)", sm)
    if m:
        ok = m.group(1).strip() not in ("null", "[]", "") and m.group(2) == "tool_calls"
        add(label, "tool-call smoke", f"{'OK' if ok else 'FAIL'} (finish {m.group(2)})")
    v = read(f"{arm}-verify.txt")
    if v:
        add(label, "slice verify", v.strip().splitlines()[0])

out = ["# DS4.1 on 8x V100 (PP2 x TP4) -- final run", "", "```", meta.strip(), "```", "",
       "| arm | metric | value |", "|---|---|---|"]
out += [f"| {a} | {m} | {v} |" for a, m, v in rows]
text = "\n".join(out) + "\n"
open(os.path.join(D, "judge.md"), "w").write(text)
print(text)
