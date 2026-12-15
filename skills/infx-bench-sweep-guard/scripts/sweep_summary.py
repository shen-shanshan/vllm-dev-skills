#!/usr/bin/env python3
"""Summarize a sweep_guard.py results directory into a Markdown comparison table.

Reads plan.json, status.tsv and <group>/try<n>/metrics.json under results_dir;
the last clean try of each group is used, and deltas are against the plan's
"baseline" group (or --baseline). Groups that never ran cleanly are listed with
their reasons.

  sweep_summary.py <results_dir> [--baseline A] [--lang en|zh] [--out summary.md]
"""
import argparse
import json
import os

COLS = {
    "en": ["Group", "Throughput (tok/s/GPU)", "Output (tok/s/GPU)", "p90 interactivity",
           "p50 interactivity", "TTFT mean / p95 (s)", "TPOT mean (ms)", "Errors / OK", "Try"],
    "zh": ["组", "tok/s/GPU", "output tok/s/GPU", "p90 交互", "p50 交互",
           "TTFT 平均 / p95 (s)", "TPOT 平均 (ms)", "错误 / 成功", "第几次"],
}


def delta(v, b):
    if b in (None, 0) or v is None:
        return ""
    d = 100.0 * (v - b) / b
    return f" ({'+' if d >= 0 else '−'}{abs(d):.1f}%)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir")
    ap.add_argument("--baseline")
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--out")
    a = ap.parse_args()
    rd = a.results_dir
    plan = json.load(open(os.path.join(rd, "plan.json")))
    base = a.baseline or plan.get("baseline") or plan["groups"][0]["name"]
    rows = [line.rstrip("\n").split("\t") for line in open(os.path.join(rd, "status.tsv"))][1:]

    ok, failed = {}, {}
    for r in rows:
        group, tri, outcome, reason = r[1], r[2], r[3], r[4]
        if outcome == "ok":
            p = os.path.join(rd, group, f"try{tri}", "metrics.json")
            if os.path.exists(p):
                ok[group] = (tri, json.load(open(p)))
        else:
            failed.setdefault(group, []).append(f"try{tri} {outcome}: {reason}")

    b = ok.get(base, (None, {}))[1]
    lines = ["| " + " | ".join(COLS[a.lang]) + " |", "|" + "---|" * len(COLS[a.lang])]
    for g in plan["groups"]:
        name = g["name"]
        label = f"{name}: {g['label']}" if g.get("label") else name
        if name not in ok:
            continue
        tri, m = ok[name]
        same = name == base
        lines.append("| " + " | ".join([
            label + (" (baseline)" if same and a.lang == "en" else "（基线）" if same else ""),
            f"{m['tput_per_gpu_tok_s']:,}" + ("" if same else delta(m["tput_per_gpu_tok_s"], b.get("tput_per_gpu_tok_s"))),
            f"{m['output_tput_per_gpu_tok_s']}",
            f"{m['intvty_p90']}" + ("" if same else delta(m["intvty_p90"], b.get("intvty_p90"))),
            f"{m['intvty_p50']}",
            f"{m['ttft_mean_s']} / {m['ttft_p95_s']}",
            f"{m['tpot_mean_ms']}",
            f"{m['errors']} / {m['requests_ok']:,}",
            f"try{tri}",
        ]) + " |")

    missing = [g["name"] for g in plan["groups"] if g["name"] not in ok]
    if missing:
        lines.append("")
        lines.append("Not reported (no clean run):" if a.lang == "en" else "未计入（没有干净的结果）：")
        for name in missing:
            why = "; ".join(failed.get(name, ["not run"]))
            lines.append(f"- {name}: {why}")
    if base not in ok:
        lines.append("")
        lines.append(f"Baseline {base} has no clean run; no deltas." if a.lang == "en"
                     else f"基线 {base} 没有干净的结果，不计算变化百分比。")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
