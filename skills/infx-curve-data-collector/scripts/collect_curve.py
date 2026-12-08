#!/usr/bin/env python3
"""Collect AgentX result JSONs into a curve CSV (Line ID, Line Name, Y, X).

Y = Total Tokens per $1 TCO (tok/$) and X = P90 Interactivity (tok/s/user),
computed the same way as the InferenceX dashboard (SemiAnalysisAI/InferenceX-app):

  Y = tput_per_gpu * 3600 / cost_per_chip_hour
      tput_per_gpu = request_metrics.throughput.per_gpu.total_tput_tps
  X = 1 / P90(full-response ITL in seconds)
      request_metrics.latency.full_response_itl.p90, falling back to itl.p90
      only when no full_response_itl field is present. The raw intvty.p90 is
      not used: older harness versions emit P90(1/ITL), which inverts the order.

Only reads JSON files; never executes anything from the result directories.
"""

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import sys

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# $/chip/hr from InferenceX-app packages/constants/src/gpu-keys.ts (d6e16b4ac3,
# 2026-12-02). "owning" = costh with the dashboard's default "internal" TCO basis
# (packages/app/src/lib/catalog/constants.ts overrides tpuv7 / trn3), which is
# the dashboard's default "Owning at Large Hyperscaler Volume" axis; "rental" =
# costr, "Rent - 3 Year Commit".
COST_PER_CHIP_HOUR = {
    "vr200": {"owning": 3.61, "rental": 8.5},
    "h100": {"owning": 1.17, "rental": 2.0},
    "a100": {"owning": 0.78, "rental": None},
    "h200": {"owning": 1.22, "rental": 2.9},
    "b200": {"owning": 1.73, "rental": 3.7},
    "b300": {"owning": 2.26, "rental": 4.25},
    "gb200": {"owning": 1.86, "rental": 4.0},
    "gb300": {"owning": 2.31, "rental": 5.0},
    "mi300x": {"owning": 0.95, "rental": 1.3},
    "mi325x": {"owning": 1.1, "rental": 1.6},
    "mi355x": {"owning": 1.5, "rental": 2.9},
    "rtx6000pro": {"owning": 0.68, "rental": 0.52},
    "jalapeno": {"owning": 1.27, "rental": 1.27},
    "tpuv7": {"owning": 1.03, "rental": 2.0},
    "trn3": {"owning": 0.83, "rental": 1.05},
}

MAX_JSON_BYTES = 64 << 20
FULL_DURATION_S = 3500


def hw_base(hw):
    # Same normalization as getGpuSpecs(): cut at the first '-' or '_'.
    return re.split(r"[-_]", hw.strip().lower(), maxsplit=1)[0]


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def positive(v):
    return isinstance(v, (int, float)) and math.isfinite(v) and v > 0


def iter_json_files(paths):
    for p in paths:
        p = os.path.expanduser(p)
        if os.path.isfile(p):
            yield p
        elif os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                # Raw aiperf exports are never the aggregated result.
                dirs[:] = sorted(d for d in dirs if d != "aiperf_artifacts")
                for f in sorted(files):
                    if f.endswith(".json"):
                        yield os.path.join(root, f)
        else:
            sys.exit(f"error: path not found: {p}")


def load_result(path):
    if os.path.getsize(path) > MAX_JSON_BYTES:
        return None
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if get(d, "request_metrics", "throughput", "per_gpu", "total_tput_tps") is None:
        return None
    return d


def p90_itl(d):
    lat = get(d, "request_metrics", "latency") or {}
    full = lat.get("full_response_itl")
    if isinstance(full, dict) and any(isinstance(v, (int, float)) for v in full.values()):
        return full.get("p90"), "full_response_itl"
    return get(lat, "itl", "p90"), "itl"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="AgentX result JSON files or directories (searched recursively)")
    ap.add_argument("--line-id", required=True)
    ap.add_argument("--line-name", required=True)
    ap.add_argument("--hw", default=None, help="hardware key, e.g. mi355x; defaults to the JSON 'hw' field")
    ap.add_argument("--tier", choices=["owning", "rental"], default="owning",
                    help="TCO tier (default: owning, the dashboard default)")
    ap.add_argument("--cost-per-gpu-hour", type=float, default=None,
                    help="override $/chip/hr instead of the built-in table")
    ap.add_argument("--out", default=None, help="CSV path (default: <skill>/outputs/<line-id>_<line-name>_<ts>.csv)")
    ap.add_argument("--append", action="store_true", help="append rows to an existing --out CSV")
    args = ap.parse_args()

    rows, skipped, seen = [], [], set()
    for path in iter_json_files(args.paths):
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        d = load_result(path)
        if d is None:
            continue

        hw = args.hw or d.get("hw") or ""
        if args.cost_per_gpu_hour is not None:
            cost = args.cost_per_gpu_hour
        else:
            if not hw:
                sys.exit(f"error: {path} has no 'hw' field; pass --hw (e.g. --hw mi355x)")
            entry = COST_PER_CHIP_HOUR.get(hw_base(hw))
            cost = entry and entry[args.tier]
            if not cost:
                sys.exit(f"error: no {args.tier} cost for hw '{hw}'; pass --cost-per-gpu-hour")

        tput = get(d, "request_metrics", "throughput", "per_gpu", "total_tput_tps")
        itl, itl_field = p90_itl(d)
        if not positive(tput) or not positive(itl):
            skipped.append((path, f"tput_per_gpu={tput}, p90 {itl_field}={itl}"))
            continue

        rows.append({
            "conc": d.get("conc"),
            "num_gpus": d.get("num_gpus"),
            "hw": hw,
            "cost": cost,
            "tput": tput,
            "itl_field": itl_field,
            "x": 1.0 / itl,
            "y": tput * 3600.0 / cost,
            "ok": d.get("num_requests_successful"),
            "err": get(d, "request_accounting", "records_error_dropped"),
            "dur": get(d, "request_metrics", "throughput", "duration_seconds"),
            "path": path,
        })

    if not rows:
        sys.exit("error: no AgentX result JSON (with request_metrics.throughput.per_gpu.total_tput_tps) found")
    rows.sort(key=lambda r: (r["conc"] if isinstance(r["conc"], (int, float)) else math.inf, -r["x"]))

    out = args.out
    if out is None:
        slug = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{args.line_id}_{args.line_name}").strip("-")
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = os.path.join(SKILL_DIR, "outputs", f"{slug}_{ts}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    append = args.append and os.path.exists(out)
    with open(out, "a" if append else "w", newline="") as f:
        w = csv.writer(f)
        if not append:
            w.writerow(["Line ID", "Line Name", "Y", "X"])
        for r in rows:
            w.writerow([args.line_id, args.line_name, f"{r['y']:.3f}", f"{r['x']:.3f}"])

    print(f"| conc | GPUs | hw | $/chip/hr ({args.tier}) | tput/GPU (tok/s) | Y tok/$ | X P90 intvty | ITL field | ok | err | duration (s) | file |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        dur = f"{r['dur']:.0f}" if isinstance(r["dur"], (int, float)) else "?"
        print(f"| {r['conc']} | {r['num_gpus']} | {r['hw']} | {r['cost']} | {r['tput']:.1f} | {r['y'] / 1e6:.2f}M "
              f"| {r['x']:.2f} | {r['itl_field']} | {r['ok']} | {r['err']} | {dur} | {r['path']} |")

    concs = [r["conc"] for r in rows]
    for c in sorted({c for c in concs if concs.count(c) > 1}, key=str):
        print(f"WARNING: {concs.count(c)} results for conc={c}; keep only the intended run(s) for this line")
    for r in rows:
        if isinstance(r["dur"], (int, float)) and r["dur"] < FULL_DURATION_S:
            print(f"WARNING: conc={r['conc']} ran {r['dur']:.0f} s (< {FULL_DURATION_S} s, not a full 3600 s run): {r['path']}")
    for path, why in skipped:
        print(f"SKIPPED (unavailable metric, {why}): {path}")
    print(f"\nWrote {len(rows)} row(s) to {out}" + (" (appended)" if append else ""))


if __name__ == "__main__":
    main()
