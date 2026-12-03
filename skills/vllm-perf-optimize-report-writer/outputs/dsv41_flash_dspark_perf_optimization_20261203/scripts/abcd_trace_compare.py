#!/usr/bin/env python3
"""Decode-step cost of the DSpark draft (split into the A/B/C/D areas) and of the whole step, from DEP8 vLLM torch
traces (all 8 ranks, one profiler window per directory), with the accounting of
profile_traces/dsv41_flash/gpu-vllm-dep8c512/scripts/dep8_trace.py: steps start at the eager
`_expand_idx_mapping_kernel`, decode-only steps (no rank has a prefill), graph kernels aligned by index across ranks
with the min over ranks (skew-free), eager kernels the median over ranks of the per-rank sum.

Buckets (same rules on every arm):
  pre[eager] / target[graph] / post[eager]: target step outside the draft (pre includes the target's metadata build)
  draft_prep[eager]: from the first `_prepare_dflash_inputs` to the first draft graph kernel (B: draft metadata)
  draft graph, split into
    ctx_kv (C): draft graph kernels before the first mHC kernel (main_proj, context KV projection and insert)
    moe (A): draft router + routed-expert dispatch + experts + combine (MegaMoE, whose prepare also routes, + EP
      all-to-all; or the router kernels + the fused EP kernel)
    meta (B): SWA decode metadata kernels inside the draft graph
    tail (D): after the last draft layer's routed + shared add, up to the draft lm_head GEMM
    other: the rest of the draft layers, the head and the Markov sampling
  draft[eager]: eager kernels after the draft graph

usage: abcd_trace_compare.py <out_json> <arm>=<trace_dir>[,<trace_dir>...] ...
Prints raw means, a per-arm linear fit of each bucket on the max-rank decode requests per step (graphs are padded to
the largest rank) and a fit with one slope shared by all arms (one intercept per arm), both evaluated at --at
(default 33.2, the w600 reference trace's mean)."""
import argparse, collections, glob, gzip, json, re, statistics as st
import numpy as np

MOE = ("moe_fused_ep8", "megamoe_", "ep_combine", "ep_dispatch", "flydsl_dispatch", "mori", "router_", "_remap_kernel")
META = ("_decode_swa_meta", "_decode_swa_ragged", "_compute_swa", "_count_valid", "_compact_dense",
        "_token_request_mapping", "_compute_token_to_req", "_tile_sched", "_ring_slot", "_gather_lookback")
ORDER = ["pre[eager]", "target[graph]", "post[eager]", "draft_prep[eager]", "draft.ctx_kv", "draft.moe",
         "draft.meta", "draft.tail", "draft.other", "draft[eager]"]


def load(p):
    ev = json.load(gzip.open(p))["traceEvents"]
    ks = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"],
                key=lambda e: e["ts"])
    ua = sorted([e for e in ev if e.get("cat") == "user_annotation" and e["name"].startswith("execute_context")],
                key=lambda e: e["ts"])
    rt = {e["args"].get("correlation"): e["name"] for e in ev if e.get("cat") == "cuda_runtime" and "args" in e}
    for k in ks:
        k["_g"] = rt.get(k.get("args", {}).get("correlation")) == "hipGraphLaunch"
    marks = [i for i, k in enumerate(ks) if k["name"].startswith("_expand_idx_mapping_kernel")]
    uts = [a["ts"] for a in ua]
    steps = []
    for a, b in zip(marks, marks[1:]):
        j = int(np.searchsorted(uts, ks[a]["ts"])) - 1
        m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)", ua[j]["name"] if j >= 0 else "")
        lab = tuple(int(x) for x in m.groups()) if m else (-1, -1, -1, -1)
        steps.append((ks[a]["ts"], ks[b]["ts"], ks[a:b], lab))
    return steps


def buckets(kk):
    """Bucket of each kernel of one step."""
    out, ph = [], "pre"
    for k in kk:
        n = k["name"]
        if n.startswith("_prepare_dflash_inputs"):
            ph = "draft_prep"
        elif ph == "draft_prep" and k["_g"]:
            ph = "draft"
        elif ph == "draft" and not k["_g"]:
            ph = "draft_eager"
        elif ph == "pre" and k["_g"]:
            ph = "target"
        elif ph == "target" and not k["_g"] and not n.startswith("__amd_rocclr"):
            ph = "post"
        out.append(ph)
    # split the draft graph
    idx = [i for i, p in enumerate(out) if p == "draft"]
    if idx:
        names = [kk[i]["name"] for i in idx]
        first_mhc = next((j for j, n in enumerate(names) if n.startswith("mhc") or "mhc" in n[:40]), len(names))
        adds = [j for j, n in enumerate(names) if "CUDAFunctor_add<c10::BFloat16>" in n]
        heads = [j for j, n in enumerate(names) if n.startswith("Cijk_Alik")]
        t0, t1 = (adds[-1] + 1, heads[-1]) if adds and heads and heads[-1] > adds[-1] else (None, None)
        for j, i in enumerate(idx):
            n = names[j]
            if n.startswith(META):
                b = "draft.meta"
            elif j < first_mhc:
                b = "draft.ctx_kv"
            elif n.startswith(MOE):
                b = "draft.moe"
            elif t0 is not None and t0 <= j < t1:
                b = "draft.tail"
            else:
                b = "draft.other"
            out[i] = b
    return [{"pre": "pre[eager]", "target": "target[graph]", "post": "post[eager]",
             "draft_prep": "draft_prep[eager]", "draft_eager": "draft[eager]"}.get(b, b) for b in out]


def busy(kk):
    tot, cs, ce = 0, None, None
    for a, b in sorted((k["ts"], k["ts"] + k["dur"]) for k in kk):
        if ce is None or a > ce:
            if ce is not None:
                tot += ce - cs
            cs, ce = a, b
        else:
            ce = max(ce, b)
    return tot + (ce - cs if ce is not None else 0)


def window(d):
    R = [load(p) for p in sorted(glob.glob(d + "/dp*_*.pt.trace.json.gz"))]
    assert len(R) == 8, f"{d}: {len(R)} ranks"
    ns = min(len(r) for r in R)
    rows, kern, nmis = [], collections.defaultdict(float), 0
    for i in range(1, ns - 1):
        labs = [r[i][3] for r in R]
        if any(l[0] != 0 for l in labs):
            continue
        lists = [r[i][2] for r in R]
        bl = [buckets(l) for l in lists]
        g = [[(k, b) for k, b in zip(l, bb) if k["_g"]] for l, bb in zip(lists, bl)]
        if len({len(x) for x in g}) != 1 or any([b for _, b in x] != [b for _, b in g[0]] for x in g):
            nmis += 1
            continue
        c = collections.defaultdict(float)
        for j in range(len(g[0])):
            m = min(x[j][0]["dur"] for x in g)
            c[g[0][j][1]] += m
            kern[(g[0][j][1], g[0][j][0]["name"][:100])] += m
        per = collections.defaultdict(list)
        for l, bb in zip(lists, bl):
            s = collections.defaultdict(float)
            for k, b in zip(l, bb):
                if not k["_g"]:
                    s[b] += k["dur"]
            for b in set(bb):
                per[b].append(s.get(b, 0.0))
        for b, vs in per.items():
            if b.endswith("[eager]"):
                c[b] += float(np.median(vs + [0.0] * (8 - len(vs))))
        reqs = [l[2] for l in labs]
        rows.append(dict(max_reqs=max(reqs), mean_reqs=float(np.mean(reqs)), period=st.mean(r[i][1] - r[i][0] for r in R),
                         busy0=busy(lists[0]), b={b: c.get(b, 0.0) for b in ORDER}))
    return rows, kern, nmis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--at", type=float, default=33.2)
    a = ap.parse_args()
    res = {}
    for spec in a.arms:
        arm, dirs = spec.split("=", 1)
        rows, kern, nmis = [], collections.defaultdict(float), 0
        for d in dirs.split(","):
            r, k, m = window(d)
            rows += r
            nmis += m
            for kk, v in k.items():
                kern[kk] += v
        n = len(rows)
        x = np.array([r["max_reqs"] for r in rows], float)
        series = {b: np.array([r["b"][b] for r in rows]) for b in ORDER}
        series["dspark"] = sum(series[b] for b in ORDER if b.startswith("draft"))
        series["work"] = sum(series[b] for b in ORDER)
        series["period"] = np.array([r["period"] for r in rows])
        series["busy0"] = np.array([r["busy0"] for r in rows])
        out = {"n": n, "mismatch": nmis, "max_reqs_mean": float(x.mean()),
               "mean_reqs_mean": float(np.mean([r["mean_reqs"] for r in rows])), "mean": {}, "fit": {},
               "top": {f"{b} | {nm}": v / n for (b, nm), v in sorted(kern.items(), key=lambda t: -t[1])[:60]}}
        for b, y in series.items():
            out["mean"][b] = float(y.mean())
            if len(set(x)) > 1:
                k, c0 = np.polyfit(x, y, 1)
                out["fit"][b] = dict(at=float(c0 + k * a.at), slope=float(k))
        out["_x"], out["_y"] = x.tolist(), {b: y.tolist() for b, y in series.items()}
        res[arm] = out
        print(f"== {arm}: {n} decode steps (mismatch {nmis}), max-rank reqs mean {x.mean():.1f} "
              f"[{x.min():.0f}-{x.max():.0f}], per-rank mean {out['mean_reqs_mean']:.1f}")
    keys = ORDER + ["dspark", "work", "busy0", "period"]
    for kind in ("mean", "fit"):
        print(f"\n{kind} (us/step{'' if kind == 'mean' else f' at max-rank reqs {a.at}'}):")
        print(f"  {'bucket':20s}" + "".join(f"{arm:>11s}" for arm in res))
        for b in keys:
            vals = [res[arm][kind].get(b) for arm in res]
            vals = [v if kind == "mean" or v is None else v["at"] for v in vals]
            print(f"  {b:20s}" + "".join(f"{v:11.1f}" if v is not None else f"{'-':>11s}" for v in vals))
    # common slope over the arms, one intercept per arm (ANCOVA): arms compared at the same batch
    arms = list(res)
    print(f"\nshared-slope fit (us/step at max-rank reqs {a.at}; slope us per request):")
    print(f"  {'bucket':20s}" + "".join(f"{arm:>11s}" for arm in arms) + f"{'slope':>9s}")
    for b in keys:
        X, Y = [], []
        for i, arm in enumerate(arms):
            for xv, yv in zip(res[arm]["_x"], res[arm]["_y"][b]):
                X.append([xv] + [1.0 if j == i else 0.0 for j in range(len(arms))])
                Y.append(yv)
        coef = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
        for i, arm in enumerate(arms):
            res[arm].setdefault("ancova", {})[b] = dict(at=float(coef[1 + i] + coef[0] * a.at), slope=float(coef[0]))
        print(f"  {b:20s}" + "".join(f"{res[arm]['ancova'][b]['at']:11.1f}" for arm in arms) + f"{coef[0]:9.1f}")
    for arm in arms:
        res[arm].pop("_y")
    json.dump(res, open(a.out, "w"), indent=1)


main()
