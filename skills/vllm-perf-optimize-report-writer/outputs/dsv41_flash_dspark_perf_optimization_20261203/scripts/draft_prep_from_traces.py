"""Per decode step, from a vLLM torch-profiler trace directory: the wall time and kernel count of the eager target
prepare (step start up to the first target graph kernel) and of the eager draft prepare (first
`_prepare_dflash_inputs` launch up to the first draft graph kernel), and the wall time of the draft graph (up to
the next eager launch). Mean over decode steps per rank, then the median over ranks.
usage: draft_prep_from_traces.py <trace_dir>"""
import collections, glob, gzip, json, statistics as st, sys


def rank_steps(path):
    ev = json.load(gzip.open(path))["traceEvents"]
    ks = sorted([e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"],
                key=lambda e: e["ts"])
    rt = {e["args"].get("correlation"): e["name"] for e in ev if e.get("cat") == "cuda_runtime" and "args" in e}
    ctx = sorted((e["ts"], e["name"]) for e in ev if e.get("cat") == "gpu_user_annotation"
                 and e["name"].startswith("execute_context"))
    marks = [i for i, k in enumerate(ks) if k["name"].startswith("_expand_idx_mapping_kernel")]
    out = []
    for a, b in zip(marks, marks[1:]):
        lab = [n for t, n in ctx if t <= ks[a]["ts"] + 50]
        if not lab or not lab[-1].startswith("execute_context_0(0)"):
            continue
        seq = ks[a:b]
        t0 = next((i for i, k in enumerate(seq)
                   if rt.get(k.get("args", {}).get("correlation")) == "hipGraphLaunch"), None)
        p0 = next((i for i, k in enumerate(seq) if k["name"].startswith("_prepare_dflash_inputs")), None)
        if p0 is None:
            continue
        g0 = next((i for i in range(p0, len(seq))
                   if rt.get(seq[i].get("args", {}).get("correlation")) == "hipGraphLaunch"), None)
        if g0 is None:
            continue
        g1 = next((i for i in range(g0, len(seq))
                   if rt.get(seq[i].get("args", {}).get("correlation")) != "hipGraphLaunch"), len(seq))
        end = seq[g1]["ts"] if g1 < len(seq) else ks[b]["ts"]
        # the draft graph's context KV part: its kernels before the first mHC kernel
        m0 = next((i for i in range(g0, g1) if "mhc" in seq[i]["name"]), g0)
        prep_names = collections.Counter(k["name"][:60] for k in seq[p0:g0])
        out.append(dict(pre_us=seq[t0]["ts"] - seq[0]["ts"], pre_n=t0,
                        prep_us=seq[g0]["ts"] - seq[p0]["ts"], prep_n=g0 - p0, graph_us=end - seq[g0]["ts"],
                        ctxkv_us=sum(k["dur"] for k in seq[g0:m0]), ctxkv_n=m0 - g0,
                        names=prep_names))
    return out


per = {"pre_us": [], "pre_n": [], "prep_us": [], "prep_n": [], "graph_us": [], "ctxkv_us": [], "ctxkv_n": []}
names = collections.Counter()
for p in sorted(glob.glob(f"{sys.argv[1]}/*.pt.trace.json.gz")):
    steps = rank_steps(p)
    if not steps:
        continue
    for k in per:
        per[k].append(st.mean(s[k] for s in steps))
    for s in steps:
        names.update(s["names"])
    print(f"{p.split('/')[-1][:12]} steps {len(steps)} target pre {per['pre_us'][-1]:.1f} us "
          f"({per['pre_n'][-1]:.1f} kernels) draft prep {per['prep_us'][-1]:.1f} us ({per['prep_n'][-1]:.1f} "
          f"kernels) draft graph {per['graph_us'][-1]:.1f} us")
print("median over ranks: " + ", ".join(f"{k} {st.median(v):.1f}" for k, v in per.items()))
total = sum(1 for _ in names)
for n, c in names.most_common(15):
    print(f"  {c / max(1, len(per['prep_n'])):8.1f}  {n}")
