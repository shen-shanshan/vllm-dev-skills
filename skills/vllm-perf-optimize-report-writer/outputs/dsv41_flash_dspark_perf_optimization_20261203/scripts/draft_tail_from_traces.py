"""Per decode step, the DSpark draft's tail kernels (after the last draft layer's routed + shared add, before the
draft lm_head GEMM) from a vLLM torch-profiler trace directory: us per step (mean over decode steps, median over
ranks) and the kernels it is made of.
usage: draft_tail_from_traces.py <trace_dir>"""
import collections, glob, gzip, json, statistics as st, sys


def tail_of(seq):
    """seq: draft-phase kernel (name, dur) of one step -> the tail kernels."""
    adds = [i for i, (n, _) in enumerate(seq) if "CUDAFunctor_add<c10::BFloat16>" in n]
    heads = [i for i, (n, _) in enumerate(seq) if n.startswith("Cijk_Alik")]
    if not adds or not heads or heads[-1] < adds[-1]:
        return None
    return seq[adds[-1] + 1: heads[-1]]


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
        t0 = ks[a]["ts"]
        lab = [n for t, n in ctx if t <= t0 + 50]
        if not lab or not lab[-1].startswith("execute_context_0(0)"):
            continue
        ph, draft = "pre", []
        for k in ks[a:b]:
            r = rt.get(k.get("args", {}).get("correlation"), "?")
            if k["name"].startswith("_prepare_dflash_inputs"):
                ph = "draft_prep"
            elif ph == "draft_prep" and r == "hipGraphLaunch":
                ph = "draft"
            elif ph == "draft" and r != "hipGraphLaunch":
                break
            if ph == "draft":
                draft.append((k["name"], k["dur"]))
        t = tail_of(draft)
        if t is not None:
            out.append(t)
    return out


def main():
    per_rank, kernels = [], collections.defaultdict(list)
    for p in sorted(glob.glob(f"{sys.argv[1]}/*.pt.trace.json.gz")):
        steps = rank_steps(p)
        if not steps:
            continue
        per_rank.append(st.mean(sum(d for _, d in s) for s in steps))
        for s in steps:
            for n, d in s:
                kernels[n[:90]].append(d)
        print(f"{p.split('/')[-1][:12]} steps {len(steps)} tail {per_rank[-1]:.1f} us/step, {len(steps[0])} kernels")
    print(f"median over ranks: {st.median(per_rank):.1f} us/step")
    n = sum(1 for _ in per_rank)
    for name, ds in sorted(kernels.items(), key=lambda x: -sum(x[1])):
        print(f"  {sum(ds) / len(ds):6.1f} us x {len(ds) / max(1, len(per_rank)):.0f}  {name}")


main()
