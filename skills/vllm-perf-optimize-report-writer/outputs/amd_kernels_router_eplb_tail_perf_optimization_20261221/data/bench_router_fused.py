#!/usr/bin/env python3
"""Graph-replay EPLB overhead of the fused amd_kernels router: router_topk(..., eplb=...) minus the logical-id router,
40 layers per graph, us per layer, for the top-6 (E384) and top-3 (E128) packages. No vLLM import.
Run with the amd-kernels checkout under test first on PYTHONPATH (source its env.sh).
usage: bench_router_fused.py [--tokens 132,198,1024] [--record 1]"""
import argparse, os, statistics
import torch
from amd_kernels.moe import prepare_router_topk


def tables(E, R, dev):
    g = torch.Generator().manual_seed(0)
    P = E + R
    p2l = torch.cat([torch.arange(E), torch.randperm(E, generator=g)[:R]])[torch.randperm(P, generator=g)]
    l2p = torch.full((E, R + 1), -1, dtype=torch.long); cnt = torch.zeros(E, dtype=torch.long)
    for i, l in enumerate(p2l.tolist()): l2p[l, cnt[l]] = i; cnt[l] += 1
    return l2p.to(dev), cnt.to(dev), P


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tokens", default="132,198,1024")
    ap.add_argument("--record", type=int, default=1); ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--iters", type=int, default=200); ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    import amd_kernels; print("amd_kernels from", os.path.dirname(amd_kernels.__file__))
    dev, H = "cuda", 5120
    for E, K in ((384, 6), (128, 3)):
        l2p, cnt, P = tables(E, 8, dev)
        load = torch.zeros(a.layers, P, dtype=torch.int32, device=dev)
        rec = torch.tensor(bool(a.record), device=dev); unp = torch.tensor(0, dtype=torch.int32, device=dev)
        routers = [prepare_router_topk(torch.randn(E, H, device=dev).bfloat16() * 0.02,
                                       torch.randn(E, device=dev) * 0.1, K) for _ in range(a.layers)]
        print(f"E={E} top-{K} record={a.record}, {a.layers} layers, us per layer (graph replay, median of {a.reps})")
        for T in map(int, a.tokens.split(",")):
            unp.fill_(T)
            xs = [torch.randn(T, H, device=dev).bfloat16() for _ in range(a.layers)]
            tw = [torch.empty(T, K, dtype=torch.float32, device=dev) for _ in range(a.layers)]
            ti = [torch.empty(T, K, dtype=torch.int32, device=dev) for _ in range(a.layers)]

            def step(i, eplb):
                kw = {} if eplb is None else {"eplb": (l2p, cnt, load[i], rec, unp)}
                routers[i](xs[i], 1.5, topk_weights=tw[i], topk_ids=ti[i], **kw)

            def timed(eplb):
                for _ in range(3):
                    for i in range(a.layers): step(i, eplb)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    for i in range(a.layers): step(i, eplb)
                res = []
                for _ in range(a.reps):
                    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    gr.replay(); torch.cuda.synchronize(); st.record()
                    for _ in range(a.iters): gr.replay()
                    en.record(); torch.cuda.synchronize()
                    res.append(st.elapsed_time(en) * 1e3 / a.iters / a.layers)
                return statistics.median(res)

            # interleave to cancel clock drift
            r0, f0, r1, f1 = timed(None), timed(1), timed(None), timed(1)
            base, fused = (r0 + r1) / 2, (f0 + f1) / 2
            print(f"  T={T:5d} router {base:6.2f} | fused {fused:6.2f} | eplb +{fused - base:5.2f}")


if __name__ == "__main__":
    main()
