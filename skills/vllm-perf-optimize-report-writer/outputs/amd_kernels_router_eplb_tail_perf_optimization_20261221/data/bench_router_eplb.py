#!/usr/bin/env python3
"""Graph-replay cost of EPLB placement next to the real amd_kernels router (DeepSeek-V4.1-Flash target: 384 experts,
top-6, shuffled gate), 40 layers per graph, us per layer:
  router         logical ids, no EPLB
  +old place     router, then the MegaMoE placement kernel of main c53584c521 (bench_place._place_old)
  +new place     router, then vllm's vectorized _eplb_place_experts_kernel (PR 1)
  fused          router_topk(..., eplb=...) mapping and counting in its top-k kernel (PR 2)
Run with the amd-kernels checkout under test first on PYTHONPATH.
usage: bench_router_eplb.py [--tokens 132,198,1024] [--record 1]"""
import argparse, os, statistics, sys
import torch, triton
sys.path.insert(0, os.path.dirname(__file__))
from bench_place import _place_old  # noqa: E402
from vllm.models.deepseek_v4.amd.mega_moe import _eplb_place_experts_kernel  # noqa: E402
from amd_kernels.moe import prepare_router_topk  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tokens", default="132,198,1024")
    ap.add_argument("--record", type=int, default=1); ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--iters", type=int, default=200); a = ap.parse_args()
    import amd_kernels; print("amd_kernels from", os.path.dirname(amd_kernels.__file__))
    dev = "cuda"; E, K, R, EP, H = 384, 6, 8, 8, 5120; P = E + R; per_rank = P // EP
    g = torch.Generator().manual_seed(0)
    p2l = torch.cat([torch.arange(E), torch.randperm(E, generator=g)[:R]])[torch.randperm(P, generator=g)]
    l2p = torch.full((E, R + 1), -1, dtype=torch.long); cnt = torch.zeros(E, dtype=torch.long)
    for i, l in enumerate(p2l.tolist()): l2p[l, cnt[l]] = i; cnt[l] += 1
    l2p, cnt = l2p.to(dev), cnt.to(dev)
    load = torch.zeros(a.layers, P, dtype=torch.int32, device=dev)
    rec = torch.tensor(bool(a.record), device=dev); unp = torch.tensor(0, dtype=torch.int32, device=dev)
    routers = [prepare_router_topk(torch.randn(E, H, device=dev).bfloat16() * 0.02, torch.randn(E, device=dev) * 0.1, K)
               for _ in range(a.layers)]
    print(f"record={a.record}, {a.layers} layers, us per layer (graph replay, median of 5)")
    for T in map(int, a.tokens.split(",")):
        unp.fill_(T)
        xs = [torch.randn(T, H, device=dev).bfloat16() for _ in range(a.layers)]
        tw = [torch.empty(T, K, dtype=torch.float32, device=dev) for _ in range(a.layers)]
        ti = [torch.empty(T, K, dtype=torch.int32, device=dev) for _ in range(a.layers)]
        oid = [torch.empty(T, K, dtype=torch.int32, device=dev) for _ in range(a.layers)]
        ow = [torch.empty(T, K, dtype=torch.float32, device=dev) for _ in range(a.layers)]

        def router(i, eplb=None):
            kw = {} if eplb is None else {"eplb": eplb}
            routers[i](xs[i], 1.5, topk_weights=tw[i], topk_ids=ti[i], **kw)

        def place(i, kern, extra):
            kern[(triton.cdiv(T, 64),)](ti[i], tw[i], oid[i], ow[i], T, l2p, cnt, E, l2p.stride(0), load[i], P, rec, unp,
                                        per_rank, TOPK=K, ROUTED_PER_RANK=per_rank, FUSE_SHARED=0, BLOCK_M=64, **extra)

        variants = {
            "router": lambda i: router(i),
            "+old place": lambda i: (router(i), place(i, _place_old, {})),
            "+new place": lambda i: (router(i), place(i, _eplb_place_experts_kernel, {"TOPK_P2": 8})),
            "fused": lambda i: router(i, (l2p, cnt, load[i], rec, unp)),
        }

        def timed(step):
            for _ in range(3):
                for i in range(a.layers): step(i)
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for i in range(a.layers): step(i)
            res = []
            for _ in range(5):
                st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                gr.replay(); torch.cuda.synchronize(); st.record()
                for _ in range(a.iters): gr.replay()
                en.record(); torch.cuda.synchronize(); res.append(st.elapsed_time(en) * 1e3 / a.iters / a.layers)
            return statistics.median(res)

        t = {k: timed(v) for k, v in variants.items()}
        # the fused ids equal the new placement's
        variants["+new place"](0); torch.cuda.synchronize(); want = oid[0].clone()
        variants["fused"](0); torch.cuda.synchronize(); assert torch.equal(ti[0], want), "fused ids differ"
        base = t["router"]
        print(f"  T={T:5d} router {base:6.2f} | " + " | ".join(f"{k} +{v - base:5.2f}" for k, v in t.items() if k != "router"))


if __name__ == "__main__":
    main()
