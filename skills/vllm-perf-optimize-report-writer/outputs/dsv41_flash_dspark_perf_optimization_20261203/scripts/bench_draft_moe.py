"""DSpark draft MoE layer (128 experts, top 3, H 5120, I 2304) on 8 GPUs: amd-kernels fused EP vs AITER MegaMoEV2.

torchrun --nproc-per-node 8 bench_draft_moe.py [--impl fused|megamoe] [--tokens 5,40,...] [--routes uniform,zipf,hot]

MegaMoEV2 is built as vLLM's DeepseekV4AiterMegaMoEExperts builds it for the draft layers: capacity
next_power_of_2(max_num_batched_tokens) = 32768 plus the fixed-slot 128 runtime when its plan uses fixed slots;
the smallest capacity >= the call's rows serves. Both get the same bf16 rows, routes and (AITER-shuffled) weights.
Graph replay of --ninputs distinct calls, us per call = max over ranks, rounds A B B A over the routes.
"""
import argparse, json, os, statistics as st

import torch
import torch.distributed as dist

EPR, TOPK, H, I = 16, 3, 5120, 2304


def make_raw(rank, dev):
    g = torch.Generator(device=dev).manual_seed(9000 + rank)
    rnd = lambda lo, hi, shape: torch.randint(lo, hi, shape, dtype=torch.uint8, device=dev, generator=g)
    return (rnd(0, 256, (EPR, 2 * I, H // 2)), rnd(120, 125, (EPR, 2 * I, H // 32)), rnd(0, 256, (EPR, H, I // 2)),
            rnd(120, 125, (EPR, H, I // 32)))


def make_inputs(n_tokens, route, rank, world, dev, n, seed):
    experts = EPR * world
    xs, ws, ids = [], [], []
    for i in range(n):
        g = torch.Generator(device=dev).manual_seed(seed + 1000 * rank + i)
        x = torch.randn(n_tokens, H, dtype=torch.bfloat16, device=dev, generator=g)
        s = torch.randn(n_tokens, experts, dtype=torch.float32, device=dev, generator=g)
        if route == "zipf":
            perm = torch.randperm(experts, device=dev, generator=torch.Generator(device=dev).manual_seed(4242))
            logp = torch.empty(experts, device=dev)
            logp[perm] = -1.2 * torch.log(torch.arange(1, experts + 1, device=dev).float())
            u = torch.rand(n_tokens, experts, device=dev, generator=g).clamp_(1e-9, 1 - 1e-9)
            s = logp - torch.log(-torch.log(u))
        elif route == "hot":
            s[:, EPR:] -= 1e4
        v, idx = torch.topk(s, TOPK, dim=-1)
        xs.append(x)
        ws.append(torch.softmax(v, -1).contiguous())
        ids.append(idx.to(torch.int32).contiguous())
    return xs, ws, ids


def timed(graphs, reps, dev, world):
    torch.cuda.synchronize(); dist.barrier()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        for g in graphs:
            g.replay()
    b.record(); torch.cuda.synchronize()
    us = torch.tensor(a.elapsed_time(b) * 1000.0 / (reps * len(graphs)), dtype=torch.float64, device=dev)
    allr = [torch.zeros_like(us) for _ in range(world)]
    dist.all_gather(allr, us)
    return max(x.item() for x in allr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", default="fused", choices=["fused", "megamoe"])
    p.add_argument("--tokens", default="5,40,80,160,320,640,1024")
    p.add_argument("--routes", default="uniform,zipf,hot")
    p.add_argument("--ninputs", type=int, default=40)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--out", default="")
    args = p.parse_args()
    rank, world, local = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("gloo")
    from amd_kernels.moe.fused_ep_mxfp4_h5120_i2304_e16_top3_ranks8 import ExpertParallel, ExpertWeights

    w = ExpertWeights.from_row_major(*make_raw(rank, dev))
    if args.impl == "fused":
        ep = ExpertParallel(rank, world, dist.group.WORLD, dev)
        ep.warm_up(w)
        run = lambda x, tw, ids: ep(x, None, w, tw, ids)
    else:
        os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "8G")
        import mori
        torch._C._distributed_c10d._register_process_group("mori", dist.group.WORLD)
        mori.shmem.shmem_torch_process_group_init("mori")
        from aiter.ops.flydsl.kernels.mega_moe import MegaMoEV2
        from aiter.ops.flydsl.kernels.mega_moe.mega_moe_config import FIXED_SLOT_MAX_MTPR, build_mega_moe_bundle_plan

        fixed = 1 << (FIXED_SLOT_MAX_MTPR.bit_length() - 1)
        caps = [32768]
        if build_mega_moe_bundle_plan(fixed, experts_per_rank=EPR, model_dim=H, inter_dim=I,
                                      world_size=world).fixed_slot_dispatch:
            caps.insert(0, fixed)
        rts = [(c, MegaMoEV2(rank=rank, world_size=world, model_dim=H, inter_dim=I, experts=EPR * world, topk=TOPK,
                             quant="a8w4", w1=w.w13, w1_scale=w.w13_scale, w2=w.w2, w2_scale=w.w2_scale,
                             max_tok_per_rank=c, swiglu_limit=10.0)) for c in caps]
        if rank == 0:
            print("megamoe capacities", caps, flush=True)

        def run(x, tw, ids):
            rt = next(r for c, r in rts if x.shape[0] <= c)
            return rt.forward(x, tw, ids)
    res = []
    for t in map(int, args.tokens.split(",")):
        graphs = {}
        for route in args.routes.split(","):
            xs, ws, ids = make_inputs(t, route, rank, world, dev, args.ninputs, 5000)
            torch.cuda.synchronize(); dist.barrier()
            run(xs[0], ws[0], ids[0]); run(xs[0], ws[0], ids[0])
            torch.cuda.synchronize(); dist.barrier()
            gs = []
            for i in range(args.ninputs):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=torch.cuda.Stream()):
                    run(xs[i], ws[i], ids[i])
                gs.append(g)
            torch.cuda.synchronize(); dist.barrier()
            for g in gs[:5]:
                g.replay()
            graphs[route] = (gs, xs, ws, ids)
        routes = args.routes.split(",")
        samples = {r: [] for r in routes}
        for r in routes + routes[::-1]:
            samples[r].append(timed(graphs[r][0], args.reps, dev, world))
        for r in routes:
            rec = {"impl": args.impl, "tokens": t, "route": r, "us": st.median(samples[r]), "samples": samples[r]}
            res.append(rec)
            if rank == 0:
                print(json.dumps(rec), flush=True)
        del graphs
        torch.cuda.synchronize(); dist.barrier()
    if rank == 0 and args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    torch.cuda.synchronize(); dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
