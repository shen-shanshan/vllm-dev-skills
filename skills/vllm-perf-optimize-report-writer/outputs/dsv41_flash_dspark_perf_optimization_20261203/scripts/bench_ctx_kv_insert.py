"""DSpark context KV insert of the 3 draft layers on MI355X: the fused Q+KV op on a zeroed dummy query (bf16 [T, 64,
512] and its fp8 output, as main's ROCm _insert_context_kv builds them) vs fused_deepseek_v4_kv_rope_insert. Per-tensor
fp8 SWA cache [blocks, 128, 512] as DEP8 serving uses (--kv-cache-dtype fp8_e4m3). Graph replay of 10 calls, us per
step (3 layers), median of 5 rounds; also checks that the two write the same cache bytes.
usage (from the vLLM checkout): python bench_ctx_kv_insert.py"""
import statistics as st

import torch

import vllm._C  # noqa: F401
import vllm._C_stable_libtorch  # noqa: F401

HEADS, D, BS, LAYERS = 64, 512, 128, 3


def make(t, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    blocks = 4096
    caches = [torch.zeros(blocks, BS, D, dtype=torch.float8_e4m3fn, device="cuda") for _ in range(LAYERS)]
    kv = [torch.randn(t, D, device="cuda", generator=g).bfloat16() for _ in range(LAYERS)]
    pos = torch.arange(t, device="cuda") + 9000
    slots = torch.randperm(blocks * BS, device="cuda", generator=g)[:t]
    angles = torch.randn(9000 + t + 1, 32, device="cuda", generator=g)
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1)
    return caches, kv, pos, slots, cos_sin


scale = torch.tensor([1.0], device="cuda")


def old(caches, kv, pos, slots, cos_sin):
    for c, k in zip(caches, kv):
        q = torch.zeros(k.shape[0], HEADS, D, dtype=k.dtype, device=k.device)
        q8 = torch.zeros_like(q, dtype=torch.float8_e4m3fn)
        torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert(
            q, k, q8, c, slots, pos, cos_sin, scale, scale, 1e-6, BS)


def new(caches, kv, pos, slots, cos_sin):
    for c, k in zip(caches, kv):
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(k, c, slots, pos, cos_sin, BS, scale, False)


def graph_us(fn, args):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn(*args)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for _ in range(10):
            fn(*args)
    g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / 200


print("context rows | old us/step | new us/step | caches equal")
for t in (32, 130, 200, 640, 2048):
    a = make(t, 1)
    b = make(t, 1)
    old(*a)
    new(*b)
    same = all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(a[0], b[0]))
    o = st.median(graph_us(old, a) for _ in range(5))
    n = st.median(graph_us(new, b) for _ in range(5))
    print(f"{t} | {o:.1f} | {n:.1f} | {same}")
