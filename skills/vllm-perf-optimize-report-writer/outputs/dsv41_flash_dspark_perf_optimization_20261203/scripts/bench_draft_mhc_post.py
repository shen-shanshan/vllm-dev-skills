"""Draft tail post-mix on MI355X: `mhc_post_torch` vs `MHCPostOp` at DSpark draft row counts.

Graph replay of 20 distinct inputs (each call one CUDA graph node set), us per call, median of 5 rounds
alternating A/B; also the max abs / ulp difference of `MHCPostOp` against `mhc_post_torch`.
"""
import statistics as st

import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch
from vllm.model_executor.layers.mhc import MHCPostOp

H, HC, N = 5120, 4, 20


def inputs(t, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(t, H, device="cuda", generator=g).bfloat16()
    res = torch.randn(t, HC, H, device="cuda", generator=g).bfloat16()
    post = torch.rand(t, HC, 1, device="cuda", generator=g) * 2
    comb = torch.softmax(torch.randn(t, HC, HC, device="cuda", generator=g), -1)
    return x, res, post, comb


def graph_us(fn, sets):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for a in sets:
            fn(*a)
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=s):
        for a in sets:
            fn(*a)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (20 * len(sets))


def main():
    with set_current_vllm_config(VllmConfig()):
        op = MHCPostOp()
    print("MHCPostOp dispatch:", op._forward_method.__name__)
    print("rows | mhc_post_torch us | MHCPostOp us | speedup | max |diff| | elems differing")
    for t in (5, 40, 80, 160, 320, 640):
        sets = [inputs(t, i) for i in range(N)]
        a, b = [], []
        for r in range(5):
            order = [(a, mhc_post_torch), (b, op)] if r % 2 == 0 else [(b, op), (a, mhc_post_torch)]
            for acc, fn in order:
                acc.append(graph_us(fn, sets))
        ref, new = mhc_post_torch(*sets[0]), op(*sets[0])
        d = (ref.float() - new.float()).abs()
        print(f"{t} | {st.median(a):.2f} | {st.median(b):.2f} | {st.median(a)/st.median(b):.2f}x | "
              f"{d.max().item():.3g} | {int((d > 0).sum())}/{d.numel()}")


if __name__ == "__main__":
    main()
