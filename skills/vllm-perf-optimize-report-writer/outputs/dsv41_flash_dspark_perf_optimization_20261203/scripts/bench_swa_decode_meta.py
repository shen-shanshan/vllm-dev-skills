"""ROCm DSv4.1 SWA decode metadata of one KV cache group: vLLM's 8-launch build (is_valid, lens fill, window
kernel, ragged count, cumsum, compaction, 2 graph-buffer copies) vs swa_decode_meta.launch at several TILE_ROWS.
Each variant is checked bit for bit against the 8-launch build first. Graph replay of 20 calls on distinct
batches, us per call, median of 5 rounds.
usage (from the vLLM checkout): python bench_swa_decode_meta.py"""
import importlib.util, statistics as st, sys

import torch

sys.path.insert(0, "tests/kernels/models/amd")
import test_dsv41_gfx942_decode_meta as T  # noqa: E402

from vllm.models.deepseek_v41.amd.ops import swa_decode_meta as M  # noqa: E402
from vllm.v1.attention.backends.mla.compressor_utils import get_dspark_swa_index_width  # noqa: E402


def case(g, n_reqs, q_len, block_size=128):
    lens = [int(torch.randint(2000, 9000, (1,), generator=g)) for _ in range(n_reqs)]
    n = n_reqs * q_len
    max_blocks = (max(lens) + block_size - 1) // block_size + 1
    bt = torch.randint(1, 200000, (max(T.MAX_SEQS, n_reqs), max_blocks), generator=g, dtype=torch.int32)
    sm = torch.randint(0, 1 << 30, (n,), generator=g, dtype=torch.int64)
    sm[torch.rand(n, generator=g) < 0.05] = -1
    return dict(n=n, block_size=block_size, slot_mapping=sm.cuda(),
                query_start_loc=(torch.arange(n_reqs + 1, dtype=torch.int32) * q_len).cuda(),
                seq_lens=torch.tensor(lens, dtype=torch.int32).cuda(),
                token_to_req=(torch.arange(n, dtype=torch.int32) // q_len).cuda(),
                block_table=bt.cuda(), replay_start=torch.zeros(max(T.MAX_SEQS, n_reqs) + 1, dtype=torch.int32).cuda())


def fused(c, b):
    M.launch(c["slot_mapping"], b["is_valid"][: c["n"]], b["indices"], b["lens"], b["ragged"], b["indptr"], b["counts"],
             c["query_start_loc"], c["seq_lens"], c["token_to_req"], c["block_table"], c["replay_start"], c["n"],
             T.WINDOW, c["block_size"], noncausal=b["noncausal"])


def outputs(c, b):
    n = c["n"]
    nnz = int(b["indptr"][n])
    return [b["is_valid"][:n].clone(), b["indices"][:n].clone(), b["lens"].clone(), b["indptr"][: n + 1].clone(),
            b["ragged"][:nnz].clone()]


def graph_us(fn, cases, bufs):
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for c, b in zip(cases, bufs):
            fn(c, b)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        for c, b in zip(cases, bufs):
            fn(c, b)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000 / (10 * len(cases))


def main():
    g = torch.Generator().manual_seed(7)
    tiles = [(2, 2, 8)]
    print("mode rows | 8-launch us | " + " | ".join("swa_decode_meta us" for t in tiles))
    for noncausal in (False, True):
        width = get_dspark_swa_index_width(T.WINDOW, 5) if noncausal else T.WINDOW
        q_len = 5 if noncausal else 6
        for n_reqs in (1, 2, 6, 22, 33, 64, 128):
            cases = [case(g, n_reqs, q_len) for _ in range(20)]
            bufs = [T._swa_buffers(width, noncausal) for _ in cases]
            for b in bufs:
                b["counts"] = torch.empty(T.MAX_TOKENS, dtype=torch.int32, device="cuda")
            want = []
            for c, b in zip(cases, bufs):
                T._swa_old_ops(c, b)
                want.append(outputs(c, b))
            res = [st.median(graph_us(T._swa_old_ops, cases, bufs) for _ in range(5))]
            for t in tiles:
                M.TILE_ROWS, M.NUM_WARPS, M.ONE_PROGRAM_ROWS = t
                for c, b, w in zip(cases, bufs, want):
                    for key in ("indices", "lens", "ragged", "indptr"):
                        b[key].fill_(-7)
                    fused(c, b)
                    got = outputs(c, b)
                    assert all(torch.equal(x, y) for x, y in zip(w, got)), (noncausal, n_reqs, t)
                res.append(st.median(graph_us(fused, cases, bufs) for _ in range(5)))
            print(f"{'noncausal' if noncausal else 'causal'} {cases[0]['n']} | " + " | ".join(f"{x:.1f}" for x in res))


main()
