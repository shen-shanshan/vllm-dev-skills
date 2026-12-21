"""Running example of the article: vLLM's "default" vs "lpt_2d" placement on 8 experts, 4 GPUs x 3 slots.

    python3 running_example.py <dir holding vllm/distributed/eplb/policy/*.py of main 979bef9d71>

Copy the four policy files (abstract, default, lpt_2d, __init__ without the vllm.config import) into <dir>/policy/.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
from policy.abstract import EplbStats, PhasedEplbStats  # noqa: E402
from policy.default import DefaultEplbPolicy  # noqa: E402
from policy.lpt_2d import Lpt2dEplbPolicy  # noqa: E402

D = np.array([40, 30, 10, 8, 4, 4, 2, 2], float)
P = np.array([2, 4, 6, 8, 10, 30, 20, 20], float)
G, S = 4, 12


def show(name, row):
    nrep = np.bincount(row, minlength=8)
    for V, k in ((D, "decode"), (P, "prefill")):
        per = (V[row] / nrep[row]).reshape(G, -1).sum(1)
        print(name, k, per.round(1), "max/mean=%.2f" % (per.max() / per.mean()))
    print(name, row.reshape(G, -1).tolist())


tot = torch.tensor(np.array([D + P]))
show("default", DefaultEplbPolicy().rebalance_experts(EplbStats(tot, S, 1, 1, G)).numpy()[0])
show("lpt_2d", Lpt2dEplbPolicy().rebalance_experts(
    PhasedEplbStats(tot, S, 1, 1, G, torch.tensor(np.array([P])))).numpy()[0])
