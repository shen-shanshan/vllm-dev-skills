import torch
from amd_kernels.moe.router_sqrtsoftplus_top6_h5120_e384 import router_topk
E, H, m = 384, 5120, 132
x = torch.randn(m, H, device="cuda").bfloat16(); w = (torch.randn(E, H, device="cuda") * 0.02).bfloat16()
b = torch.randn(E, device="cuda") * 0.1
mapping = torch.zeros(E, 2, dtype=torch.int64, device="cuda"); rc = torch.ones(E, dtype=torch.int64, device="cuda")
load = torch.zeros(E, dtype=torch.int32, device="cuda"); rec = torch.tensor(True, device="cuda")
router_topk(x, w, b, eplb=(mapping, rc, load, rec, None)); torch.cuda.synchronize()
