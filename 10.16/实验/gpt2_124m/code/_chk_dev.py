# -*- coding: utf-8 -*-
"""关键区分：行之间的差异是"方向不同"还是"幅度不同"。

对每层输出 x (B,T,r,d)：
  dev_i = x_i − mean_j x_j
  看 dev_i 之间的余弦：≈1 说明 4 行差异只是"同一个方向的缩放"（秩仍是1）
"""
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                     # noqa: E402
from train_gpt2 import Shards, T                  # noqa: E402

ck = torch.load("/root/exp/ckpt/r4_full.pt", map_location="cpu", weights_only=False)
r = ck["r"]
m = build(r=r).to("cuda").eval()
m.load_state_dict(ck["model"])

sh = Shards(["/root/data/fineweb10B/fineweb_val_000000.bin"])
x, _ = sh.batch([(0, 7), (0, 1007)])
x = x.to("cuda")

caps = []
hs = [b.register_forward_hook(lambda mo, i, o: caps.append(o.detach())) for b in m.blocks]
with torch.no_grad():
    inp = m.wte(x) + m.wpe(torch.arange(T, device="cuda"))[None]
    inp4 = inp[:, :, None, :] + m.row_emb[None, None]
    m.forward_state(x)
for h in hs:
    h.remove()


def stats(z, tag):
    """z: (B,T,r,d)"""
    B, T_, r_, d = z.shape
    zz = z.float().reshape(-1, r_, d)
    zz = zz[::max(1, zz.shape[0] // 256)]
    dev = zz - zz.mean(dim=1, keepdim=True)              # (N, r, d)
    dn = F.normalize(dev, dim=2)
    C = dn @ dn.transpose(1, 2)                          # 偏差之间的余弦
    iu = torch.triu_indices(r_, r_, 1)
    cos = float(C[:, iu[0], iu[1]].mean())
    # 偏差的"幅度谱"：每个样本内 4 个偏差范数的比值
    nrm = dev.norm(dim=2)                                # (N, r)
    ratio = float((nrm.max(dim=1).values / nrm.min(dim=1).values.clamp_min(1e-8)).mean())
    # 偏差矩阵的有效秩
    ranks = []
    for M in dev.cpu():
        sv = torch.linalg.svdvals(M)
        ranks.append(float(sv.sum() ** 2 / (sv ** 2).sum()))
    print(f"  {tag:>7}  偏差间余弦 {cos:+.4f}   幅度比(max/min) {ratio:6.2f}   "
          f"偏差有效秩 {sum(ranks)/len(ranks):.3f}")


print("  （偏差间余弦 ≈ +1 → 4 行只是同一个方向的不同缩放，秩必然≈1）")
stats(inp4, "输入")
for i, c in enumerate(caps):
    stats(c, f"block{i}")
