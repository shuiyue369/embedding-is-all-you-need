# -*- coding: utf-8 -*-
"""对比：同一模型，用 LayerNorm（减均值）vs RMSNorm（不减均值）时，行分化差多少。

动机：MiniMind 用 RMSNorm，秩能到 2.17；我们的 GPT-2 用 LayerNorm，旧版只有 1.01。
假设：LayerNorm 减掉每行在 d 维的均值，会削掉一部分行差异。
"""
import sys

import torch
import torch.nn as nn

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build          # noqa: E402


class RMSLike(nn.Module):
    """与 nn.LayerNorm 同参数形态（weight/bias/eps），但只做 RMS 归一化（不减均值）。"""

    def __init__(self, ln):
        super().__init__()
        self.weight = ln.weight
        self.bias = ln.bias
        self.eps = ln.eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def effrank(z):
    z = z.float().reshape(-1, z.shape[2], z.shape[3])
    z = z[:: max(1, z.shape[0] // 256)].cpu()
    rk = []
    for M in z:
        sv = torch.linalg.svdvals(M)
        rk.append(float(sv.sum() ** 2 / (sv ** 2).sum()))
    return sum(rk) / len(rk)


def dev_ratio(z):
    z = z.float()
    d = z - z.mean(dim=2, keepdim=True)
    return float(d.norm(dim=(2, 3)).mean() / z.norm(dim=(2, 3)).mean())


def run(tag, gamma):
    torch.manual_seed(1337)
    m = build(r=4, row_gamma=gamma).to("cuda").eval()
    idx = torch.randint(0, 50257, (2, 256), device="cuda")

    for mode in ("LayerNorm", "RMSNorm"):
        if mode == "RMSNorm":
            for mod in m.modules():
                for name, child in list(mod.named_children()):
                    if isinstance(child, nn.LayerNorm):
                        setattr(mod, name, RMSLike(child))
        caps = []
        hs = [b.register_forward_hook(lambda mo, i, o: caps.append(o.detach())) for b in m.blocks]
        with torch.no_grad():
            s = m.forward_state(idx)
        for h in hs:
            h.remove()
        ranks = [effrank(c) for c in caps]
        ratios = [dev_ratio(c) for c in caps]
        print(f"  {tag} γ={gamma}  {mode:9s}  输入 {effrank(s[:0] if False else caps[0]):.3f}... ", end="")
        print("逐层秩: " + " ".join(f"{x:.2f}" for x in ranks[:6]) + " ...")
        print(f"   {'':>22s} 逐层偏差占比: " + " ".join(f"{x*100:.1f}%" for x in ratios[:6]) + " ...")
        print(f"   {'':>22s} 末层（ln_f 后）秩 {effrank(s):.3f}")


run("", 0.0)
print()
run("", 0.3)
