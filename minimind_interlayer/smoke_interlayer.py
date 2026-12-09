# -*- coding: utf-8 -*-
"""冒烟：MiniMind r=4 + 层间注意力（多维方式，块压缩），看 4GB 卡放不放得下"""
import os
import sys
import time

import torch
import torch.nn as nn

MM = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\minimind"
sys.path.insert(0, os.path.join(MM, "code"))
from smallmodel import SmallLM          # noqa: E402

CKPT = os.path.join(MM, "ckpt", "r4_aligned.pt")


class InterLayerAttn(nn.Module):
    """层间注意力（多维）：查询行 i 看历史块的行 j，r² 张图；块压缩每 G 层一个摘要。"""

    def __init__(self, d, r, n_heads=8, hd=64, G=2):
        super().__init__()
        self.r, self.hd, self.G = r, hd, G
        self.nh = n_heads
        self.wq = nn.Linear(d, n_heads * hd, bias=False)
        self.wk = nn.Linear(d, n_heads * hd, bias=False)
        self.wv = nn.Linear(d, n_heads * hd, bias=False)
        self.wo = nn.Linear(n_heads * hd, d, bias=False)
        nn.init.zeros_(self.wo.weight)
        self.alpha = nn.Parameter(torch.tensor(0.01))   # 极小初始，逐步开放

    def forward(self, xcur, hist):
        """xcur:(B,T,r,d)  hist:list[(B,T,r,d)]（已归一化）"""
        B, T, r, d = xcur.shape
        H, hd = self.nh, self.hd
        n = len(hist)
        if n == 0:
            return 0.0
        h = torch.stack(hist, 0)                     # (n,B,T,r,d)
        q = self.wq(xcur).view(B, T, r, H, hd)       # (B,T,r,H,hd)
        k = self.wk(h).view(n, B, T, r, H, hd)
        v = self.wv(h).view(n, B, T, r, H, hd)
        # r² 张图：q 行 i vs 历史行 j，在历史块轴 n 上做 softmax
        outs = []
        for i in range(r):
            acc = 0.0
            for j in range(r):
                si = torch.einsum("bthd,nbshd->bthn", q[:, :, i], k[:, :, j]) / (hd ** 0.5)
                ai = si.softmax(-1)                                   # (B,T,H,n)
                acc = acc + torch.einsum("bthn,nbshd->bthd", ai, v[:, :, j])
            outs.append(acc / r)
        out = torch.stack(outs, 2).reshape(B, T, r, H * hd)           # (B,T,r,d)
        return self.alpha * self.wo(out)


class SmallLMInter(nn.Module):
    def __init__(self, base, G=2):
        super().__init__()
        self.base = base
        self.G, self.r = G, base.r
        self.mix = InterLayerAttn(base.d, base.r, G=G)

    def forward(self, ids):
        x = self.base.tok(ids)[:, :, None, :] + self.base.row_emb[None, None]
        hist, group = [], 0
        for bi, b in enumerate(self.base.blocks):
            if bi > 0:
                x = x + self.mix(b.n1(x), hist)
            x = b(x)
            if (bi + 1) % self.G == 0:
                hist.append(b.n1(x))               # 块摘要：块末归一化状态
        s = self.base.nf(x)
        lg = torch.einsum("blrd,vd->blrv", s, self.base.tok.weight)
        base_lg = lg.mean(2)
        diff = lg[:, :, 1:, :] - lg[:, :, :-1, :]
        return base_lg + torch.einsum("blrv,r->blv", diff, self.base.gate)


def load_base(ckpt=CKPT):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model"]
    d = sd["tok.weight"].shape[1]
    V = sd["tok.weight"].shape[0]
    r = sd["row_emb"].shape[0]
    nb = len([k for k in sd if k.startswith("blocks.") and k.endswith(".Wq.weight")])
    m = SmallLM(vocab=V, d=d, r=r, n_blocks=nb)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    return m, dict(V=V, d=d, r=r, n_blocks=nb, missing=len(missing), unexpected=len(unexpected))


if __name__ == "__main__":
    dev = "cuda"
    base, info = load_base()
    print(f"  检查点: {info}")
    m = SmallLMInter(base, G=2).to(dev)
    npar = sum(p.numel() for p in m.parameters())
    print(f"  总参数 {npar:,}")
    for B, T in ((2, 128), (4, 128), (8, 128), (4, 256)):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            ids = torch.randint(0, info["V"], (B, T), device=dev)
            tgt = torch.randint(0, info["V"], (B, T), device=dev)
            t0 = time.time()
            lg = m(ids)
            loss = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1))
            loss.backward()
            torch.cuda.synchronize()
            dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"  B={B} T={T}: OK  loss {loss.item():.3f}  {dt*1000:.0f} ms  "
                  f"峰值显存 {mem:.2f} GB  "
                  f"{B*T/dt/1000:.1f}k tok/s")
        except torch.cuda.OutOfMemoryError:
            print(f"  B={B} T={T}: OOM")
            torch.cuda.empty_cache()
