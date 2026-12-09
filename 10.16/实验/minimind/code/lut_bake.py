# -*- coding: utf-8 -*-
"""把训练好的 RBF 激活烘焙成分段线性查表（LUT），验证推理期换插值是否等价、多快。"""
import json, math, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smallmodel import SmallLM
from official_train import eval_docs, PAD, IGN, VOCAB
import act_train_small as ATS

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")


class LUTAct(nn.Module):
    """分段线性查表：段内线性插值，区间外按端段斜率线性外延。"""
    def __init__(self, xk, yk):
        super().__init__()
        self.register_buffer("xk", xk.clone().float())
        self.register_buffer("yk", yk.clone().float())

    def forward(self, x):
        dt = x.dtype
        xf = x.contiguous().float()
        idx = torch.searchsorted(self.xk, xf) - 1
        idx = idx.clamp(0, self.xk.numel() - 2)
        x0 = self.xk[idx]; x1 = self.xk[idx + 1]
        y0 = self.yk[idx]; y1 = self.yk[idx + 1]
        return (y0 + (xf - x0) / (x1 - x0) * (y1 - y0)).to(dt)


def rbf_eval(act, x):
    mu = act.mu.detach().float().cpu().numpy()
    sg = torch.exp(act.logs).detach().float().cpu().numpy()
    A = act.A.detach().float().cpu().numpy()
    return sum(A[k] * np.exp(-0.5 * ((x - mu[k]) / sg[k]) ** 2) for k in range(len(mu)))


def bind(m, acts):
    for blk, a in zip(m.blocks, acts):
        blk.act = a
        blk.mlp = types.MethodType(lambda self, x, _a=a: ATS._mlp_with(self, x, _a), blk)


def time_step(m, dev, iters=5):
    tr = np.load(os.path.join(DATA, "docs_mini.npy"), mmap_mode="r")
    ids = torch.as_tensor(np.asarray(tr[:16]), dtype=torch.long).to(dev)
    lab = ids.clone(); lab[ids == PAD] = IGN
    opt = torch.optim.AdamW(m.parameters(), lr=0.0)
    m.train()
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
            l = torch.nn.functional.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
        l.backward(); opt.step()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(iters):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids[:, :-1])
            l = torch.nn.functional.cross_entropy(o.reshape(-1, VOCAB).float(), lab[:, 1:].reshape(-1), ignore_index=IGN)
        l.backward(); opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(ROOT, "results", "_ckpt_rbf8.pt"), map_location=dev, weights_only=False)
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    m = SmallLM(VOCAB, d=256, r=1, n_blocks=4, n_heads=4, n_kv=2, hd=64, inter=704,
                readout="res").to(dev)
    ATS.attach(m, 704, 4, 1.0, False, "rbf")
    m.load_state_dict(ck["model"])
    m.eval()
    base = eval_docs(m, va, dev, maxb=120)[0]
    print("ckpt step %d | RBF 激活 val %.4f  ppl %.3f" % (ck["step"], base, math.exp(base)))
    rbf_acts = [blk.act for blk in m.blocks]
    t_rbf = time_step(m, dev)
    print("  RBF 步时 %.3f s" % t_rbf)

    for lo, hi in ((-4.0, 2.0), (-6.0, 3.0)):
        for K in (8, 16, 32):
            xs = np.linspace(lo, hi, K)
            g = np.linspace(lo, hi, 2001)
            err = max(np.abs(np.interp(g, xs, rbf_eval(a, xs)) - rbf_eval(a, g)).max() for a in rbf_acts)
            print("  重构 K=%2d in [%+.0f,%+.0f]  最大误差 %.4f" % (K, lo, hi, err))

    for lo, hi in ((-4.0, 2.0), (-6.0, 3.0)):
        for K in (8, 16, 32):
            xs = np.linspace(lo, hi, K)
            luts = [LUTAct(torch.tensor(xs, dtype=torch.float32),
                           torch.tensor(rbf_eval(a, xs), dtype=torch.float32)).to(dev) for a in rbf_acts]
            bind(m, luts)
            m.eval()
            v = eval_docs(m, va, dev, maxb=120)[0]
            print("  LUT K=%2d in [%+.0f,%+.0f]  val %.4f  Δ %+0.4f  ppl %.3f" % (
                K, lo, hi, v, v - base, math.exp(v)))
    t_lut = time_step(m, dev)
    print("  LUT 步时 %.3f s  (加速 %.2fx)" % (t_lut, t_rbf / t_lut))


if __name__ == "__main__":
    main()
