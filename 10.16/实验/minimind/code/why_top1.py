# -*- coding: utf-8 -*-
"""为什么 top-1 领先 2 个点，而 ppl 打平？——按置信度分桶拆解。

假设：ppl 由"难 token 的惊讶度"主导（对数尺度、重尾），
      top-1 由"简单 token 的排名"主导（数量多、占大头）。
      若 r=4 只改善了简单 token 的排名，而不改善难 token 的似然，
      就会出现 "top-1 大涨 + ppl 打平"。

做法：用 r=1 对正确 token 给出的概率把 token 分桶，
      在每桶内分别比较 r=1 / r=4 的 CE 与 top-1。

用法: python why_top1.py
"""
import os

import numpy as np
import torch
import torch.nn.functional as F

from smallmodel import SmallLM

VOCAB, PAD = 6400, 0
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
CKPT = os.path.abspath(os.path.join(HERE, "..", "ckpt"))


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res" if "gate" in s else "mean",
                mlp_bias=any(k.endswith(".bg") for k in s)).to(dev)
    m.load_state_dict(s)
    m.eval()
    return m, ck, r


@torch.no_grad()
def collect(m, arr, dev, n=960, batch=8):
    """返回 (目标 token, 该 token 的 log 概率, 是否 top1, 分布熵)"""
    lp_all, y_all, ent_all = [], [], []
    for s in range(0, n, batch):
        ids = torch.as_tensor(np.array(arr[s:s + batch]), dtype=torch.long).to(dev)
        lab = ids.clone()
        lab[ids == PAD] = -100
        logits = m(ids[:, :-1]).float()
        y = lab[:, 1:]
        logp = F.log_softmax(logits, dim=-1)
        lp = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        ok = (logits.argmax(-1) == y)
        ent = -(logp.exp() * logp).sum(-1)
        mask = y != -100
        lp_all.append(lp[mask].cpu())
        y_all.append(ok[mask].cpu())
        ent_all.append(ent[mask].cpu())
    return torch.cat(y_all), torch.cat(lp_all), torch.cat(ent_all)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    m1, ck1, _ = load(os.path.join(CKPT, "r1_round2.pt"), dev)
    m4, ck4, _ = load(os.path.join(CKPT, "r4_round2.pt"), dev)
    print("  r=1 step={}   r=4 step={}".format(ck1["opt_step"], ck4["opt_step"]), flush=True)

    ok1, lp1, ent1 = collect(m1, va, dev)
    ok4, lp4, ent4 = collect(m4, va, dev)
    del m1, m4
    torch.cuda.empty_cache()

    N = len(ok1)
    ce1, ce4 = -lp1.mean().item(), -lp4.mean().item()
    print("\n  === 总体（{} token）===".format(N))
    print("    r=1: ppl {:.3f}  CE {:.4f}  top1 {:.2f}%  平均熵 {:.3f}".format(
        np.exp(ce1), ce1, ok1.float().mean().item() * 100, ent1.mean().item()))
    print("    r=4: ppl {:.3f}  CE {:.4f}  top1 {:.2f}%  平均熵 {:.3f}".format(
        np.exp(ce4), ce4, ok4.float().mean().item() * 100, ent4.mean().item()))

    # ---- 2x2 一致性表 ----
    a = int((ok1 & ok4).sum()); b = int((~ok1 & ok4).sum())
    c = int((ok1 & ~ok4).sum()); d = int((~ok1 & ~ok4).sum())
    print("\n  === top-1 对错交叉表 ===")
    print("    {:>14}{:>12}{:>12}".format("", "r=4 对", "r=4 错"))
    print("    {:>14}{:>12}{:>12}".format("r=1 对", a, c))
    print("    {:>14}{:>12}{:>12}".format("r=1 错", b, d))
    print("    只有 r=4 对（r=1 错）: {:>7} ({:.2f}%)".format(b, b / N * 100))
    print("    只有 r=1 对（r=4 错）: {:>7} ({:.2f}%)".format(c, c / N * 100))
    print("    净胜: +{} 个 token".format(b - c))

    # ---- 按 r=1 的置信度分桶 ----
    p1 = lp1.exp()
    edges = [0.0, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0001]
    names = ["<1e-4", "1e-4~1e-3", "1e-3~1e-2", "1e-2~0.1", "0.1~0.5", ">0.5"]
    print("\n  === 按 r=1 给正确 token 的概率分桶 ===")
    print("    {:>11}{:>9}{:>9}{:>11}{:>11}{:>11}{:>10}".format(
        "桶", "占比", "token数", "r1_CE", "r4_CE", "ΔCE", "Δtop1"))
    for i in range(len(names)):
        m = (p1 > edges[i]) & (p1 <= edges[i + 1])
        n = int(m.sum())
        if n == 0:
            continue
        c1 = -lp1[m].mean().item()
        c4 = -lp4[m].mean().item()
        t1 = ok1[m].float().mean().item() * 100
        t4 = ok4[m].float().mean().item() * 100
        print("    {:>11}{:>8.1f}%{:>9}{:>11.3f}{:>11.3f}{:>+11.3f}{:>+10.2f}".format(
            names[i], n / N * 100, n, c1, c4, c4 - c1, t4 - t1))

    # ---- CE 贡献分解 ----
    print("\n  === CE 总差异的分解（谁贡献了 ppl 差异）===")
    tot = ce4 - ce1
    print("    总 ΔCE = {:+.5f}（{:+.2f}%）".format(tot, tot / ce1 * 100))
    for i in range(len(names)):
        m = (p1 > edges[i]) & (p1 <= edges[i + 1])
        n = int(m.sum())
        if n == 0:
            continue
        contrib = (lp1[m].sum() - lp4[m].sum()).item() / N
        print("    {:>11}: {:+.5f} nats（占总 ΔCE 的 {:>+6.1f}%）".format(
            names[i], contrib, (contrib / tot * 100) if abs(tot) > 1e-9 else 0.0))


if __name__ == "__main__":
    main()
