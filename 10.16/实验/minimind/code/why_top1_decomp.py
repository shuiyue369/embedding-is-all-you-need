# -*- coding: utf-8 -*-
"""为什么 ppl 更差、top-1 却更好？——把 CE 差异按 top-1 结果拆解。

核心思路：
  · top-1 只看"argmax 是否命中" —— 只受那 44% 错的 token 影响
  · CE 看的是 −log p_target，对**所有** token 加权，且 p 越小时权重越大
  · 因此若 r=4 在"两家都错"的 token 上把概率压得更低，
     CE 会变差，而 top-1/top-5 完全不受影响（那些 token 本来就错）

本脚本把总 ΔCE 拆成 4 块：
  both_right / only_r1_right / only_r4_right / both_wrong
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
    return m, ck


@torch.no_grad()
def collect(m, arr, dev, n=960, batch=8):
    lp_all, ok_all, y_all, top5_all = [], [], [], []
    for s in range(0, n, batch):
        ids = torch.as_tensor(np.array(arr[s:s + batch]), dtype=torch.long).to(dev)
        lab = ids.clone()
        lab[ids == PAD] = -100
        logits = m(ids[:, :-1]).float()
        y = lab[:, 1:]
        logp = F.log_softmax(logits, dim=-1)
        lp = logp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        ok = (logits.argmax(-1) == y)
        k5 = logits.topk(5, dim=-1).indices
        t5 = (k5 == y.unsqueeze(-1)).any(-1)
        mask = y != -100
        lp_all.append(lp[mask].cpu()); ok_all.append(ok[mask].cpu())
        top5_all.append(t5[mask].cpu()); y_all.append(y[mask].cpu())
    return torch.cat(lp_all), torch.cat(ok_all), torch.cat(top5_all), torch.cat(y_all)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    m1, ck1 = load(os.path.join(CKPT, "r1_round2.pt"), dev)
    m4, ck4 = load(os.path.join(CKPT, "r4_round2.pt"), dev)
    print("  r=1 step={}  r=4 step={}".format(ck1["opt_step"], ck4["opt_step"]), flush=True)
    lp1, ok1, t51, y = collect(m1, va, dev)
    lp4, ok4, t54, _ = collect(m4, va, dev)

    N = len(lp1)
    ce1, ce4 = -lp1.mean().item(), -lp4.mean().item()
    print("\n  总体 {} token: r1 ppl {:.3f} / top1 {:.2f}% / top5 {:.2f}%".format(
        N, np.exp(ce1), ok1.float().mean() * 100, t51.float().mean() * 100))
    print("               r4 ppl {:.3f} / top1 {:.2f}% / top5 {:.2f}%".format(
        np.exp(ce4), ok4.float().mean() * 100, t54.float().mean() * 100))

    print("\n  === 总 ΔCE 按 top-1 结果拆解（ΔCE = CE4 − CE1，正=r4更差）===")
    print("    {:>16}{:>9}{:>10}{:>10}{:>11}{:>14}".format(
        "分组", "占比", "r1_CE", "r4_CE", "ΔCE", "对总ΔCE贡献"))
    tot = ce4 - ce1
    groups = [
        ("两家都对", ok1 & ok4),
        ("只有r1对", ok1 & ~ok4),
        ("只有r4对", ~ok1 & ok4),
        ("两家都错", ~ok1 & ~ok4),
    ]
    for name, m in groups:
        n = int(m.sum())
        if n == 0:
            continue
        a = -lp1[m].mean().item()
        b = -lp4[m].mean().item()
        contrib = (lp1[m].sum() - lp4[m].sum()).item() / N
        print("    {:>16}{:>8.1f}%{:>10.3f}{:>10.3f}{:>+11.3f}{:>+14.5f}".format(
            name, n / N * 100, a, b, b - a, contrib))
    print("    {:>16}{:>8}{:>10}{:>10}{:>+11.5f}".format("合计", "", "", "", tot))

    # CE 集中度：多少 token 贡献了多少 CE
    ce_tok1 = -lp1
    srt, _ = torch.sort(ce_tok1, descending=True)
    cum = torch.cumsum(srt, 0) / srt.sum()
    print("\n  === CE 集中度（r=1）===")
    for frac in (0.01, 0.02, 0.05, 0.10, 0.25):
        k = int(N * frac)
        print("    最难的 {:>4.0f}% token 贡献了 {:>5.1f}% 的总 CE".format(
            frac * 100, cum[k - 1].item() * 100))

    # top-5 的拆解
    print("\n  === top-5 交叉表 ===")
    a = int((t51 & t54).sum()); b = int((~t51 & t54).sum())
    c = int((t51 & ~t54).sum()); d = int((~t51 & ~t54).sum())
    print("    两家都对 {:>7}  只有r4对 {:>7}  只有r1对 {:>7}  两家都错 {:>7}".format(a, b, c, d))
    print("    top-5 净胜: {:+d} token（r=4）".format(b - c))

    # 若限制在"两家都对"的 token 上，ppl 谁更好？
    m = ok1 & ok4
    print("\n  === 只看'两家 top-1 都对'的 token（占 {:.1f}%）===".format(int(m.sum()) / N * 100))
    print("    r1 CE {:.4f}   r4 CE {:.4f}   Δ {:+.4f}（r4 更差 {:.1f}%）".format(
        -lp1[m].mean().item(), -lp4[m].mean().item(),
        (-lp4[m].mean() + lp1[m].mean()).item(),
        ((-lp4[m].mean() + lp1[m].mean()) / -lp1[m].mean() * 100).item()))


if __name__ == "__main__":
    main()
