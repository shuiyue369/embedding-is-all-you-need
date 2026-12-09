# -*- coding: utf-8 -*-
"""在检查点上诊断：各行到底有没有"功能性差异"，以及任何读出最多能榨出多少。

不占 GPU（强制 CPU）——训练跑着的时候也能安全运行。

用法:
    python measure_readout.py 10.16/spec/残差读出/ckpt/r4_mean.pt [更多 ckpt ...]

输出四组量（都在真实验证文本上算）：
  A. 行有效秩（去行均值后，天花板 = r-1）—— 衡量表征层面的塌缩
  B. |d_i| / |s̄| —— 行差相对公共分量的幅度
  C. 逐行 logits 的相对离散度 —— 各行是否对"预测"有不同意见
  D. 每行单独作读出时的 CE，以及"每 token 取最优行"的 oracle CE
     -> oracle 与 mean 的差距 = 任何行混合读出的理论上限收益
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join("10.16", "spec", "models"))
from rowmodel_spec import SpecTransformer  # noqa: E402

DEV = "cpu"


def load_val_ids(block, n_batch, seed=1234):
    """复现训练脚本的验证集切分（最后 800 篇），只取 n_batch 批做统计。

    编码一次后缓存成 .npy，避免每次重复解析 292MB 的 jsonl（会抢训练 CPU）。
    """
    cache = os.path.join("10.16", "spec", "残差读出", "_val_ids_cache.npy")
    if os.path.exists(cache):
        import numpy as np
        ids_all = torch.as_tensor(np.load(cache), dtype=torch.long)
    else:
        sys.path.insert(0, os.path.join("10.16", "spec", "train"))
        import numpy as np
        import corpora_thuc  # noqa: E402
        docs = corpora_thuc.load_thucnews()
        tr_p, va_p = docs[:-800], docs[-800:]
        stoi, itos = corpora_thuc.build_char_vocab(tr_p, max_vocab=4000)
        va = corpora_thuc.encode_stream(va_p, stoi)
        ids_all = torch.as_tensor(va, dtype=torch.long)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.save(cache, np.asarray(va, dtype=np.int32))
    ids = ids_all
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_batch):
        st = torch.randint(0, len(ids) - block - 1, (1,), generator=g).item()
        out.append(ids[st:st + block + 1])
    return torch.stack(out)


def eff_rank(x):
    """x: (r, d) -> 去行均值后的有效秩（熵指数）"""
    r = x.shape[0]
    if r < 2:
        return 0.0
    c = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(c)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * p.log()).sum()))


def build(ck):
    a = ck["args"]
    m = SpecTransformer(
        ck["model"]["tok.weight"].shape[0],
        d=a["d"], r=a["r"], n_blocks=a["blocks"],
        mlp=a.get("mlp", "3d"), norm=a.get("norm", "row"),
        j_mode=a.get("j_mode", "sqrt"), readout=a.get("readout", "mean"),
        causal=True, rope=(not a.get("no_rope", False)),
        row_init=a.get("row_init", "orth"), mlp_init=a.get("mlp_init", "identity"))
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def analyse(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = build(ck)
    a = ck.get("args", {})
    r, d = m.r, m.d
    name = os.path.basename(path).replace(".pt", "")
    V = m.tok.weight.shape[0]
    ids = load_val_ids(a.get("block", 128), 6)

    with torch.no_grad():
        st = m.forward_rows(ids)          # list of (B,L,r,d)
        x = st[-1]                         # 最终归一化后
        B_, L_, r_, d_ = x.shape
        flat = x.reshape(-1, r_, d_)       # (N, r, d)

        # A. 行有效秩（逐 token 算，再平均）
        ers = [eff_rank(flat[i]) for i in range(min(flat.shape[0], 2000))]
        er = sum(ers) / len(ers)

        # B. 行差 / 公共分量 幅度
        sbar = flat.mean(1, keepdim=True)
        dif = flat - sbar
        ratio = float(dif.norm(dim=-1).mean() / sbar.norm(dim=-1).mean())

        # C/D. 逐行 logits
        E = m.tok.weight                    # (V, d) 权重绑定
        tgt = ids[:, 1:].reshape(-1)        # (N,)
        xr = x[:, :-1].reshape(-1, r_, d_)  # 用前 L-1 个位置预测下一个
        logits_each = torch.einsum("nrd,vd->nrv", xr, E)   # (N,r,V)
        logits_mean = logits_each.mean(1, keepdim=True)     # (N,1,V)
        spread = float((logits_each - logits_mean).norm(dim=-1).mean()
                       / logits_mean.norm(dim=-1).mean())

        def ce(lg):
            return float(torch.nn.functional.cross_entropy(
                lg.reshape(-1, V), tgt, reduction="mean"))

        ce_mean = ce(logits_mean.expand(-1, r_, -1).contiguous().mean(1))
        ce_rows = [ce(logits_each[:, i, :]) for i in range(r_)]
        # oracle：每 token 选 CE 最小的那一行（乐观上界）
        per_tok = torch.stack([
            torch.nn.functional.cross_entropy(
                logits_each[:, i, :], tgt, reduction="none") for i in range(r_)], 1)
        ce_oracle = float(per_tok.min(1).values.mean())
        oracle_gain = ce_oracle - ce_mean     # 负值 = oracle 更好

        # --- 参数化零假设：同样的离散度，但内容是纯噪声 ---
        # 观测到的行差幅度 logits_each - logits_mean 有多大，就用多大的高斯噪声
        # 造 r 个候选，同样做 "r 选 1"。纯噪声也会因选择效应产生收益，
        # 这就是"选择效应"的基线。真 oracle 收益若明显更负，说明行差有真实信号。
        dev = logits_each - logits_mean
        sig = float(dev.std())
        # 观测到的行差天然满足 Σ_i dev_i = 0，噪声也要满足这个约束才公平
        g = torch.Generator().manual_seed(7)
        noise_gains = []
        for _ in range(8):
            eps = torch.randn(logits_each.shape, generator=g) * sig
            eps = eps - eps.mean(1, keepdim=True)      # 强制零和
            lg = logits_mean + eps
            pt = torch.stack([torch.nn.functional.cross_entropy(
                lg[:, i, :], tgt, reduction="none") for i in range(r_)], 1)
            noise_gains.append(float(pt.min(1).values.mean()) - ce_mean)
        noise_gain = sum(noise_gains) / len(noise_gains)
        noise_sd = (sum((x - noise_gain) ** 2 for x in noise_gains)
                    / len(noise_gains)) ** 0.5
        # 行差之间的相关性（平均两两余弦）：越高说明四行越"一起动"，
        # 越不像四个独立的信息源
        dv = dev.reshape(-1, r_, dev.shape[-1]).float()
        dn = dv / (dv.norm(dim=-1, keepdim=True) + 1e-9)
        cos = torch.einsum("nid,njd->nij", dn, dn)
        pairs = [(i, j) for i in range(r_) for j in range(i + 1, r_)]
        cos_mean = float(sum(cos[:, i, j].mean() for i, j in pairs) / len(pairs))
        # 真 oracle 相对噪声基线的超额收益（负 = 行差有真实信号）
        excess = oracle_gain - noise_gain

    print("=" * 78)
    print("{}   (r={}, d={}, blocks={}, readout={})".format(
        name, r, d, a.get("blocks"), a.get("readout")))
    print("=" * 78)
    print("  A. 行有效秩（去均值）      : {:.3f} / 天花板 {}".format(er, r - 1))
    print("  B. |行差| / |公共分量|     : {:.4f}".format(ratio))
    print("  C. 逐行 logits 相对离散度  : {:.4f}".format(spread))
    print("  D. CE(mean 读出)           : {:.4f}".format(ce_mean))
    print("     各单独作读出             : {}".format(
        " ".join("{:.4f}".format(v) for v in ce_rows)))
    print("     CE(oracle 每token选最好行): {:.4f}   (收益 {:+.4f} nats)".format(
        ce_oracle, oracle_gain))
    print("     CE(纯噪声零假设，同样{}选1): {:+.4f} ± {:.4f} (收益)".format(
        r_, noise_gain, noise_sd))
    print("     >>> 真 oracle 相对噪声基线的超额: {:+.4f} nats".format(excess))
    print("         （负值 = 行差有真实信号；≥0 = 与噪声无异/更差）")
    print("     行差两两余弦（平均）    : {:+.4f}  (0=彼此独立，1=完全同步)".format(
        cos_mean))
    if hasattr(m, "read_gate"):
        t = m.read_gate.detach().flatten().tolist()
        tt = [0.0] + t + [0.0]
        w = [1.0 / r + tt[j] - tt[j + 1] for j in range(r)]
        print("  gate t = {}   有效行权重 w = {}".format(
            [round(v, 4) for v in t], [round(v, 4) for v in w]))
        print("     学到的读出 CE          : {:.4f}".format(ce(m(ids)[:, :-1].reshape(-1, V))))
    print("  判读：oracle 收益接近 0 => 行差里没有可用信息，改读出无用；")
    print("        oracle 收益明显 > 0 而 mean 差  => 有信息但读出没用上，值得改读出。")
    print()


if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        print(__doc__)
        sys.exit(0)
    for p in paths:
        if os.path.exists(p):
            analyse(p)
        else:
            print("跳过（不存在）:", p)
