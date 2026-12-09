# -*- coding: utf-8 -*-
"""审计：用真实检查点权重，直接测量表示的数值秩与 cloud_pr 的真实构成。

不需要数据集：用检查点里的词表大小随机采样 token id 前向即可。
关键问题：一个 m x n 的表示矩阵秩 <= m；那么对所有 token 位置的表示做
cloud_pr（协方差奇异值的参与比）时，PR 是否可能远大于 m？
若可能，则 PR 的"有效维数"解读是伪零奇异值造成的假象。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CKPT_DIR = os.path.join(os.path.dirname(HERE), "checkpoints")


def cloud_pr_full(X, tag):
    X = X - X.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(X)
    e = sv ** 2
    pr = (sv.sum() ** 2 / e.sum()).item()
    nz = int((sv > 1e-12 * sv[0]).sum())
    # 固定相对阈值截断后的 PR（只保留 > tau*sigma_max 的方向）
    for tau in (1e-3, 1e-4, 1e-6):
        keep = sv > tau * sv[0]
        e2 = sv[keep] ** 2
        pr_t = (sv[keep].sum() ** 2 / e2.sum()).item()
        print(f"    {tag:26} tau={tau:<7g} 保留方向={int(keep.sum()):<5} PR={pr_t:9.2f}")
    print(f"    {tag:26} 全谱            数值秩={nz:<5} PR={pr:9.2f}  "
          f"sigma_min/sigma_max={sv[-1]/sv[0]:.2e}")
    print(f"    {tag:26} 前 m 个 sigma^2 能量占比见下")
    return sv


def rank_of(x):
    return int(torch.linalg.matrix_rank(x).item())


def audit(ckpt_name, n_tok=64, seq=128, seed=0):
    p = os.path.join(CKPT_DIR, ckpt_name)
    if not os.path.exists(p):
        print(f"MISSING {ckpt_name}")
        return
    from cls_understanding import CLSModel  # noqa
    ck = torch.load(p, map_location="cpu", weights_only=False)
    arch = ck["arch"]
    V = len(ck["vocab"])
    nc = ck["model"]["head.weight"].shape[0]
    model = CLSModel(V, nc, arch["model"], emb_rank=arch["emb_rank"],
                     dropout=0.0, max_len=arch["max_len"],
                     heads=arch.get("heads", 4), norm=arch.get("norm", "slot"),
                     mlp=arch.get("mlp", "bilinear"),
                     n_blocks=arch.get("blocks", 2),
                     shape=tuple(arch.get("shape", [32, 32])),
                     maps=arch.get("maps", 12),
                     linear=arch.get("linear", "bilinear"),
                     learn_temp=arch.get("temp", False))
    model.load_state_dict(ck["best_state"] if ck.get("best_state") is not None
                          else ck["model"])
    model.eval()
    print("=" * 78)
    print(f"{ckpt_name}")
    print(f"  arch: model={arch['model']} shape={tuple(arch.get('shape',[32,32]))} "
          f"linear={arch.get('linear')} norm={arch.get('norm')} "
          f"emb_rank={arch['emb_rank']} m={arch['model']}")
    torch.manual_seed(seed)
    ids = torch.randint(3, V, (n_tok, seq))
    mask = torch.zeros(n_tok, seq, dtype=torch.bool)
    feats = [[] for _ in range(len(model.blocks) + 1)]
    hs = [b.register_forward_hook(
        (lambda i: (lambda m, i_, o: feats[i + 1].append(o.detach())))(i))
        for i, b in enumerate(model.blocks)]
    with torch.no_grad():
        x = model.emb_v(model.emb_u(ids)) + model.pos(torch.arange(seq))[None]
        feats[0].append(x.detach())
        model(ids, mask)
    for h in hs:
        h.remove()
    for L, f in enumerate(feats):
        r = torch.cat(f, 0)  # (N,seq[,m,n])
        got = r[~mask]
        if r.dim() == 4:
            m, n = r.shape[-2:]
            rk = rank_of(got[0].float())
            print(f"  L{L}: 表示 (T,{m},{n})  单位置数值秩={rk} (上限 {min(m, n)})")
            X = got.reshape(-1, m * n).float()
        else:
            print(f"  L{L}: 表示 (T,{r.shape[-1]})")
            X = got.float()
        cloud_pr_full(X, f"L{L} cloud_pr")


for nm in ["ckpt_s2k_std.pt", "ckpt_s2k_matv2.pt", "ckpt_s2k_matsingle.pt",
           "ckpt_s2k_matsingle_d64.pt", "ckpt_l2k_matsingle_d64.pt"]:
    try:
        audit(nm)
    except Exception as ex:
        print(f"ERROR {nm}: {type(ex).__name__}: {ex}")
