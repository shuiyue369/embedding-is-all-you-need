# -*- coding: utf-8 -*-
"""决定性混淆检验：token 保留探针 42% vs 16.5% 的 3 倍差距，
是"矩阵 block 保住了特征"，还是"表示维度 1024 vs 128 + 随机升维"本身？

做法：取 std 检查点的中间层表示（128 维），分别
  (a) 原样 128 维
  (b) 乘一个【随机】矩阵升到 1024 维（纯升维，不增加任何信息）
  (c) 用矩阵版自己的 emb_v(96x1024) 随机初值升到 1024 维
然后跑同样的线性探针，比较准确率。
若 (b)/(c) 的准确率明显高于 (a)，则"维度本身"就能抬高探针分数，
3 倍差距不能全部归因于 block 结构。
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CK = os.path.join(os.path.dirname(HERE), "checkpoints")
from cls_understanding import CLSModel, TASKS, build_vocab, encode  # noqa

torch.manual_seed(0)


def ridge(Xf, Yf, Xe, Ye, lam_scale=0.01):
    nc = int(max(Yf.max().item(), Ye.max().item())) + 1
    Y1 = torch.nn.functional.one_hot(Yf, nc).float()
    A = Xf.T @ Xf
    lam = lam_scale * torch.diagonal(A).mean()
    A = A + lam * torch.eye(A.shape[0])
    W = torch.linalg.solve(A, Xf.T @ Y1)
    return ((Xe @ W).argmax(1) == Ye).float().mean().item()


def reps(model, X, M, layer, batch=256):
    """取第 layer 层的输出（layer=0 -> 输入 emb+pos）"""
    out = []
    hs = []
    if layer > 0:
        blk = model.blocks[layer - 1]
        hs.append(blk.register_forward_hook(lambda mo, i, o: out.append(o.detach())))
    dev = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, len(X), batch):
            ids, mk = X[i:i + batch].to(dev), M[i:i + batch].to(dev)
            if layer == 0:
                out.append(model.emb_v(model.emb_u(ids)) +
                           model.pos(torch.arange(ids.shape[1], device=dev))[None])
            else:
                model(ids, mk)
    for h in hs:
        h.remove()
    return torch.cat(out, 0)


def tokens_xy(rep, ids, mask, max_tok=15000):
    B, T = ids.shape
    f = rep.reshape(B * T, -1)[(~mask).reshape(-1)]
    l = ids.reshape(-1)[(~mask).reshape(-1)]
    if len(f) > max_tok:
        idx = torch.randperm(len(f))[:max_tok]
        f, l = f[idx], l[idx]
    return f.float(), l


def build(name, vocab=None, train_rows=None):
    ck = torch.load(os.path.join(CK, name), map_location="cpu", weights_only=False)
    arch = ck.get("arch")
    if arch is None or "vocab" not in ck:      # 旧断点：从权重形状反推架构
        sd = ck["model"]
        is_std = "blocks.0.qkv.weight" in sd
        arch = {"model": "std" if is_std else "matrix", "heads": 4,
                "norm": "slot" if "blocks.0.ln1.bias" not in sd else "flat",
                "mlp": "outer" if "blocks.0.fc1.P" in sd else "bilinear",
                "emb_rank": sd["emb_u.weight"].shape[1], "dropout": 0.1,
                "max_len": sd["pos.weight"].shape[0]}
        ck["vocab"] = vocab
        print(f"  (旧断点，反推 arch={arch})")
    V = len(ck["vocab"])
    nc = ck["model"]["head.weight"].shape[0]
    mo = CLSModel(V, nc, arch["model"], emb_rank=arch["emb_rank"], dropout=0.0,
                  max_len=arch["max_len"], heads=arch.get("heads", 4),
                  norm=arch.get("norm", "slot"), mlp=arch.get("mlp", "bilinear"),
                  n_blocks=arch.get("blocks", 2),
                  shape=tuple(arch.get("shape", [32, 32])),
                  maps=arch.get("maps", 12), linear=arch.get("linear", "bilinear"),
                  learn_temp=arch.get("temp", False))
    mo.load_state_dict(ck["best_state"] if ck.get("best_state") is not None
                       else ck["model"])
    mo.eval()
    return mo, ck


# 用 senti 2k 协议的数据
train_rows, val_rows, test_rows = TASKS["senti"][0]()
tr = train_rows[:2000]
texts = []
for t, _ in tr:
    texts.extend(t if isinstance(t, tuple) else [t])
vocab = build_vocab(texts)
Xva, Mva = encode([t for t, _ in val_rows], vocab, 128)
Xte, Mte = encode([t for t, _ in test_rows], vocab, 128)
print(f"probe 拟合集={len(val_rows)} 句 / 评估集={len(test_rows)} 句")

std, _ = build("ckpt_s2k_std.pt", vocab, tr)
mat, _ = build("ckpt_s2k_matsingle_d64.pt", vocab, tr)

results = {}
for layer in (0, 1, 2):
    r = reps(std, Xva, Mva, layer)
    rte = reps(std, Xte, Mte, layer)
    Xf, Yf = tokens_xy(r, Xva, Mva)
    Xe, Ye = tokens_xy(rte, Xte, Mte)
    base = ridge(Xf, Yf, Xe, Ye)
    results[f"std L{layer} (128维, 原样)"] = base
    d = r.shape[-1]

    # (b) 随机正交/高斯升维到 1024，纯线性且保持信息
    for tag, seed in (("高斯随机 128->1024", 1), ("高斯随机2 128->1024", 2)):
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(d, 1024, generator=g) / d ** 0.5
        Xf2, Xe2 = Xf @ W, Xe @ W
        results[f"std L{layer} ({tag})"] = ridge(Xf2, Yf, Xe2, Ye)

    # (c) 直接随机把 128 维替换成 1024 维随机投影（下界参考）
    g = torch.Generator().manual_seed(3)
    W = torch.randn(d, 1024, generator=g)
    results[f"std L{layer} (未归一化随机)"] = ridge(Xf @ W, Yf, Xe @ W, Ye)

    # 矩阵版自身，作对照
    rm = reps(mat, Xva, Mva, layer)
    rmt = reps(mat, Xte, Mte, layer)
    Xf3, Yf3 = tokens_xy(rm, Xva, Mva)
    Xe3, Ye3 = tokens_xy(rmt, Xte, Mte)
    results[f"matrix L{layer} (1024维, 原样)"] = ridge(Xf3, Yf3, Xe3, Ye3)

print()
print("=" * 78)
print("token 保留探针（val 拟合 / test 评估，闭式岭回归）")
print("=" * 78)
for k, v in results.items():
    print(f"  {k:<40} {v*100:6.2f}%")
print()
print("解读：若 (b)/(c) 行显著高于同层 'std 原样' 行，则维度本身抬高探针分数。")
