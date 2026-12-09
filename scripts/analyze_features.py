# -*- coding: utf-8 -*-
"""特征分析：秩审计 + 保留/提取探针（冻结已训练 ckpt，零梯度）

量化"保留特征"与"提取特征"两个维度：
  保留特征 = 第 L 层 token 表示还能线性读出输入 token 身份的比例（逐层衰减）
  提取特征 = 第 L 层句向量能线性读出任务标签的准确率（逐层上升曲线）
  秩审计   = 语义矩阵 32×32 的平均奇异值谱与有效秩（检验"1024 维"是否真实

用法（CUDA 环境）：
  python analyze_features.py --task senti --train-limit 2000 \
      --ckpt ckpt_s2k_std.pt --ckpt ckpt_s2k_matrix.pt --ckpt ckpt_s2k_matv2.pt
输出 features_analysis.json（画图由 make_charts.py 负责）。
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cls_understanding import CLSModel, TASKS, build_vocab, encode


@torch.no_grad()
def collect_reps(model, X, M, batch=64):
    """返回每层表示（全部搬到 CPU，避免在 GPU 驻留大张量）：
    matrix 为 (N,T,32,32) 列表，std 为 (N,T,128) 列表。
    层 0 = 输入（emb+pos），层 i = 第 i 个 block 输出。"""
    device = next(model.parameters()).device
    feats = [[] for _ in range(len(model.blocks) + 1)]

    def hook(i):
        def fn(mod, inp, out):
            feats[i + 1].append(out.detach().cpu())  # 立即移出 GPU
        return fn

    handles = [blk.register_forward_hook(hook(i))
               for i, blk in enumerate(model.blocks)]
    for i in range(0, len(X), batch):
        ids = X[i:i + batch].to(device)
        mk = M[i:i + batch].to(device)
        x = model.emb_v(model.emb_u(ids)) + \
            model.pos(torch.arange(ids.shape[1], device=device))[None]
        feats[0].append(x.detach().cpu())
        model(ids, mk)  # 触发 hooks
    for h in handles:
        h.remove()
    return [torch.cat(f, dim=0) for f in feats]


def per_token_matrix_stats(rep4d, mask, max_mats=8000):
    """rep4d: (N,T,32,32)，mask: (N,T) True=padding。CPU 上分批 SVD。
    返回平均奇异值谱与有效秩。注意：绝不整批丢给 GPU（TDR 风险）。"""
    X = rep4d[~mask].float()  # (n,32,32)，已在 CPU
    if len(X) > max_mats:
        idx = torch.randperm(len(X))[:max_mats]
        X = X[idx]
    sv_all = []
    for i in range(0, len(X), 2000):  # 分批 SVD，单批内核短
        sv_all.append(torch.linalg.svdvals(X[i:i + 2000]))
        print(f"    svd batch {i//2000} done", flush=True)
    sv = torch.cat(sv_all)                      # (n,32)
    sv_mean = sv.mean(dim=0)
    p = sv / sv.sum(dim=1, keepdim=True).clamp(min=1e-12)
    ent = -(p * p.clamp(min=1e-12).log()).sum(dim=1)
    eff_rank = ent.exp().mean().item()
    s1 = sv[:, 0]
    rank1 = (sv > 0.01 * s1[:, None]).float().mean(dim=0).sum().item()
    return sv_mean.tolist(), eff_rank, rank1


def cloud_pr(rep, mask, max_tok=10000):
    """token 表示云的有效维度（participation ratio）。CPU 上做。"""
    X = rep[~mask].float()
    if len(X) > max_tok:
        idx = torch.randperm(len(X))[:max_tok]
        X = X[idx]
    X = X - X.mean(dim=0, keepdim=True)
    print(f"    cloud svd on {tuple(X.shape)} (cpu)...", flush=True)
    sv = torch.linalg.svdvals(X)
    pr = (sv.sum() ** 2 / (sv ** 2).sum()).item()
    print("    cloud svd done", flush=True)
    return pr


def ridge_fit_predict(Xf, Yf, Xe, Ye, lam_scale=0.01):
    """闭式岭回归分类器。X: (n,d)，Y: (n,) 长整型标签。"""
    n_classes = int(max(Yf.max().item(), Ye.max().item())) + 1
    Yf1h = torch.nn.functional.one_hot(Yf, n_classes).float()
    A = Xf.T @ Xf
    lam = lam_scale * torch.diagonal(A).mean()
    A = A + lam * torch.eye(A.shape[0], device=A.device)
    W = torch.linalg.solve(A, Xf.T @ Yf1h)
    pred = (Xe @ W).argmax(dim=1)
    return (pred == Ye).float().mean().item()


def tokens_xy(rep, ids, mask, max_tok=15000):
    """展开为 (n,d) 特征与 token id 标签（仅有效位置）。CPU 上做。"""
    B, T = ids.shape
    feat = rep.reshape(B * T, -1)[(~mask).reshape(-1)]
    lab = ids.reshape(-1)[(~mask).reshape(-1)]
    if len(feat) > max_tok:
        idx = torch.randperm(len(feat))[:max_tok]
        feat, lab = feat[idx], lab[idx]
    return feat, lab


def pooled_rep(rep, mask):
    m = (~mask).float()[:, :, None]
    return (rep.reshape(len(rep), rep.shape[1], -1) * m).sum(dim=1) / \
        m.sum(dim=1).clamp(min=1.0)


def load_model(ckpt_path, task, train_limit, device):
    ck = torch.load(ckpt_path, map_location=device)
    arch = ck.get("arch")
    loader, n_classes, _ = TASKS[task]
    train_rows, val_rows, test_rows = loader()
    if train_limit and len(train_rows) > train_limit:
        train_rows = train_rows[:train_limit]
    if arch and "vocab" in ck:
        vocab = ck["vocab"]
    else:  # 旧断点无 arch/vocab：从权重形状推断架构，重建词表
        sd = ck["model"]
        is_std = "blocks.0.qkv.weight" in sd
        emb_rank = sd["emb_u.weight"].shape[1]
        is_slot = "blocks.0.ln1.bias" not in sd  # LayerNorm 有 bias，SlotRMSNorm 只有 gain
        is_outer = "blocks.0.fc1.P" in sd
        arch = {"model": "std" if is_std else "matrix",
                "heads": 4, "norm": "slot" if is_slot else "flat",
                "mlp": "outer" if is_outer else "bilinear",
                "emb_rank": emb_rank, "dropout": 0.1,
                "max_len": sd["pos.weight"].shape[0]}
        texts = []
        for t, _ in train_rows:
            texts.extend(t if isinstance(t, tuple) else [t])
        vocab = build_vocab(texts)
        print(f"INFER arch from state_dict: {arch}", flush=True)
    shape = tuple(arch.get("shape", [32, 32]))
    model = CLSModel(len(vocab), n_classes, arch["model"],
                     emb_rank=arch["emb_rank"], dropout=arch["dropout"],
                     max_len=arch["max_len"], heads=arch.get("heads", 4),
                     norm=arch.get("norm", "flat"),
                     mlp=arch.get("mlp", "bilinear"),
                     n_blocks=arch.get("blocks", 2),
                     shape=shape, maps=arch.get("maps", 12),
                     linear=arch.get("linear", "bilinear"),
                     learn_temp=arch.get("temp", False)).to(device)
    model.load_state_dict(ck["best_state"] if ck.get("best_state") is not None
                          else ck["model"])
    model.eval()
    return model, vocab, train_rows, val_rows, test_rows, arch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="senti")
    ap.add_argument("--train-limit", type=int, default=2000)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="只用各 split 前 200 条，快速验证全路径安全")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out = {"task": args.task, "models": {}}
    if os.path.exists("features_analysis.json"):
        try:  # 续跑：跳过已完成的模型
            with open("features_analysis.json", encoding="utf-8") as f:
                out = json.load(f)
        except Exception:
            pass
    for path in args.ckpt:
        name = os.path.splitext(os.path.basename(path))[0]
        if name in out["models"]:
            print(f"SKIP {name} (already done)", flush=True)
            continue
        model, vocab, train_rows, val_rows, test_rows, arch = \
            load_model(path, args.task, args.train_limit, device)
        if args.smoke:
            train_rows, val_rows, test_rows = \
                train_rows[:200], val_rows[:200], test_rows[:200]
        print(f"LOAD {name} arch={arch}", flush=True)

        Xtr, Mtr = encode([t for t, _ in train_rows], vocab, args.max_len)
        Xva, Mva = encode([t for t, _ in val_rows], vocab, args.max_len)
        Xte, Mte = encode([t for t, _ in test_rows], vocab, args.max_len)
        Ytr = torch.tensor([y for _, y in train_rows])
        Yva = torch.tensor([y for _, y in val_rows])
        Yte = torch.tensor([y for _, y in test_rows])

        reps_tr = collect_reps(model, Xtr, Mtr)
        reps_va = collect_reps(model, Xva, Mva)
        reps_te = collect_reps(model, Xte, Mte)

        n_layers = len(reps_tr)
        entry = {"arch": arch, "layers": []}
        for L in range(n_layers):
            lay = {}
            # 展平成 3D 统一处理（matrix 4D -> (N,T,1024)）
            def flat(r):
                return r if r.dim() == 3 else r.reshape(*r.shape[:2], -1)
            r_tr, r_va, r_te = flat(reps_tr[L]), flat(reps_va[L]), flat(reps_te[L])

            # 保留探针：token id 线性可读性（probe 用 val 拟合、test 评估）
            Xf, Yf = tokens_xy(r_va, Xva, Mva)
            Xe, Ye = tokens_xy(r_te, Xte, Mte)
            lay["token_probe_acc"] = ridge_fit_predict(Xf, Yf, Xe, Ye)

            # 提取探针：句向量标签可读性
            pv = pooled_rep(r_va, Mva)
            pe = pooled_rep(r_te, Mte)
            lay["label_probe_acc"] = ridge_fit_predict(pv, Yva, pe, Yte)

            # 表示云有效维度
            lay["cloud_pr"] = cloud_pr(flat(reps_tr[L]), Mtr)

            # 秩审计（仅矩阵模型）
            if reps_tr[L].dim() == 4:
                sv, er, r1 = per_token_matrix_stats(reps_te[L], Mte)
                lay["sv_mean"] = sv
                lay["eff_rank"] = er
                lay["rank_at_1pct"] = r1
            entry["layers"].append(lay)
            print(f"  layer {L}: token_probe={lay['token_probe_acc']:.4f} "
                  f"label_probe={lay['label_probe_acc']:.4f} "
                  f"cloud_pr={lay['cloud_pr']:.1f} "
                  + (f"eff_rank={lay['eff_rank']:.2f} "
                     f"rank@1%={lay['rank_at_1pct']:.1f}"
                     if "eff_rank" in lay else ""), flush=True)
        out["models"][name] = entry
        with open("features_analysis.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)  # 每模型落盘，防中断丢失

    print("saved features_analysis.json", flush=True)


if __name__ == "__main__":
    main()
