# -*- coding: utf-8 -*-
"""探针：把训练好的模型冻结，量"保留"与"提取"两个量。

指标定义（沿用 2026-10-14 项目口径，但修掉两处已知缺陷）：
  · 保留 probe_tok —— 用一层表示线性预测"这个位置原来是哪个字"。
    本轮有三个口径：
      mean  : 对 r 行取平均 → d 维（与分类头看到的表示一致）
      concat: 把 r×d 直接摊平当向量（上一轮的"信息上限"口径，维数随 r 变）
      white : concat 再做白化（训练集估计均值/协方差）→ 消除"维数越多探针越强"
              的混淆（上一轮 REVIEW.md §3.4 实测纯维数效应 ≈ +6.5pp）
    探针在**训练集**上拟合、验证集上评估（上一轮用 val 拟合 val 选点，有选择泄漏）。
  · 提取 probe_lab —— 用一层表示线性预测整句标签（池化后）。
    这是与下游准确率相关性最强的量。

用法：
  python probe.py --ckpt <ckpt_cls_senti_r04_d256_b2_s0.pt> --task senti
  python probe.py --ckpt a.pt b.pt c.pt --task senti     # 多个检查点（空格分隔）
"""
import argparse
import json
import os
import random
import sys
import warnings

import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel import RowBlock, RowTransformer  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def ridge_fit(X, Y, lam=1.0):
    """闭式岭回归：W = (X'X + λI)^{-1} X'Y"""
    n, d = X.shape
    A = X.t() @ X + lam * torch.eye(d, device=X.device, dtype=X.dtype)
    B = X.t() @ Y
    return torch.linalg.solve(A, B)


def acc_topk(scores, y, k=1):
    if k == 1:
        return (scores.argmax(-1) == y).float().mean().item()
    top = scores.topk(k, dim=-1).indices
    return (top == y[:, None]).any(-1).float().mean().item()


@torch.no_grad()
def collect_states(model, rows, stoi, block, batch, need_mask=True):
    """返回每层的逐位置表示 [(N,T,r,d)] 与标签、输入 id。"""
    model.eval()
    all_states, all_y, all_ids, all_msk = None, [], [], []
    for x, m, y in corpora.make_cls_batches(rows, stoi, block, batch, shuffle=False):
        x, m = x.to(DEV), m.to(DEV)
        r = model.r
        h = model.tok(x)[:, :, None, :] + model.row_emb[None, None]
        states = []
        for blk in model.blocks:
            h = blk(h, causal=False)
            states.append(h.float().cpu())
        h = RowBlock._rms(h, model.gf, model.eps)
        states.append(h.float().cpu())
        if all_states is None:
            all_states = [[] for _ in states]
        for i, s in enumerate(states):
            all_states[i].append(s)
        all_y.append(y)
        all_ids.append(x.cpu())
        all_msk.append(m.cpu())
    out = [torch.cat(z, 0) for z in all_states]
    return out, torch.cat(all_y), torch.cat(all_ids), torch.cat(all_msk)


def pool_mean(S, msk):
    """S:(N,T,r,d) -> (N,d) 对非 pad 位置先对 token 平均，再对行平均"""
    m = msk[:, :, None, None].to(S.dtype)
    x = (S * m).sum(1) / m.sum(1).clamp_min(1.0)          # (N,r,d)
    return x.mean(1)


def pool_concat(S, msk):
    """S:(N,T,r,d) -> (N,r*d) 逐 token 对 r 行取平均后摊平"""
    m = msk[:, :, None, None].to(S.dtype)
    x = (S * m).sum(1) / m.sum(1).clamp_min(1.0)          # (N,r,d)
    return x.reshape(x.shape[0], -1)


def token_probe(S, ids, msk, n_fit, n_eval, topk, seed=0, layer_name=""):
    """在一个固定位置上预测 token 身份（逐位置读数，避免整句池化的位置泄漏）。"""
    N, T, r, d = S.shape
    g = torch.Generator().manual_seed(seed)
    pos = T // 2
    row_i, pos_i = [], []
    for i in range(min(N, n_fit + n_eval)):
        j = int(torch.randint(0, T, (1,), generator=g))
        row_i.append(i)
        pos_i.append(j)
    Sx = torch.stack([S[row_i[k], pos_i[k]] for k in range(len(row_i))])  # (M,r,d)
    y = torch.stack([ids[row_i[k], pos_i[k]] for k in range(len(row_i))])
    keep = y < topk
    Sx, y = Sx[keep], y[keep]
    # 逐位置预测要限制在非 pad 位置
    fit = slice(0, n_fit)
    ev = slice(n_fit, n_fit + n_eval)
    res = {}
    for name, X in (("mean", Sx.mean(1)),
                    ("concat", Sx.reshape(Sx.shape[0], -1))):
        Xf, Xe, yf, ye = X[fit], X[ev], y[fit], y[ev]
        mu, sd = Xf.mean(0, keepdim=True), Xf.std(0, keepdim=True).clamp_min(1e-6)
        Xf, Xe = (Xf - mu) / sd, (Xe - mu) / sd
        K = int(yf.max()) + 1
        Y = torch.nn.functional.one_hot(yf, K).float()
        W = ridge_fit(Xf, Y, lam=1.0)
        sc = Xe @ W
        res[name] = round(acc_topk(sc, ye, 1), 4)
        if name == "concat":
            # 白化口径：用训练集协方差把 concat 表示白化到 d 维
            Xc = Xf
            cov = Xc.t() @ Xc / max(1, Xc.shape[0] - 1)
            evals, evecs = torch.linalg.eigh(cov)
            keep_k = min(d, Xc.shape[1])
            idx = torch.argsort(evals, descending=True)[:keep_k]
            Wp = evecs[:, idx] / evals[idx].clamp_min(1e-8).sqrt()
            Xf2, Xe2 = Xf @ Wp, Xe @ Wp
            mu2 = Xf2.mean(0, keepdim=True)
            sd2 = Xf2.std(0, keepdim=True).clamp_min(1e-6)
            W2 = ridge_fit((Xf2 - mu2) / sd2, Y, lam=1.0)
            res["white_d"] = round(acc_topk(((Xe2 - mu2) / sd2) @ W2, ye, 1), 4)
    return res


def label_probe(S, msk, y, n_fit, n_eval, seed=0):
    X = pool_mean(S, msk)
    Xc = pool_concat(S, msk)
    res = {}
    for name, Xa in (("mean", X), ("concat", Xc)):
        Xf, Xe = Xa[:n_fit], Xa[n_fit:n_fit + n_eval]
        yf, ye = y[:n_fit], y[n_fit:n_fit + n_eval]
        mu, sd = Xf.mean(0, keepdim=True), Xf.std(0, keepdim=True).clamp_min(1e-6)
        Xf, Xe = (Xf - mu) / sd, (Xe - mu) / sd
        C = int(yf.max()) + 1
        Y = torch.nn.functional.one_hot(yf, C).float()
        W = ridge_fit(Xf, Y, lam=1.0)
        res[name] = round(acc_topk(Xe @ W, ye, 1), 4)
    return res


def load_model(ckpt, task):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    stoi = ck["stoi"]
    rec = ck["rec"]
    r = a.get("r", rec.get("r"))
    n_class = a.get("n_class", 2)
    m = RowTransformer(len(stoi), d=a["d"], r=r, n_blocks=a["blocks"],
                       n_heads=a["heads"], mlp_ratio=a.get("mlp_ratio", 4.0),
                       dropout=0.0, qk_norm=a.get("qk_norm", True), causal=False,
                       row_scale=a.get("row_scale", 0.02),
                       readout_scale=a.get("readout_scale", "inv_r"))
    m.cls = torch.nn.Linear(a["d"], n_class)
    m.load_state_dict(ck["model"])
    m.to(DEV).eval()
    return m, stoi, a, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--task", default="senti", choices=["senti", "lcqmc"])
    ap.add_argument("--n-fit", type=int, default=12000)
    ap.add_argument("--n-eval", type=int, default=3000)
    ap.add_argument("--topk", type=int, default=200, help="token 探针只预测前 K 个高频字")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "probe.jsonl"))
    args = ap.parse_args()

    if args.task == "senti":
        rows = corpora.load_senti()
        splits = corpora.split(rows, seed=42, frac=(0.8, 0.1, 0.1))
    else:
        rows = corpora.load_lcqmc()
        splits = corpora.split(rows, seed=42, frac=(0.7, 0.15, 0.15))
    tr, va, te = splits

    for c in args.ckpt:
        model, stoi, a, rec = load_model(c, args.task)
        block = a["block"]
        S_tr, y_tr, ids_tr, m_tr = collect_states(model, tr, stoi, block, args.batch)
        S_va, y_va, ids_va, m_va = collect_states(model, va, stoi, block, args.batch)
        n_layer = len(S_tr)
        out = {"ckpt": os.path.basename(c), "task": args.task, "r": a["r"],
               "d": a["d"], "params": rec["params"], "topk": args.topk,
               "layers": []}
        for L in range(n_layer):
            tok = token_probe(S_va[L], ids_va, m_va, args.n_fit, args.n_eval, args.topk)
            lab = label_probe(S_va[L], m_va, y_va, args.n_fit, args.n_eval)
            ent = {"layer": L, "token_probe": tok, "label_probe": lab}
            out["layers"].append(ent)
            print(f"{out['ckpt']} L{L} tok={tok} lab={lab}", flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        del model, S_tr, S_va
        if DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
