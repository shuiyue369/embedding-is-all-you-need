# -*- coding: utf-8 -*-
"""最终探针：冻结模型 + 闭式岭回归线性探针。

指标：
  token 保留   —— 用某层表示线性预测"这个位置原来是哪个字"
                   口径① mean   ：先对 r 行取平均 → d 维（与分类头看到的表示一致）
                   口径② concat ：r×d 直接摊平（上一轮的"信息上限"口径，维数随 r 变）
                   口径③ white  ：concat 再做白化 → d 维（消除"维数越多探针越强"的混淆）
  label 提取   —— 用某层池化表示线性预测整句标签
探针一律**在训练集上拟合、验证集上评估**（上一轮用 val 拟合 val 选点，有选择泄漏）。
"""
import argparse
import json
import os
import sys
import warnings

import torch

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel_pg import RowClassifierPG  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def ridge(X, Y, lam=1.0):
    d = X.shape[1]
    A = X.t() @ X + lam * torch.eye(d, device=X.device, dtype=X.dtype)
    return torch.linalg.solve(A, X.t() @ Y)


def top1(sc, y):
    return (sc.argmax(-1) == y).float().mean().item()


@torch.no_grad()
def collect(model, rows, stoi, block, batch):
    """返回：逐层逐位置表示 [(N,T,r,d)]、标签、输入 id、mask"""
    model.eval()
    states, ys, ids_, msks = None, [], [], []
    for x, m, y in corpora.make_cls_batches(rows, stoi, block, batch, shuffle=False):
        x, m = x.to(DEV), m.to(DEV)
        _, _, per_row = model(x, m, return_states=True)
        st = model.backbone.forward_rows(x)
        cur = [z.float().cpu() for z in st]        # 每层 (B,T,r,d)
        if states is None:
            states = [[] for _ in cur]
        for i, s in enumerate(cur):
            states[i].append(s)
        ys.append(y)
        ids_.append(x.cpu())
        msks.append(m.cpu())
    return ([torch.cat(z, 0) for z in states], torch.cat(ys),
            torch.cat(ids_), torch.cat(msks))


def token_probe(ids, n_fit, n_eval, topk, seed=0):
    N, T = ids.shape
    g = torch.Generator().manual_seed(seed)
    ri = torch.randint(0, N, (n_fit + n_eval,), generator=g)
    pi = torch.randint(0, T, (n_fit + n_eval,), generator=g)
    y = ids[ri, pi]
    keep = y < topk
    return ri[keep], pi[keep], y[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--task", default="senti", choices=["senti", "lcqmc"])
    ap.add_argument("--n-fit", type=int, default=6000)
    ap.add_argument("--n-eval", type=int, default=1500)
    ap.add_argument("--topk", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "probe_final.jsonl"))
    args = ap.parse_args()

    if args.task == "senti":
        splits = corpora.split(corpora.load_senti(), seed=42, frac=(0.8, 0.1, 0.1))
    else:
        splits = corpora.split(corpora.load_lcqmc(), seed=42, frac=(0.7, 0.15, 0.15))
    tr, va, te = splits

    for c in args.ckpt:
        ck = torch.load(c, map_location="cpu", weights_only=False)
        a = ck["args"]
        stoi = ck["stoi"]
        model = RowClassifierPG(len(stoi), d=a["d"], r=a["r"], n_class=a["n_class"],
                                per_row_gain=a["per_row_gain"],
                                n_blocks=a["blocks"], n_heads=a["heads"],
                                mlp_ratio=a["mlp_ratio"], dropout=0.0,
                                qk_norm=a["qk_norm"],
                                readout_scale=a["readout_scale"]).to(DEV)
        model.load_state_dict(ck["model"])
        model.eval()
        S_tr, y_tr, ids_tr, m_tr = collect(model, tr, stoi, a["block"], args.batch)
        S_va, y_va, ids_va, m_va = collect(model, va, stoi, a["block"], args.batch)
        # 批生成器会丢掉最后一个不满批的数据，这里把标签也裁到同样长度，保证对齐
        y_tr, m_tr = y_tr[:S_tr[0].shape[0]], m_tr[:S_tr[0].shape[0]]
        y_va, m_va = y_va[:S_va[0].shape[0]], m_va[:S_va[0].shape[0]]
        print(f"DBG collect: S_tr0={tuple(S_tr[0].shape)} y_tr={tuple(y_tr.shape)} "
              f"m_tr={tuple(m_tr.shape)} | S_va0={tuple(S_va[0].shape)} "
              f"y_va={tuple(y_va.shape)} m_va={tuple(m_va.shape)}", flush=True)
        ri, pi, ytok = token_probe(ids_va, args.n_fit, args.n_eval, args.topk)
        # 只保留高频字，并把切分点固定为实际可用的样本数，
        # 避免"过滤后 fit 集大小与标签不一致"的错位。
        n_fit = min(args.n_fit, max(1, len(ytok) - 1))
        ri_f, pi_f = ri[:n_fit], pi[:n_fit]
        ri_e, pi_e = ri[n_fit:], pi[n_fit:]
        ytok_f, ytok_e = ytok[:n_fit], ytok[n_fit:]
        out = {"ckpt": os.path.basename(c), "task": args.task, "r": a["r"],
               "per_row_gain": a["per_row_gain"], "params": ck["rec"]["params"],
               "n_fit": int(n_fit), "n_eval": int(len(ytok_e)),
               "layers": []}
        K = int(ytok.max()) + 1
        Yf = torch.nn.functional.one_hot(ytok_f, K).float()
        Ye = ytok_e
        ylab_tr, ylab_va = y_tr, y_va
        Cl = int(torch.max(ylab_tr).item()) + 1
        Yl_tr = torch.nn.functional.one_hot(ylab_tr, Cl).float()
        Ye_l = ylab_va
        for L in range(len(S_va)):
            Sv = S_va[L]                              # (N,T,r,d)
            St = S_tr[L]
            ent = {}
            # ---- token 保留（逐位置读数，避免整句池化的位置泄漏）----
            for name in ("mean", "concat"):
                def flat(S, idx_r, idx_p):
                    z = S[idx_r, idx_p]                   # (M,r,d)
                    return z.mean(1) if name == "mean" else z.reshape(len(idx_r), -1)
                Xf = flat(St, ri_f, pi_f)
                Xe = flat(Sv, ri_e, pi_e)
                mu, sd = Xf.mean(0, keepdim=True), Xf.std(0, keepdim=True).clamp_min(1e-6)
                W = ridge((Xf - mu) / sd, Yf)
                ent[f"tok_{name}"] = round(top1(((Xe - mu) / sd) @ W, Ye), 4)
                if name == "concat":
                    cov = ((Xf - mu) / sd).t() @ ((Xf - mu) / sd) / max(1, Xf.shape[0] - 1)
                    ev, evec = torch.linalg.eigh(cov)
                    idx = torch.argsort(ev, descending=True)[:a["d"]]
                    Wp = evec[:, idx] / ev[idx].clamp_min(1e-8).sqrt()
                    Zf, Ze = ((Xf - mu) / sd) @ Wp, ((Xe - mu) / sd) @ Wp
                    mu2, sd2 = Zf.mean(0, keepdim=True), Zf.std(0, keepdim=True).clamp_min(1e-6)
                    W2 = ridge((Zf - mu2) / sd2, Yf)
                    ent["tok_white_d"] = round(top1(((Ze - mu2) / sd2) @ W2, Ye), 4)
            # ---- label 提取（池化表示）----
            def pooled_mean(S, msk):
                mm = msk[:, :, None, None].to(S.dtype)
                z = (S * mm).sum(1) / mm.sum(1).clamp_min(1.0)        # (N,r,d)
                return z.mean(1)                                       # (N,d)

            def pooled_concat(S, msk):
                mm = msk[:, :, None, None].to(S.dtype)
                z = (S * mm).sum(1) / mm.sum(1).clamp_min(1.0)        # (N,r,d)
                n = z.shape[0]
                return z.reshape(n, -1)                                # (N,r*d)

            for name, fn in (("mean", pooled_mean), ("concat", pooled_concat)):
                Xf, Xe = fn(St, m_tr), fn(Sv, m_va)
                mu, sd = Xf.mean(0, keepdim=True), Xf.std(0, keepdim=True).clamp_min(1e-6)
                W = ridge((Xf - mu) / sd, Yl_tr)
                ent[f"lab_{name}"] = round(top1(((Xe - mu) / sd) @ W, Ye_l), 4)
            out["layers"].append(ent)
            print(f"{out['ckpt']} L{L} " + json.dumps(ent), flush=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        del model, S_tr, S_va
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
