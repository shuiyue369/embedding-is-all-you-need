"""
LOOM-0 状态可解码性探针：区分"读出瓶颈" vs "写入/容量瓶颈"。

做法：用同一 seed/步数训练 LOOM-0，冻结权重，抓取逐位置的
  W_t (n*r)、Λ_t (r*r)、a_t (n)
作为特征，冻住状态只训练一个线性/单隐层分类器。比较
  probe_acc(状态)  vs  model_acc(真实读出)
若 probe >> model，则状态里有信息但读出取不出来（读出瓶颈）；
若 probe ≈ model ≈ 0.5，则信息根本没写进去（写入/容量瓶颈）。
"""
import argparse, json, math
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit_toy import make_batch
from loom0_toy import Loom0, VOCAB


def train(task, steps, cfg, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    vocab = VOCAB[task]
    cfg = dict(cfg); cfg.pop("_name", None)
    model = Loom0(vocab, **cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    for step in range(steps):
        x, y = make_batch(task, 32, 32, vocab, gen)
        out, reg = model(x)
        loss = F.cross_entropy(out.reshape(-1, vocab), y.reshape(-1),
                               ignore_index=-100) + reg
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if (step + 1) % max(1, steps // 3) == 0:
            make_batch(task, 128, 32, vocab, gen)
    return model, gen


@torch.no_grad()
def collect(model, task, gen, nb=6):
    vocab = VOCAB[task]
    model.keep_hist = True; model.eval()
    FW, FL, FA, Y, P = [], [], [], [], []
    for _ in range(nb):
        x, y = make_batch(task, 256, 32, vocab, gen)
        out, _ = model(x)
        h = model._hist
        FW.append(torch.stack(h[0], 1).flatten(2))     # B,T,n*r
        FL.append(torch.stack(h[1], 1).flatten(2))     # B,T,r*r
        FA.append(torch.stack(h[2], 1))                # B,T,n
        Y.append(y); P.append(out.argmax(-1))
    model.keep_hist = False; model.train()
    return ([torch.cat(FW), torch.cat(FL), torch.cat(FA)],
            torch.cat(Y), torch.cat(P))


def probe(X, y, vocab, hidden=0, steps=400, seed=0):
    torch.manual_seed(seed)
    mask = y.reshape(-1) != -100
    Xf = X.reshape(-1, X.shape[-1])[mask]
    yf = y.reshape(-1)[mask]
    n = len(yf)
    if n < 50:
        return None
    perm = torch.randperm(n)
    Xf, yf = Xf[perm], yf[perm]
    k = int(n * 0.7)
    Xtr, ytr, Xva, yva = Xf[:k], yf[:k], Xf[k:], yf[k:]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
    D = X.shape[-1]
    m = nn.Linear(D, vocab) if hidden == 0 else \
        nn.Sequential(nn.Linear(D, hidden), nn.GELU(), nn.Linear(hidden, vocab))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
        idx = torch.randint(0, k, (512,))
        loss = F.cross_entropy(m(Xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((m(Xva).argmax(-1) == yva).float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="parity,flipflop")
    ap.add_argument("--configs", default="loom0,closed_loop")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="loom0_probe.json")
    args = ap.parse_args()

    CFG = {"loom0": {}, "closed_loop": {"closed_loop": True},
           "no_eta": {"use_eta": False}, "wide16": {"n": 16, "r": 16},
           "no_whiten": {"use_whiten": False}, "no_erase": {"fixed_beta": 1.0}}
    rows = []
    for task in args.tasks.split(","):
        for name in args.configs.split(","):
            print(f"=== probe {task}/{name} ===", flush=True)
            model, gen = train(task, args.steps, CFG[name], seed=args.seed)
            (FW, FL, FA), Y, P = collect(model, task, gen)
            mask = Y != -100
            model_acc = float((P[mask] == Y[mask]).float().mean())
            vocab = VOCAB[task]
            r = {
                "task": task, "model": name, "steps": args.steps,
                "model_acc": round(model_acc, 4),
                "probe_W_linear": round(probe(FW, Y, vocab, 0), 4),
                "probe_W_mlp": round(probe(FW, Y, vocab, 64), 4),
                "probe_Lam_linear": round(probe(FL, Y, vocab, 0), 4),
                "probe_a_linear": round(probe(FA, Y, vocab, 0), 4),
                "pos_acc": [round(float((P[:, t][Y[:, t] != -100] ==
                                        Y[:, t][Y[:, t] != -100]).float().mean()), 3)
                            if (Y[:, t] != -100).any() else None for t in range(Y.shape[1])],
            }
            print(json.dumps({k: v for k, v in r.items() if k != "pos_acc"},
                             ensure_ascii=False), flush=True)
            rows.append(r)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
