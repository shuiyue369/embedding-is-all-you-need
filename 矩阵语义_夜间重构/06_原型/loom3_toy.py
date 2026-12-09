"""
LOOM-3 玩具：在 LOOM-0 上只改两处
  1) 旋转写:  A_t = (I - beta_e q q^T) R(theta_t),  R = BlockDiag(R2(theta_1..theta_{r/2}))
      W_t = A_t W_{t-1} + beta_w q f^T
  2) 泄漏积分器: Lambda_cnt_t = Lambda_cnt_{t-1} + beta_c k k^T   (beta_c||k||^2 ~= 1e-3)
     读出把 tr Lambda_cnt / logdet / 谱熵 拼进 head
其余（q/k/v/f/eta/白化读出/训练协议/seed/RNG 消耗）与 loom0_toy.py 完全一致。

用法: python loom3_toy.py            # 3 任务 x 250 步 -> loom3_results.json
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit_toy import make_batch

VOCAB = {"flipflop": 4, "parity": 2, "dyck": 3}


class Loom3(nn.Module):
    def __init__(self, vocab, n=8, r=8, d=48, eps=1e-3, eps_cnt=1e-6, use_cnt=True):
        super().__init__()
        assert n == r, "旋转写要求 n == r（A=(I-beta qq^T)R 是 n×n）"
        self.n, self.r, self.eps, self.eps_cnt = n, r, eps, eps_cnt
        self.half = r // 2
        self.use_cnt = use_cnt

        self.emb = nn.Embedding(vocab, d)
        self.pq = nn.Linear(d, n)
        self.pk = nn.Linear(d, r)
        self.pv = nn.Linear(d, r)
        self.pf = nn.Linear(d, r)
        self.pg = nn.Linear(d, 1)      # Lambda/Eta 衰减
        self.pbe = nn.Linear(d, 1)     # 擦除门 beta_e
        self.pbw = nn.Linear(d, 1)     # 写入门 beta_w
        self.pth = nn.Linear(d, self.half)   # 旋转角 theta
        self.log_bc = nn.Parameter(torch.tensor(math.log(1e-3)))
        self.head = nn.Linear(r + 3 if use_cnt else r, vocab)

        for m in (self.pq, self.pk, self.pv, self.pf, self.pth):
            nn.init.normal_(m.weight, 0, 0.02); nn.init.zeros_(m.bias)   # theta 初始=0
        nn.init.constant_(self.pg.bias, 2.0)      # gamma≈0.88
        nn.init.constant_(self.pbe.bias, -1.0)    # beta_e≈0.27
        nn.init.constant_(self.pbw.bias, -1.0)    # beta_w≈0.27
        self.register_buffer("eye_n", torch.eye(n))
        self.register_buffer("eye_r", torch.eye(r))
        self._diag = {"max_cond": 0.0}
        self.keep_hist = False
        self._hist = None

    def rot(self, th):                       # th: B,half -> B,r,r
        B, h = th.shape
        c, s = torch.cos(th), torch.sin(th)
        R = torch.zeros(B, 2 * h, 2 * h, dtype=th.dtype, device=th.device)
        i = torch.arange(h)
        R[:, 2 * i, 2 * i] = c
        R[:, 2 * i, 2 * i + 1] = -s
        R[:, 2 * i + 1, 2 * i] = s
        R[:, 2 * i + 1, 2 * i + 1] = c
        return R

    def _read(self, W, Lam, qt):
        tr = Lam.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(self.eps)
        L = Lam * (self.r / tr)[:, None, None] + self.eps * self.eye_r
        X = torch.linalg.solve(L, W.transpose(-1, -2))
        S = W @ X
        sc = (S @ qt.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.r)
        a = F.softmax(sc, dim=-1)
        return a, torch.einsum("bn,bnr->br", a, W), L

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x)
        q = F.softmax(self.pq(h), dim=-1)
        k, v, f0 = self.pk(h), self.pv(h), self.pf(h)
        g = torch.sigmoid(self.pg(h))
        be = torch.sigmoid(self.pbe(h))
        bw = torch.sigmoid(self.pbw(h))
        th = math.pi * torch.tanh(self.pth(h))          # B,T,half
        kmag = k.square().sum(-1, keepdim=True) + 1e-6

        Lam = torch.zeros(B, self.r, self.r)
        Eta = torch.zeros(B, self.r, self.r)
        Cnt = torch.zeros(B, self.r, self.r)
        W = torch.zeros(B, self.n, self.r)
        outs, conds = [], []
        hist = ([], []) if self.keep_hist else None

        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            ft = torch.tanh(f0[:, t] + torch.einsum("bij,bj->bi", Eta, kt)
                            / math.sqrt(self.r))
            Lam = g[:, t].unsqueeze(-1) * Lam + torch.einsum("bi,bj->bij", kt, kt)
            Eta = g[:, t].unsqueeze(-1) * Eta + torch.einsum("bi,bj->bij", kt, vt)

            R = self.rot(th[:, t])                                    # 旋转
            qq = torch.einsum("bi,bj->bij", qt, qt)
            A = (self.eye_n - be[:, t].unsqueeze(-1) * qq) @ R        # 擦除 + 旋转
            W = torch.einsum("bij,bjr->bir", A, W) \
                + bw[:, t].unsqueeze(-1) * torch.einsum("bi,bj->bij", qt, ft)

            bc = (torch.exp(self.log_bc) / kmag[:, t]).squeeze(-1)   # 让 bc*||k||^2=1e-3
            Cnt = Cnt + bc[:, None, None] * torch.einsum("bi,bj->bij", kt, kt)

            a, o, L = self._read(W, Lam, qt)
            if self.use_cnt:
                tr = Cnt.diagonal(dim1=-2, dim2=-1).sum(-1)               # (B,)
                Cp = Cnt + self.eps_cnt * self.eye_r
                ld = torch.linalg.slogdet(Cp)[1]
                ev = torch.linalg.eigvalsh(Cp).clamp_min(1e-12)
                p = ev / ev.sum(-1, keepdim=True)
                ent = -(p * torch.log(p)).sum(-1)
                feat = torch.cat([o, tr[:, None], ld[:, None], ent[:, None]], -1)
            else:
                feat = o
            outs.append(self.head(feat))

            if hist is not None:
                hist[0].append(th[:, t])
                hist[1].append(W.flatten(1).norm(dim=1))
            if t % 8 == 0:
                conds.append(float(torch.linalg.cond(L.detach()).max()))

        out = torch.stack(outs, dim=1)
        if hist is not None:
            self._hist = hist
        self._diag = {"max_cond": max(conds) if conds else 0.0}
        return out


def run_one(task, steps, seed=0, B=32, T=32, lr=3e-3, use_cnt=True):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    vocab = VOCAB[task]
    model = Loom3(vocab, use_cnt=use_cnt)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.time()
    nan, maxcond, loss_ema = False, 0.0, float("nan")
    for step in range(steps):
        x, y = make_batch(task, B, T, vocab, gen)
        out = model(x)
        loss = F.cross_entropy(out.reshape(-1, vocab), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        maxcond = max(maxcond, model._diag["max_cond"])
        lv = float(loss.detach())
        loss_ema = lv if math.isnan(loss_ema) else 0.9 * loss_ema + 0.1 * lv
        if not math.isfinite(lv):
            nan = True; break
        if (step + 1) % max(1, steps // 3) == 0:      # 与 loom0 相同的 RNG 消耗
            make_batch(task, 128, T, vocab, gen)

    xv, yv = make_batch(task, 256, T, vocab, gen)
    with torch.no_grad():
        out = model(xv)
        pred = out.argmax(-1)
        mask = yv != -100
        acc = float((pred[mask] == yv[mask]).float().mean())
        # ---- 诊断：theta 分布 + ||W|| 增长 ----
        model.keep_hist = True
        model(xv)
        ths = torch.stack(model._hist[0], 1)          # B,T,half
        wn = torch.stack(model._hist[1], 1)           # B,T
        model.keep_hist = False
        th_tok = {}
        for w in range(vocab):
            m = xv == w
            if m.any():
                th_tok[str(w)] = [round(float(ths[m].mean()), 3),
                                  round(float(ths[m].std()), 3)]
        block = [round(float(ths[..., i].abs().mean()), 3) for i in range(model.half)]
        wnorm = {int(t): round(float(wn[:, t].mean()), 3)
                 for t in (0, 7, 15, 23, 31)}
        wmax = round(float(wn.max()), 3)

    return {
        "task": task, "model": "loom3", "acc": round(acc, 4),
        "params": sum(p.numel() for p in model.parameters()),
        "sec": round(time.time() - t0, 1), "nan": nan,
        "max_cond": round(min(maxcond, 1e12), 2),
        "final_loss_ema": round(loss_ema, 4) if not nan else None,
        "theta_by_token": th_tok, "theta_abs_by_block": block,
        "theta_abs_mean": round(float(ths.abs().mean()), 3),
        "theta_max": round(float(ths.abs().max()), 3),
        "Wnorm_t": wnorm, "Wnorm_max": wmax,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--out", default="loom3_results.json")
    ap.add_argument("--ablate", default="none", choices=["none", "cnt"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tasks = ["flipflop", "parity", "dyck"] if args.task == "all" else [args.task]
    use_cnt = args.ablate != "cnt"

    rows = []
    for task in tasks:
        print(f"=== {task} / loom3 / {args.steps} / ablate={args.ablate} ===", flush=True)
        r = run_one(task, args.steps, seed=args.seed, use_cnt=use_cnt)
        print(f"    acc {r['acc']:.3f}  params {r['params']}  cond {r['max_cond']:.1f}  "
              f"nan {r['nan']}  th|mean| {r['theta_abs_mean']}  th_max {r['theta_max']}",
              flush=True)
        print(f"    theta/token {r['theta_by_token']}  |W| {r['Wnorm_t']}", flush=True)
        rows.append(r)

    base = None
    if os.path.exists("loom0_results.json"):
        with open("loom0_results.json", encoding="utf-8") as f:
            b = json.load(f)
        base = {(x["task"], x["model"]): x for x in b["runs"] if x["steps"] == 250}
    cmp = {}
    for r in rows:
        b0 = base.get((r["task"], "loom0")) if base else None
        cmp[r["task"]] = {"loom0": b0["acc"] if b0 else None,
                          "loom3": r["acc"],
                          "delta": round(r["acc"] - b0["acc"], 4) if b0 else None}

    out = {"meta": {"model": "LOOM-3", "n": 8, "r": 8, "d": 48, "B": 32, "T": 32,
                    "lr": 3e-3, "seed": args.seed, "steps": args.steps,
                    "torch": torch.__version__,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "note": "只改旋转写 A=(I-b_e qq^T)R 与计数积分器 Lambda_cnt"},
           "runs": rows, "vs_loom0": cmp}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(cmp, ensure_ascii=False, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
