"""
LOOM-0 玩具原型：精度 Λ / 信息 η / 绑定 W + 双线性读出。

与 orbit_toy.py 共用 make_batch / 数据流 / 训练协议（不改动 orbit_toy.py），
因此结果可直接与 results_250.json 的三基线对比。

核心方程（每 token）:
  Λ_t = γ Λ + k k^T                      # 精度（key 二阶矩）
  η_t = γ η + k v^T                      # 信息（fast-weight KV）
  W_t = (I - β q q^T) W + β q f^T        # 绑定（槽位行，q∈Δ^n 选槽）
  f   = tanh(Wf h + η k / sqrt(r))       # 写入即"读-改-写"（eta 通道）
  a   = softmax( W Λ^{-1} W^T q / sqrt(r) )
  o   = a^T W   -> Linear(r, vocab)

关于 W 的形状：读出 a=softmax(WΛ^{-1}W^Tq/√r), o=a^T W 要求 W ∈ R^{n×r}（行=槽），
所以写入必须是左乘 (I-βqq^T)W；题面写的 W(I-βqq^T)+βfq^T 是它的转置写法
（当 n=r 时两者数值不同但同构）。本实现取左乘版，因为它是与读出唯一自洽的形式。

用法:
  python loom0_toy.py                       # 全量：3 任务 × 7 配置 + 400 步
  python loom0_toy.py --steps 20 --configs loom0 --tasks flipflop   # 冒烟
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from orbit_toy import make_batch          # 复用同一合成任务生成器

VOCAB = {"flipflop": 4, "parity": 2, "dyck": 3}


class Loom0(nn.Module):
    def __init__(self, vocab, n=8, r=8, d=48, use_eta=True, use_whiten=True,
                 closed_loop=False, fixed_beta=None, logdet=0.0, eps=1e-3):
        super().__init__()
        self.n, self.r, self.eps, self.logdet = n, r, eps, logdet
        self.use_eta, self.use_whiten = use_eta, use_whiten
        self.closed_loop, self.fixed_beta = closed_loop, fixed_beta

        self.emb = nn.Embedding(vocab, d)
        self.pq = nn.Linear(d, n)          # 槽位选择 q
        self.pk = nn.Linear(d, r)          # key
        self.pv = nn.Linear(d, r)          # value
        self.pf = nn.Linear(d, r)          # 写入内容 f0
        self.pg = nn.Linear(d, 1)          # 精度衰减 γ
        self.pb = nn.Linear(d, 1)          # 写入强度 β
        self.pr = nn.Linear(r, r) if closed_loop else None
        self.head = nn.Linear(r, vocab)

        for m in (self.pq, self.pk, self.pv, self.pf):
            nn.init.normal_(m.weight, 0, 0.02); nn.init.zeros_(m.bias)
        if self.pr is not None:
            nn.init.normal_(self.pr.weight, 0, 0.02); nn.init.zeros_(self.pr.bias)
        nn.init.constant_(self.pg.bias, 2.0)     # γ≈0.88
        nn.init.constant_(self.pb.bias, -1.0)    # β≈0.27
        self.register_buffer("eye_n", torch.eye(n))
        self.register_buffer("eye_r", torch.eye(r))
        self._diag = {"max_cond": 0.0}
        self.keep_hist = False          # 供 loom0_probe.py 抓取逐位置状态
        self._hist = None

    # ---------- 双线性读出 ----------
    def _read(self, W, Lam, qt):
        if self.use_whiten:
            tr = Lam.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(self.eps)
            L = Lam * (self.r / tr)[:, None, None] + self.eps * self.eye_r
            X = torch.linalg.solve(L, W.transpose(-1, -2))     # Λ^{-1} W^T
            S = W @ X                                          # W Λ^{-1} W^T
        else:
            L = Lam
            S = W @ W.transpose(-1, -2)
        sc = (S @ qt.unsqueeze(-1)).squeeze(-1) / math.sqrt(self.r)
        a = F.softmax(sc, dim=-1)
        o = torch.einsum("bn,bnr->br", a, W)
        return a, o, L

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x)
        q = F.softmax(self.pq(h), dim=-1)                      # B,T,n
        k, v, f0 = self.pk(h), self.pv(h), self.pf(h)          # B,T,r
        g = torch.sigmoid(self.pg(h))                          # B,T,1
        beta = torch.sigmoid(self.pb(h))
        if self.fixed_beta is not None:
            beta = torch.full_like(beta, self.fixed_beta)

        Lam = torch.zeros(B, self.r, self.r)
        Eta = torch.zeros(B, self.r, self.r)
        W = torch.zeros(B, self.n, self.r)
        outs, conds = [], []
        hist = ([], [], []) if self.keep_hist else None

        for t in range(T):
            kt, vt, qt = k[:, t], v[:, t], q[:, t]
            bt, gt = beta[:, t, 0], g[:, t, 0]
            ft = f0[:, t]
            if self.use_eta:
                ft = torch.tanh(ft + torch.einsum("bij,bj->bi", Eta, kt) / math.sqrt(self.r))
            if self.closed_loop:                                # 消融：写前先读
                _, o_prev, _ = self._read(W, Lam, qt)
                ft = torch.tanh(ft + self.pr(o_prev))

            Lam = gt[:, None, None] * Lam + torch.einsum("bi,bj->bij", kt, kt)
            Eta = gt[:, None, None] * Eta + torch.einsum("bi,bj->bij", kt, vt)
            qq = torch.einsum("bi,bj->bij", qt, qt)
            A = self.eye_n - bt[:, None, None] * qq
            W = torch.einsum("bij,bjr->bir", A, W) \
                + bt[:, None, None] * torch.einsum("bi,bj->bij", qt, ft)

            a, o, L = self._read(W, Lam, qt)
            outs.append(self.head(o))
            if hist is not None:
                hist[0].append(W); hist[1].append(Lam); hist[2].append(a)
            if t % 8 == 0:
                conds.append(float(torch.linalg.cond(L.detach()).max()))

        out = torch.stack(outs, dim=1)
        if hist is not None:
            self._hist = hist

        out = torch.stack(outs, dim=1)
        self._diag = {"max_cond": max(conds) if conds else 0.0}
        reg = out.new_zeros(())
        if self.logdet > 0:
            reg = self.logdet * torch.linalg.slogdet(L)[1].mean()
        return out, reg


# ---------------- 训练 / 评估（镜像 orbit_toy.run_one 的 RNG 消耗） ----------------
def run_one(task, cfg, steps, B=32, T=32, lr=3e-3, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    vocab = VOCAB[task]
    cfg = dict(cfg)
    name = cfg.pop("_name", "loom0")
    model = Loom0(vocab, **cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    t0 = time.time()
    nan, maxcond, loss_ema = False, 0.0, float("nan")
    for step in range(steps):
        x, y = make_batch(task, B, T, vocab, gen)
        out, reg = model(x)
        loss = F.cross_entropy(out.reshape(-1, vocab), y.reshape(-1),
                               ignore_index=-100) + reg
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        maxcond = max(maxcond, model._diag["max_cond"])
        lv = float(loss.detach())
        loss_ema = lv if math.isnan(loss_ema) else 0.9 * loss_ema + 0.1 * lv
        if not math.isfinite(lv):
            nan = True
            break
        # 与 orbit_toy 完全一致的验证取样次数（保证最终 val batch 落在同一 RNG 位置）
        if (step + 1) % max(1, steps // 3) == 0:
            make_batch(task, 128, T, vocab, gen)

    xv, yv = make_batch(task, 256, T, vocab, gen)
    with torch.no_grad():
        out, _ = model(xv)
    pred = out.argmax(-1)
    mask = yv != -100
    acc = float((pred[mask] == yv[mask]).float().mean())
    return {
        "task": task, "model": name, "acc": round(acc, 4),
        "params": sum(p.numel() for p in model.parameters()),
        "sec": round(time.time() - t0, 1), "nan": nan,
        "max_cond": round(min(maxcond, 1e12), 2),
        "final_loss_ema": round(loss_ema, 4) if not nan else None,
        "cfg": cfg,
    }


CONFIGS = [
    ("loom0",       {}),
    ("no_eta",      {"use_eta": False}),
    ("no_whiten",   {"use_whiten": False}),
    ("no_erase",    {"fixed_beta": 1.0}),
    ("closed_loop", {"closed_loop": True}),
    ("wide16",      {"n": 16, "r": 16}),
    ("logdet",      {"logdet": 0.05}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--out", default="loom0_results.json")
    ap.add_argument("--baseline", default="results_250.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tasks = ["flipflop", "parity", "dyck"] if args.task == "all" else [args.task]
    names = [c[0] for c in CONFIGS] if args.configs == "all" else args.configs.split(",")
    todo = [(n, dict(c)) for n, c in CONFIGS if n in names]

    rows = []
    for steps in ([args.steps, 400] if args.steps == 250 and args.configs == "all" else [args.steps]):
        for task in tasks:
            for name, cfg in todo:
                if steps != args.steps and name != "loom0":
                    continue
                cfg = dict(cfg); cfg["_name"] = name if steps == args.steps else name + "_400"
                print(f"=== {task} / {name} / {steps} steps ===", flush=True)
                r = run_one(task, cfg, steps, seed=args.seed)
                r["steps"] = steps
                print(f"    acc {r['acc']:.3f}  params {r['params']}  "
                      f"cond {r['max_cond']:.1f}  nan {r['nan']}  {r['sec']}s", flush=True)
                rows.append(r)

    base = None
    if os.path.exists(args.baseline):
        with open(args.baseline, encoding="utf-8") as f:
            base = json.load(f)

    out = {
        "meta": {
            "model": "LOOM-0", "n": 8, "r": 8, "d": 48, "B": 32, "T": 32,
            "lr": 3e-3, "wd": 0.01, "seed": args.seed,
            "torch": torch.__version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "note": "W 用左乘 (I-βqq^T)W+βqf^T（与读出唯一自洽）；η 经 f 通道参与写入",
        },
        "runs": rows,
        "baseline_250": base,
        "delta_250": {
            f"{r['task']}/{r['model']}": r["acc"]
            for r in rows if r["steps"] == 250
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out["delta_250"], ensure_ascii=False, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
