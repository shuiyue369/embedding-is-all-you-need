"""
ORBIT 玩具原型：验证 H5 的核心算子（Möbius / Siegel / 辛群）能否训练。
CPU-only, 小规模, 目的不是刷点，而是确认：
  1) 分式线性 scan 的前向/反向可跑；
  2) 三个模型在同一合成任务上可比较；
  3) 数值不炸。

用法:
  python orbit_toy.py --task flipflop --steps 300
  python orbit_toy.py --task all --steps 300
"""
import argparse, math, time, json
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
DEV = "cpu"


# ---------------- 合成任务 ----------------
def make_batch(task, B, T, vocab, gen):
    if task == "flipflop":
        # 0=write0, 1=write1, 2=ignore, 3=read
        x = torch.randint(0, 4, (B, T), generator=gen)
        y = torch.full((B, T), -100, dtype=torch.long)
        last = torch.zeros(B, dtype=torch.long)
        for t in range(T):
            xt = x[:, t]
            last = torch.where(xt == 0, torch.zeros_like(last),
                               torch.where(xt == 1, torch.ones_like(last), last))
            y[:, t] = torch.where(xt == 3, last, torch.full_like(last, -100))
        return x, y
    if task == "parity":
        x = torch.randint(0, 2, (B, T), generator=gen)
        y = torch.cumsum(x, dim=1) % 2
        return x, y
    if task == "dyck":
        # 随机合法括号串，词表: 0='(', 1=')', 2=EOS
        x = torch.zeros(B, T, dtype=torch.long)
        for b in range(B):
            depth, seq = 0, []
            for t in range(T):
                if depth == 0:
                    seq.append(0); depth = 1
                elif depth >= 4 or torch.rand((), generator=gen).item() < 0.45:
                    seq.append(1); depth -= 1
                else:
                    seq.append(0); depth += 1
            x[b] = torch.tensor(seq)
        y = torch.zeros_like(x)
        y[:, :-1] = x[:, 1:]
        y[:, -1] = 2
        return x, y
    raise ValueError(task)


# ---------------- 基线 1: 微型 Transformer ----------------
class TinyTransformer(nn.Module):
    def __init__(self, vocab, d=48, heads=4, layers=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(64, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x) + self.pos(torch.arange(T, device=x.device))[None]
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        h = self.blocks(h, mask=mask)
        return self.head(self.ln(h))


# ---------------- 基线 2: 线性 scan ----------------
class LinearScan(nn.Module):
    def __init__(self, vocab, r=8, d=32):
        super().__init__()
        self.r = r
        self.emb = nn.Embedding(vocab, d)
        self.to_a = nn.Linear(d, 1)
        self.to_b = nn.Linear(d, 1)
        self.to_k = nn.Linear(d, r)
        self.read = nn.Sequential(nn.Linear(r * r + 2, d), nn.GELU(), nn.Linear(d, vocab))

    def forward(self, x):
        B, T = x.shape
        h = self.emb(x)
        a = torch.sigmoid(self.to_a(h))            # B,T,1
        b = self.to_b(h)                            # B,T,1
        k = self.to_k(h)                            # B,T,r
        S = torch.zeros(B, self.r, self.r)
        outs = []
        for t in range(T):
            at = a[:, t].unsqueeze(-1)             # B,1,1
            bt = b[:, t].unsqueeze(-1)             # B,1,1
            kt = k[:, t].unsqueeze(1)              # B,1,r
            S = at * S + bt * kt
            feats = torch.cat([S.flatten(1), a[:, t], b[:, t]], dim=-1)
            outs.append(self.read(feats))
        return torch.stack(outs, dim=1)


# ---------------- H5: ORBIT (Möbius / Siegel) ----------------
class OrbitScan(nn.Module):
    """
    状态 Z = X + iY (r x r, 复数), Y>0.
    每个 token: M_t = Cayley(tau * sum_k alpha_k H_k) in Sp(2r)
    更新: Z_t = (A Z + B) (C Z + D)^{-1}
    读出: [Re Z, Im Z, logdet(Y), tr(Y)] -> MLP
    """

    def __init__(self, vocab, r=4, K=6, d=32, tau=0.1):
        super().__init__()
        self.r, self.K, self.tau = r, K, tau
        dr = 2 * r
        # 共享辛生成元: H = [[A, B],[C, -A^T]], B=B^T, C=C^T
        self.A = nn.Parameter(torch.randn(K, r, r) * 0.1)
        self.Bp = nn.Parameter(torch.randn(K, r, r) * 0.1)
        self.Cp = nn.Parameter(torch.randn(K, r, r) * 0.1)
        self.emb = nn.Embedding(vocab, d)
        self.coef = nn.Linear(d, K)
        self.read = nn.Sequential(
            nn.Linear(2 * r * r + 3, d), nn.GELU(), nn.Linear(d, vocab)
        )
        self.z0 = nn.Parameter(torch.eye(r))  # Y0, 用 X0=0, Y0=I 附近
        self.register_buffer("eye2", torch.eye(dr))

    def generators(self):
        A, B, C = self.A, self.Bp, self.Cp
        Bs = 0.5 * (B + B.transpose(-1, -2))
        Cs = 0.5 * (C + C.transpose(-1, -2))
        top = torch.cat([A, Bs], dim=-1)
        bot = torch.cat([Cs, -A.transpose(-1, -2)], dim=-1)
        return torch.cat([top, bot], dim=-2)       # K,2r,2r

    def forward(self, x):
        B, T = x.shape
        r = self.r
        H = self.generators()                      # K,2r,2r
        alpha = torch.tanh(self.coef(self.emb(x))) * 0.5   # B,T,K
        S = self.tau * torch.einsum("btk,kij->btij", alpha, H)  # B,T,2r,2r
        I = self.eye2
        M = torch.linalg.solve(I - 0.5 * S, I + 0.5 * S)       # B,T,2r,2r
        # 前缀积
        P = torch.eye(2 * r).expand(B, 2 * r, 2 * r).contiguous()
        z0 = torch.complex(torch.zeros(B, r, r), self.z0[None].expand(B, r, r))
        outs = []
        for t in range(T):
            P = M[:, t] @ P
            A, Bb = P[:, :r, :r], P[:, :r, r:]
            C, D = P[:, r:, :r], P[:, r:, r:]
            den = C.to(torch.complex64) @ z0 + D.to(torch.complex64)
            num = A.to(torch.complex64) @ z0 + Bb.to(torch.complex64)
            den = den + 1e-4 * torch.eye(r, dtype=torch.complex64)  # jitter
            Z = num @ torch.linalg.inv(den)
            Xr, Zi = Z.real, Z.imag
            Y = 0.5 * (Zi + Zi.transpose(-1, -2))
            logdetY = torch.linalg.slogdet(Y + 1e-3 * torch.eye(r))[1]
            trY = Y.diagonal(dim1=-2, dim2=-1).sum(-1)
            feats = torch.cat(
                [Xr.flatten(1), Zi.flatten(1), logdetY[:, None], trY[:, None],
                 torch.linalg.matrix_norm(Z, dim=(-2, -1))[:, None]], dim=-1)
            outs.append(self.read(feats))
        return torch.stack(outs, dim=1)


# ---------------- 训练 ----------------
def count(m):
    return sum(p.numel() for p in m.parameters())


def run_one(task, model_name, steps, B=32, T=32, lr=3e-3, seed=0, quiet=False):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    vocab = 4 if task == "flipflop" else (2 if task == "parity" else 3)
    if model_name == "transformer":
        model = TinyTransformer(vocab)
    elif model_name == "linear":
        model = LinearScan(vocab, r=8, d=48)
    elif model_name == "orbit":
        model = OrbitScan(vocab, r=4, K=6, d=48)
    else:
        raise ValueError(model_name)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.time()
    for step in range(steps):
        x, y = make_batch(task, B, T, vocab, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vocab), y.reshape(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not quiet and (step + 1) % max(1, steps // 3) == 0:
            with torch.no_grad():
                xv, yv = make_batch(task, 128, T, vocab, gen)
                pred = model(xv).argmax(-1)
                mask = yv != -100
                acc = (pred[mask] == yv[mask]).float().mean().item()
            print(f"  [{task}/{model_name}] step {step+1:4d} loss {loss.item():.4f} acc {acc:.3f}")
    with torch.no_grad():
        xv, yv = make_batch(task, 256, T, vocab, gen)
        pred = model(xv).argmax(-1)
        mask = yv != -100
        acc = (pred[mask] == yv[mask]).float().mean().item()
    return acc, count(model), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="flipflop")
    ap.add_argument("--model", default="all")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    tasks = ["flipflop", "parity", "dyck"] if args.task == "all" else [args.task]
    models = ["transformer", "linear", "orbit"] if args.model == "all" else [args.model]
    rows = []
    for task in tasks:
        for m in models:
            print(f"=== {task} / {m} ===")
            acc, n, dt = run_one(task, m, args.steps)
            print(f"  -> acc {acc:.3f}  params {n}  time {dt:.1f}s")
            rows.append({"task": task, "model": m, "acc": acc, "params": n, "sec": round(dt, 1)})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
