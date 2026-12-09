"""
R10：一位地址寄存器 last_slot。只打 hard k=2,w=0（1000 步，同 seed）。

    q_t      = softmax(p_q(h_t) + g_t · γ · last_slot_{t-1})      g_t = σ(p_g(h_t)), γ 可学
    W        ← (I − β q qᵀ) W + β q fᵀ                            (单址)
    W_r/W_f  ← 各自同一 q 写两个半区                                (双址)
    last_slot ← q_t                                               (每个 token 都更新)

三档（逐层加一件）:
  A dual_no_reg : role/filler 双址，无寄存器          (= R9 baseline)
  B single_reg  : 单址 + 寄存器
  C dual_reg    : 双址 + 寄存器（决定性一档）

判据: 任一档 ans > 0.8 → 矩阵+一位寄存器能绑定; 三档都 < 0.6 → 外积写彻底判死。

用法: python cleft_addr.py      # CPU ~1 分钟
输出: cleft_addr_results.json
"""
import json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleft_bind import (N_ENT, N_ATTR, N_SLOT, R, D, VOCAB, ANS_DIM,
                        ENT0, ATTR0, PAD, OP_BIND, OP_QW, OP_QA)

H = R // 2
EPS = 1e-3


# ---------------- 任务（与 R8/R9 逐字一致） ----------------
def gen_pair(rng):
    E = rng.sample(range(N_ENT), 2)
    A = [rng.randrange(N_ATTR), rng.randrange(N_ATTR)]
    if A[0] == A[1]:
        A[1] = (A[1] + 1) % N_ATTR
    qtype = rng.random() < 0.5
    qi = rng.randrange(2)
    order = [0, 1] if rng.random() < 0.5 else [1, 0]

    def build(A_):
        toks = []
        for i in order:
            toks += [OP_BIND, ENT0 + E[i], ATTR0 + A_[i]]
        if qtype:
            toks += [OP_QW, ENT0 + E[qi]]; ans = A_[qi]
        else:
            toks += [OP_QA, ATTR0 + A_[qi]]; ans = N_ATTR + E[qi]
        return {"toks": toks, "ans": ans, "qt": 0 if qtype else 1}

    return build(A), build([A[1], A[0]])


def make_sets(seed, n):
    rng = random.Random(seed)
    b, t = [], []
    for _ in range(n):
        x, y = gen_pair(rng); b.append(x); t.append(y)
    return b, t


def collate(exs, perm=None):
    T = max(len(e["toks"]) for e in exs)
    x = torch.full((len(exs), T), PAD, dtype=torch.long)
    lens, ans, qt = [], [], []
    for i, e in enumerate(exs):
        t = list(e["toks"])
        if perm is not None:
            t = [ENT0 + perm[v - ENT0] if ENT0 <= v < ENT0 + N_ENT else v for v in t]
        x[i, :len(t)] = torch.tensor(t)
        lens.append(len(t))
        a = e["ans"]
        if perm is not None and e["qt"] == 1:
            a = N_ATTR + perm[a - N_ATTR]
        ans.append(a); qt.append(e["qt"])
    return x, torch.tensor(lens), torch.tensor(ans), torch.tensor(qt)


# ---------------- 模型 ----------------
class AddrLoom(nn.Module):
    def __init__(self, dual=True, reg=False):
        super().__init__()
        torch.manual_seed(0)
        self.dual, self.reg = dual, reg
        W = H if dual else R
        self.emb = nn.Embedding(VOCAB, D)
        self.pq = nn.Linear(D, N_SLOT)
        self.pf = nn.Linear(D, 2 * W) if dual else nn.Linear(D, W)
        self.pb = nn.Linear(D, 2) if dual else nn.Linear(D, 1)
        self.pg = nn.Linear(D, 1)                      # 寄存器门
        self.pqr = nn.Linear(D, W); self.pqf = nn.Linear(D, W if dual else W)
        for m in (self.pq, self.pf, self.pqr, self.pqf):
            nn.init.normal_(m.weight, 0, 0.02); nn.init.zeros_(m.bias)
        nn.init.normal_(self.emb.weight, 0, 0.02)
        nn.init.constant_(self.pb.bias, -1.0)          # β≈0.27
        nn.init.constant_(self.pg.bias, -1.0)          # 初始门多半关着
        self.gamma = nn.Parameter(torch.tensor(1.0))
        self.trunk = nn.Sequential(nn.Linear(R, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.h_ans = nn.Linear(64, ANS_DIM)
        self.h_type = nn.Linear(64, 2)
        self.register_buffer("eye", torch.eye(N_SLOT))
        self._cond = 0.0

    def forward(self, x, lens):
        B, T = x.shape
        h = self.emb(x)
        q0 = self.pq(h)
        ff = self.pf(h)
        bb = torch.sigmoid(self.pb(h))
        gg = torch.sigmoid(self.pg(h))[:, :, 0]          # B,T
        Wd = H if self.dual else R
        Wm = torch.zeros(B, N_SLOT, Wd)                  # 单址用整块；双址用 Wr,Wf
        Wr = torch.zeros(B, N_SLOT, H); Wf = torch.zeros(B, N_SLOT, H)
        last = torch.zeros(B, N_SLOT)
        for t in range(T):
            base = q0[:, t]
            if self.reg:
                base = base + (gg[:, t] * self.gamma).unsqueeze(-1) * last
            q = F.softmax(base, -1)
            qq = torch.einsum("bi,bj->bij", q, q)
            if self.dual:
                f1, f2 = ff[:, t, :H], ff[:, t, H:]
                br, bf = bb[:, t, 0].unsqueeze(-1).unsqueeze(-1), bb[:, t, 1].unsqueeze(-1).unsqueeze(-1)
                Wr = torch.einsum("bij,bjr->bir", self.eye - br * qq, Wr) \
                    + br * torch.einsum("bi,bj->bij", q, f1)
                Wf = torch.einsum("bij,bjr->bir", self.eye - bf * qq, Wf) \
                    + bf * torch.einsum("bi,bj->bij", q, f2)
            else:
                b = bb[:, t, 0].unsqueeze(-1).unsqueeze(-1)
                Wm = torch.einsum("bij,bjr->bir", self.eye - b * qq, Wm) \
                    + b * torch.einsum("bi,bj->bij", q, ff[:, t])
            last = q

        z = torch.arange(B)
        hl = h[z, (lens - 1).clamp(min=0)]
        if self.dual:
            qr, qf = self.pqr(hl), self.pqf(hl)
            a_r = F.softmax(torch.einsum("bnr,br->bn", Wr, qr) / math.sqrt(H), -1)
            a_f = F.softmax(torch.einsum("bnr,br->bn", Wf, qf) / math.sqrt(H), -1)
            o = torch.cat([torch.einsum("bn,bnr->br", a_r, Wf),     # 按 role 选槽取 filler
                           torch.einsum("bn,bnr->br", a_f, Wr)], -1)  # 按 filler 选槽取 role
            M = Wr
        else:
            qr = self.pqr(hl)
            a = F.softmax(torch.einsum("bnr,br->bn", Wm, qr) / math.sqrt(R), -1)
            o = torch.einsum("bn,bnr->br", a, Wm)
            M = Wm
        hh = self.trunk(o)
        with torch.no_grad():
            ev = torch.linalg.eigvalsh(torch.einsum("bnr,bnr->bn", M, M).diag_embed()
                                       + EPS * torch.eye(N_SLOT))
            self._cond = float((ev[:, -1] / ev[:, 0].clamp_min(1e-12)).max())
        return self.h_ans(hh), self.h_type(hh)


# ---------------- 训练 / 评估 ----------------
def train(model, base, steps=1000, B=64, seed=0, lr=3e-3):
    rng = random.Random(seed + 11)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    nan = False
    for _ in range(steps):
        exs = [base[rng.randrange(len(base))] for _ in range(B)]
        x, lens, a, qt = collate(exs)
        lg, lt = model(x, lens)
        loss = F.cross_entropy(lg, a) + 0.1 * F.cross_entropy(lt, qt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not math.isfinite(float(loss)):
            nan = True; break
    return nan


@torch.no_grad()
def evaluate(model, exs, twin):
    model.eval()
    perm = [3, 7, 0, 5, 1, 6, 2, 4]
    out = {}
    for tag, E, pm in (("base", exs, None), ("twin", twin, None), ("rename", exs, perm)):
        x, lens, a, qt = collate(E, pm)
        lg, lt = model(x, lens)
        m = torch.full_like(lg, -1e4)
        m[qt == 0, :N_ATTR] = lg[qt == 0, :N_ATTR]
        m[qt == 1, N_ATTR:] = lg[qt == 1, N_ATTR:]
        r = m.argmax(-1) == a
        out[tag] = r
        if tag == "base":
            out["what"] = float(r[qt == 0].float().mean())
            out["which"] = float(r[qt == 1].float().mean())
            out["type_acc"] = float((lt.argmax(-1) == qt).float().mean())
    return {"ans_acc": round(float(out["base"].float().mean()), 4),
            "what_acc": round(out["what"], 4),
            "which_acc": round(out["which"], 4),
            "twin_acc": round(float(out["twin"].float().mean()), 4),
            "pair_acc": round(float((out["base"] & out["twin"]).float().mean()), 4),
            "rename_acc": round(float(out["rename"].float().mean()), 4),
            "type_acc": round(out["type_acc"], 4)}


def main():
    STEPS = int(os.environ.get("AD_STEPS", 1000))
    N_te = int(os.environ.get("AD_NTEST", 512))
    base, _ = make_sets(1000, 4096)
    te, te_twin = make_sets(2000, N_te)
    res = {"meta": {"model": "LOOM-5 + address register", "task": "hard k=2,w=0",
                    "steps": STEPS, "seed": 0, "gamma_init": 1.0,
                    "chance": round(0.5 / N_ATTR + 0.5 / N_ENT, 4),
                    "trivial_set_shortcut": 0.5,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, "arms": {}}
    for name, kw in (("A_dual_no_reg", dict(dual=True, reg=False)),
                     ("B_single_reg", dict(dual=False, reg=True)),
                     ("C_dual_reg", dict(dual=True, reg=True))):
        model = AddrLoom(**kw)
        t0 = time.time()
        nan = train(model, base, steps=STEPS)
        m = evaluate(model, te, te_twin)
        m.update({"params": sum(p.numel() for p in model.parameters()),
                  "gamma": round(float(model.gamma), 3), "nan": bool(nan),
                  "max_cond": round(min(model._cond, 1e12), 1),
                  "sec": round(time.time() - t0, 1)})
        res["arms"][name] = m
        print(f"=== {name}: {json.dumps(m, ensure_ascii=False)}", flush=True)
    best = max(v["ans_acc"] for v in res["arms"].values())
    res["verdict"] = {"best": best,
                      "matrix_plus_one_bit_binds": best > 0.8,
                      "outer_product_route_dead": best < 0.6,
                      "reg_gain_on_dual": round(res["arms"]["C_dual_reg"]["ans_acc"]
                                                - res["arms"]["A_dual_no_reg"]["ans_acc"], 4)}
    with open("cleft_addr_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("-> cleft_addr_results.json")


if __name__ == "__main__":
    main()
