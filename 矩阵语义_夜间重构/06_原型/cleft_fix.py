"""
CLEFT-FIX：只打 k=2, w=0（hard 版：属性 iid + 语句顺序随机，去掉顺序捷径）。

四档消融（同 seed / 同 1000 步 / 同读出头）:
  A baseline        : 现 LOOM-0（q 只依赖当前 token，单跳读出）
  B +state_ptr      : q_t = softmax(p_q(h_t) + u^T W_{t-1}/√r)
  C +twohop         : 读出 softmax→读→再 softmax→读（两跳，有非线性间隔）
  D +both

指标: ans_acc / WHAT / WHICH / 换名协变 / 配对孪生（属性对调）/ 参数量 / NaN / cond。

用法: python cleft_fix.py        # CPU 2-4 分钟
输出: cleft_fix_results.json
"""
import json, math, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleft_bind import (N_ENT, N_ATTR, N_SLOT, R, D, VOCAB, ANS_DIM,
                        ENT0, ATTR0, PAD, OP_BIND, OP_QW, OP_QA)

EPS = 1e-3


# ---------------- 任务：k=2,w=0 hard，孪生对 ----------------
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
            toks += [OP_QW, ENT0 + E[qi]]
            ans = A_[qi]
        else:
            toks += [OP_QA, ATTR0 + A_[qi]]
            ans = N_ATTR + E[qi]
        return {"toks": toks, "ans": ans, "qt": 0 if qtype else 1}

    return build(A), build([A[1], A[0]])


def make_sets(seed, n):
    rng = random.Random(seed)
    base, twin = [], []
    for _ in range(n):
        a, b = gen_pair(rng)
        base.append(a); twin.append(b)
    return base, twin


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


# ---------------- 变体模型 ----------------
class LoomVar(nn.Module):
    def __init__(self, state_ptr=False, twohop=False, use_whiten=True):
        super().__init__()
        torch.manual_seed(0)                      # 四档共享同一初始化流
        self.state_ptr, self.twohop, self.use_whiten = state_ptr, twohop, use_whiten
        self.emb = nn.Embedding(VOCAB, D)
        self.pq = nn.Linear(D, N_SLOT); self.pk = nn.Linear(D, R)
        self.pv = nn.Linear(D, R);     self.pf = nn.Linear(D, R)
        self.pg = nn.Linear(D, 1);     self.pb = nn.Linear(D, 1)
        for m in (self.pq, self.pk, self.pv, self.pf):
            nn.init.normal_(m.weight, 0, 0.02); nn.init.zeros_(m.bias)
        nn.init.normal_(self.emb.weight, 0, 0.02)
        nn.init.constant_(self.pg.bias, 2.0); nn.init.constant_(self.pb.bias, -1.0)
        self.trunk = nn.Sequential(nn.Linear(R, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.head = nn.Linear(64, ANS_DIM)
        self.u = nn.Parameter(torch.zeros(R))     # 最后建，保证前四档共享参数逐位相同
        self.register_buffer("eye", torch.eye(N_SLOT))
        self._cond = 0.0

    def _read(self, W, Lam, q):
        if self.use_whiten:
            tr = Lam.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(EPS)
            L = Lam * (R / tr)[:, None, None] + EPS * torch.eye(R)
            S = W @ torch.linalg.solve(L, W.transpose(-1, -2))
        else:
            S = W @ W.transpose(-1, -2)
        sc = (S @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(R)
        a = F.softmax(sc, dim=-1)
        return a, torch.einsum("bn,bnr->br", a, W)

    def forward(self, x, lens):
        B, T = x.shape
        h = self.emb(x)
        q0 = F.softmax(self.pq(h), dim=-1)
        k, v, f0 = self.pk(h), self.pv(h), self.pf(h)
        g = torch.sigmoid(self.pg(h))[:, :, 0]
        beta = torch.sigmoid(self.pb(h))[:, :, 0]
        Lam = torch.zeros(B, R, R); Eta = torch.zeros(B, R, R); W = torch.zeros(B, N_SLOT, R)
        outs, conds = [], []
        for t in range(T):
            kt, vt = k[:, t], v[:, t]
            base = self.pq(h[:, t])
            if self.state_ptr:                    # 状态依赖指针（用 W_{t-1}）
                base = base + (W @ self.u) / math.sqrt(R)
            qt = F.softmax(base, dim=-1)
            ft = torch.tanh(f0[:, t] + torch.einsum("bij,bj->bi", Eta, kt) / math.sqrt(R))
            Lam = g[:, t].unsqueeze(-1).unsqueeze(-1) * Lam + torch.einsum("bi,bj->bij", kt, kt)
            Eta = g[:, t].unsqueeze(-1).unsqueeze(-1) * Eta + torch.einsum("bi,bj->bij", kt, vt)
            qq = torch.einsum("bi,bj->bij", qt, qt)
            W = torch.einsum("bij,bjr->bir", self.eye - beta[:, t].unsqueeze(-1).unsqueeze(-1) * qq, W) \
                + beta[:, t].unsqueeze(-1).unsqueeze(-1) * torch.einsum("bi,bj->bij", qt, ft)

            a1, o1 = self._read(W, Lam, qt)
            if self.twohop:                       # 第二跳：用读到的内容再查一次
                if self.use_whiten:
                    tr = Lam.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(EPS)
                    L = Lam * (R / tr)[:, None, None] + EPS * torch.eye(R)
                    z2 = torch.linalg.solve(L, o1.unsqueeze(-1)).squeeze(-1)
                else:
                    z2 = o1
                s2 = torch.einsum("bnr,br->bn", W, z2)
                a2 = F.softmax(s2 / math.sqrt(R), dim=-1)
                o = o1 + torch.einsum("bn,bnr->br", a2, W)
            else:
                o = o1
            outs.append(o)
            if t % 2 == 0:
                _ev = torch.linalg.eigvalsh(Lam + EPS * torch.eye(R)); conds.append(float((_ev[:, -1] / _ev[:, 0].clamp_min(1e-12)).max()))
        o = torch.stack(outs, 1)
        self._cond = max(conds) if conds else 0.0
        z = o[torch.arange(B), (lens - 1).clamp(min=0)]
        return self.head(self.trunk(z))


class LoomKV(nn.Module):
    """E（探索档）：把 r 维内容劈成两半共享槽索引——W1 存实体、W2 存属性。
    写入各自带独立的 β1/β2（token 相关），因此写 W2 时可以不去擦 W1。
    q 用状态依赖指针，读出任一 query 都同时取回两半。"""
    def __init__(self, use_whiten=True):
        super().__init__()
        torch.manual_seed(0)
        self.half, self.use_whiten = R // 2, use_whiten
        self.emb = nn.Embedding(VOCAB, D)
        self.pq = nn.Linear(D, N_SLOT); self.pk = nn.Linear(D, R)
        self.pv = nn.Linear(D, R);     self.pf = nn.Linear(D, R)
        self.pg = nn.Linear(D, 1)
        self.pb1 = nn.Linear(D, 1);    self.pb2 = nn.Linear(D, 1)
        for m in (self.pq, self.pk, self.pv, self.pf):
            nn.init.normal_(m.weight, 0, 0.02); nn.init.zeros_(m.bias)
        nn.init.normal_(self.emb.weight, 0, 0.02)
        nn.init.constant_(self.pg.bias, 2.0)
        nn.init.constant_(self.pb1.bias, -1.0); nn.init.constant_(self.pb2.bias, -1.0)
        self.u1 = nn.Parameter(torch.zeros(R // 2))
        self.u2 = nn.Parameter(torch.zeros(R // 2))
        self.trunk = nn.Sequential(nn.Linear(R, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.head = nn.Linear(64, ANS_DIM)
        self.register_buffer("eye", torch.eye(N_SLOT))
        self._cond = 0.0

    def forward(self, x, lens):
        B, T = x.shape
        h = self.emb(x)
        k, v, f0 = self.pk(h), self.pv(h), self.pf(h)
        g = torch.sigmoid(self.pg(h))[:, :, 0]
        b1 = torch.sigmoid(self.pb1(h))[:, :, 0]
        b2 = torch.sigmoid(self.pb2(h))[:, :, 0]
        H = self.half
        Lam = torch.zeros(B, R, R); Eta = torch.zeros(B, R, R)
        W1 = torch.zeros(B, N_SLOT, H); W2 = torch.zeros(B, N_SLOT, H)
        outs, conds = [], []
        for t in range(T):
            kt, vt = k[:, t], v[:, t]
            q = F.softmax(self.pq(h[:, t]) + (W1 @ self.u1 + W2 @ self.u2) / math.sqrt(H), -1)
            ft = torch.tanh(f0[:, t] + torch.einsum("bij,bj->bi", Eta, kt) / math.sqrt(R))
            f1, f2 = ft[:, :H], ft[:, H:]
            Lam = g[:, t].unsqueeze(-1).unsqueeze(-1) * Lam + torch.einsum("bi,bj->bij", kt, kt)
            Eta = g[:, t].unsqueeze(-1).unsqueeze(-1) * Eta + torch.einsum("bi,bj->bij", kt, vt)
            qq = torch.einsum("bi,bj->bij", q, q)
            W1 = torch.einsum("bij,bjr->bir", self.eye - b1[:, t].unsqueeze(-1).unsqueeze(-1) * qq, W1) \
                + b1[:, t].unsqueeze(-1).unsqueeze(-1) * torch.einsum("bi,bj->bij", q, f1)
            W2 = torch.einsum("bij,bjr->bir", self.eye - b2[:, t].unsqueeze(-1).unsqueeze(-1) * qq, W2) \
                + b2[:, t].unsqueeze(-1).unsqueeze(-1) * torch.einsum("bi,bj->bij", q, f2)
            W = torch.cat([W1, W2], -1)
            if self.use_whiten:
                tr = Lam.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(EPS)
                L = Lam * (R / tr)[:, None, None] + EPS * torch.eye(R)
                S = W @ torch.linalg.solve(L, W.transpose(-1, -2))
            else:
                S = W @ W.transpose(-1, -2)
            a1 = F.softmax((S @ q.unsqueeze(-1)).squeeze(-1) / math.sqrt(R), -1)
            o = torch.cat([torch.einsum("bn,bnr->br", a1, W1),
                           torch.einsum("bn,bnr->br", a1, W2)], -1)
            outs.append(o)
            if t % 2 == 0:
                _ev = torch.linalg.eigvalsh(Lam + EPS * torch.eye(R)); conds.append(float((_ev[:, -1] / _ev[:, 0].clamp_min(1e-12)).max()))
        o = torch.stack(outs, 1)
        self._cond = max(conds) if conds else 0.0
        return self.head(self.trunk(o[torch.arange(B), (lens - 1).clamp(min=0)]))


# ---------------- 训练 / 评估 ----------------
def train(model, base, steps=1000, B=64, seed=0, lr=3e-3):
    rng = random.Random(seed + 11)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    nan = False
    for _ in range(steps):
        exs = [base[rng.randrange(len(base))] for _ in range(B)]
        x, lens, a, _ = collate(exs)
        loss = F.cross_entropy(model(x, lens), a)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not math.isfinite(float(loss)):
            nan = True; break
    return nan


@torch.no_grad()
def evaluate(model, exs, twin):
    model.eval()
    out = {}
    perm = [3, 7, 0, 5, 1, 6, 2, 4]
    for tag, E, pm in (("base", exs, None), ("twin", twin, None), ("rename", exs, perm)):
        x, lens, a, qt = collate(E, pm)
        lg = model(x, lens)
        m = torch.full_like(lg, -1e4)
        m[qt == 0, :N_ATTR] = lg[qt == 0, :N_ATTR]
        m[qt == 1, N_ATTR:] = lg[qt == 1, N_ATTR:]
        r = m.argmax(-1) == a
        out[tag] = r
        if tag == "base":
            out["what"] = r[qt == 0].float().mean().item()
            out["which"] = r[qt == 1].float().mean().item()
    # 配对孪生：同一结构、属性对调；两题都答对才算会绑定
    return {
        "ans_acc": round(float(out["base"].float().mean()), 4),
        "what_acc": round(out["what"], 4),
        "which_acc": round(out["which"], 4),
        "twin_acc": round(float(out["twin"].float().mean()), 4),
        "pair_acc": round(float((out["base"] & out["twin"]).float().mean()), 4),
        "rename_acc": round(float(out["rename"].float().mean()), 4),
    }


def main():
    import os
    B_tr, N_te, STEPS, SEED = 64, int(os.environ.get("CF_NTEST", 512)), \
        int(os.environ.get("CF_STEPS", 1000)), 0
    base, twin = make_sets(1000, 4096)
    te, te_twin = make_sets(2000, N_te)

    res = {"meta": {"task": "CLEFT-FIX hard k=2,w=0", "steps": STEPS, "seed": SEED,
                    "n_ent": N_ENT, "n_attr": N_ATTR, "n_slot": N_SLOT, "r": R, "d": D,
                    "chance": round(0.5 / N_ATTR + 0.5 / N_ENT, 4),
                    "trivial_set_shortcut": 0.5,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, "arms": {}}

    arms = (("A_baseline", {}),
            ("B_state_ptr", dict(state_ptr=True)),
            ("C_twohop", dict(twohop=True)),
            ("D_both", dict(state_ptr=True, twohop=True)),
            ("E_kv_split", "kv"))
    keep = os.environ.get("CF_ARMS", "")
    if keep:
        arms = tuple(a for a in arms if a[0][0] in keep)
    for name, kw in arms:
        torch.manual_seed(SEED)
        model = LoomKV() if kw == "kv" else LoomVar(**kw)
        t0 = time.time()
        nan = train(model, base, steps=STEPS, seed=SEED)
        m = evaluate(model, te, te_twin)
        m.update({"params": sum(p.numel() for p in model.parameters()),
                  "nan": bool(nan), "max_cond": round(min(model._cond, 1e12), 1),
                  "sec": round(time.time() - t0, 1)})
        res["arms"][name] = m
        print(f"=== {name}: {json.dumps(m, ensure_ascii=False)}", flush=True)

    abcd = {k: v for k, v in res["arms"].items() if k[0] in "ABCD"}
    best_ad = max(v["ans_acc"] for v in abcd.values())
    best_all = max(v["ans_acc"] for v in res["arms"].values())
    res["verdict"] = {
        "best_ABCD": best_ad,
        "binding_learnable_ABCD": best_ad > 0.8,
        "write_paradigm_dead": best_ad < 0.6,
        "best_all": best_all,
        "binding_learnable_any": best_all > 0.8,
        "winner": max(res["arms"], key=lambda k: res["arms"][k]["ans_acc"]),
    }
    with open("cleft_fix_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("-> cleft_fix_results.json")


if __name__ == "__main__":
    main()
