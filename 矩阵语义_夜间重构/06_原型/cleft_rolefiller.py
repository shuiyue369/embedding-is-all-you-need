"""
LOOM-5：role/filler 双址写。只打 hard k=2,w=0（1000 步，同 seed）。

每槽两个向量: role u_i, filler v_i (W_r, W_f ∈ R^{n×r/2})，独立写强度 β_r / β_f：
    q      = softmax(p_q(h) + (W_r u_r + W_f u_f)/√h)
    W_r   ← (I − β_r q qᵀ) W_r + β_r q f_rᵀ
    W_f   ← (I − β_f q qᵀ) W_f + β_f q f_fᵀ
读出（两个半区各自独立查询，不是一次线性映射）:
    WHAT  : a = softmax(W_r q_role),  o = aᵀ W_f      (按 role 找槽，取 filler)
    WHICH : a = softmax(W_f q_fill),  o = aᵀ W_r      (按 filler 找槽，取 role)
    o = [o_role ‖ o_fill]

两档: independent β（本体）/ tied β（控制：β_r ≡ β_f，应退化成 R8 的失败模式）。

用法: python cleft_rolefiller.py      # CPU ~1.5 分钟
输出: cleft_rolefiller_results.json
"""
import json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from cleft_bind import (N_ENT, N_ATTR, N_SLOT, R, D, VOCAB, ANS_DIM,
                        ENT0, ATTR0, PAD, OP_BIND, OP_QW, OP_QA)

H = R // 2
EPS = 1e-3


# ---------------- 任务（与 R8 完全一致的 hard k=2,w=0 + 孪生对） ----------------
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


# ---------------- LOOM-5 ----------------
class RoleFiller(nn.Module):
    def __init__(self, tied=False):
        super().__init__()
        torch.manual_seed(0)
        self.tied = tied
        self.emb = nn.Embedding(VOCAB, D)
        self.pq = nn.Linear(D, N_SLOT)
        self.pfr = nn.Linear(D, H); self.pff = nn.Linear(D, H)
        self.pbr = nn.Linear(D, 1); self.pbf = nn.Linear(D, 1)
        self.pqr = nn.Linear(D, H); self.pqf = nn.Linear(D, H)
        for m in (self.pq, self.pfr, self.pff, self.pqr, self.pqf):
            nn.init.normal_(m.weight, 0, 0.02); nn.init.zeros_(m.bias)
        nn.init.normal_(self.emb.weight, 0, 0.02)
        nn.init.constant_(self.pbr.bias, -1.0)
        # 初始给一点差异，避免两半完全对称
        nn.init.constant_(self.pbf.bias, -2.0)
        self.u_r = nn.Parameter(torch.zeros(H)); self.u_f = nn.Parameter(torch.zeros(H))
        self.trunk = nn.Sequential(nn.Linear(R, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.h_ans = nn.Linear(64, ANS_DIM)
        self.h_type = nn.Linear(64, 2)          # 辅助头: WHAT/WHICH
        self.register_buffer("eye", torch.eye(N_SLOT))
        self._cond = 0.0

    def forward(self, x, lens):
        B, T = x.shape
        h = self.emb(x)
        q0 = self.pq(h)
        fr_all, ff_all = self.pfr(h), self.pff(h)
        br_all = torch.sigmoid(self.pbr(h))[:, :, 0]
        if self.tied:
            bf_all = br_all
        else:
            bf_all = torch.sigmoid(self.pbf(h))[:, :, 0]

        Wr = torch.zeros(B, N_SLOT, H); Wf = torch.zeros(B, N_SLOT, H)
        for t in range(T):
            q = F.softmax(q0[:, t] + (Wr @ self.u_r + Wf @ self.u_f) / math.sqrt(H), -1)
            qq = torch.einsum("bi,bj->bij", q, q)
            br = br_all[:, t].unsqueeze(-1).unsqueeze(-1)
            bf = bf_all[:, t].unsqueeze(-1).unsqueeze(-1)
            Wr = torch.einsum("bij,bjr->bir", self.eye - br * qq, Wr) \
                + br * torch.einsum("bi,bj->bij", q, fr_all[:, t])
            Wf = torch.einsum("bij,bjr->bir", self.eye - bf * qq, Wf) \
                + bf * torch.einsum("bi,bj->bij", q, ff_all[:, t])

        z = torch.arange(B)
        hl = h[z, (lens - 1).clamp(min=0)]
        qr, qf = self.pqr(hl), self.pqf(hl)
        a_r = F.softmax(torch.einsum("bnr,br->bn", Wr, qr) / math.sqrt(H), -1)
        a_f = F.softmax(torch.einsum("bnr,br->bn", Wf, qf) / math.sqrt(H), -1)
        o_r = torch.einsum("bn,bnr->br", a_r, Wf)        # 按 role 选槽 → 取 filler
        o_f = torch.einsum("bn,bnr->br", a_f, Wr)        # 按 filler 选槽 → 取 role
        o = torch.cat([o_r, o_f], -1)
        hh = self.trunk(o)
        with torch.no_grad():
            ev = torch.linalg.eigvalsh(torch.einsum("bnr,bnr->bn", Wr, Wr).diag_embed()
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
    return {
        "ans_acc": round(float(out["base"].float().mean()), 4),
        "what_acc": round(out["what"], 4),
        "which_acc": round(out["which"], 4),
        "twin_acc": round(float(out["twin"].float().mean()), 4),
        "pair_acc": round(float((out["base"] & out["twin"]).float().mean()), 4),
        "rename_acc": round(float(out["rename"].float().mean()), 4),
        "type_acc": round(out["type_acc"], 4),
    }


def main():
    STEPS = int(os.environ.get("RF_STEPS", 1000))
    N_te = int(os.environ.get("RF_NTEST", 512))
    base, _ = make_sets(1000, 4096)
    te, te_twin = make_sets(2000, N_te)
    res = {"meta": {"model": "LOOM-5 role/filler dual-address", "task": "hard k=2,w=0",
                    "steps": STEPS, "seed": 0, "n_slot": N_SLOT, "r": R, "half": H,
                    "chance": round(0.5 / N_ATTR + 0.5 / N_ENT, 4),
                    "trivial_set_shortcut": 0.5,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, "arms": {}}
    for name, tied in (("independent_beta", False), ("tied_beta_control", True)):
        model = RoleFiller(tied=tied)
        t0 = time.time()
        nan = train(model, base, steps=STEPS)
        m = evaluate(model, te, te_twin)
        m.update({"params": sum(p.numel() for p in model.parameters()),
                  "tied_beta": tied, "nan": bool(nan),
                  "max_cond": round(min(model._cond, 1e12), 1),
                  "sec": round(time.time() - t0, 1)})
        res["arms"][name] = m
        print(f"=== {name}: {json.dumps(m, ensure_ascii=False)}", flush=True)
    best = max(v["ans_acc"] for v in res["arms"].values())
    res["verdict"] = {"best": best,
                      "dual_address_binds": best > 0.8,
                      "outer_product_route_dead": best < 0.6,
                      "tied_beta_gap": round(res["arms"]["independent_beta"]["ans_acc"]
                                             - res["arms"]["tied_beta_control"]["ans_acc"], 4)}
    with open("cleft_rolefiller_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res["verdict"], ensure_ascii=False, indent=2))
    print("-> cleft_rolefiller_results.json")


if __name__ == "__main__":
    main()
