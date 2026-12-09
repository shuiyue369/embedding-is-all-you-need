"""
CLEFT-BIND 诊断：LOOM-0 到底会不会「2 实体绑定」？

不改 loom0_toy.py。四组诊断:
  C1 课程    : cur 任务上 k=2,w=0 训 1000 步，看 ans_acc 能否 >0.8；再逐级加 w=2 / k=4 / swap+NOT
  C2 探针    : 冻住编码器，只训线性读出 -> 答案在状态里是否线性可解
  C3 读出对比: WΛ^{-1}Wᵀ / WWᵀ / 直接线性读 W（三者同一最简单格子）
  C4 归因    : 位置编码开关、GRU 基线、手搓 oracle 状态

用法: python cleft_diag.py            # 约 2-4 分钟 CPU
输出: cleft_bind_diag.json
"""
import json, math, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from loom0_toy import Loom0
from cleft_bind import (N_ENT, N_ATTR, N_SLOT, R, D, VOCAB, ANS_DIM, ENT0, ATTR0, PAD,
                        OP_BIND, OP_OVER, OP_NOT, OP_SWAP, OP_QW, OP_QA, gen_example)

MAXT = 64


# ---------------- 任务：cur（沿用 cleft_bind）/ hard（去掉顺序捷径） ----------------
def gen_hard(rng, k=2, w=0, swap=0.0, use_not=False):
    """属性 iid 抽取 + 语句随机置换 -> 答案不能靠出现顺序读出，只能靠身份绑定。"""
    while True:
        E = rng.sample(range(N_ENT), k)
        A = [rng.randrange(N_ATTR) for _ in E]
        stmts = [(OP_BIND, e, a) for e, a in zip(E, A)]
        cur = dict(zip(E, A))
        for _ in range(w):
            e = rng.choice(E)
            if use_not and rng.random() < 0.3 and cur[e] >= 0:
                stmts.append((OP_NOT, e, cur[e])); cur[e] = -1
            else:
                a = rng.randrange(N_ATTR)
                stmts.append((OP_OVER, e, a)); cur[e] = a
        if swap and k >= 2 and rng.random() < swap:
            x, y = rng.sample(E, 2)
            stmts.append((OP_SWAP, x, y)); cur[x], cur[y] = cur[y], cur[x]
        rng.shuffle(stmts)
        if rng.random() < 0.5:
            live = [e for e in E if cur[e] >= 0]
            e = rng.choice(live); a = cur[e]
            toks = [OP_QW, ENT0 + e]
            if sum(1 for o in live if cur[o] == a) >= 2:   # rare; avoid ambiguity
                continue
            ans, qt = a, 0
        else:
            cand = {}
            for e in E:
                if cur[e] >= 0:
                    cand.setdefault(cur[e], []).append(e)
            a = rng.choice(list(cand))
            if len(cand[a]) != 1:
                continue
            e = cand[a][0]
            toks = [OP_QA, ATTR0 + a]
            ans, qt = N_ATTR + e, 1
        body = []
        for op, x, y in stmts:
            body += [op, ENT0 + x, (ENT0 + y) if op == OP_SWAP else (ATTR0 + y)]
        return {"toks": body + toks, "ans": ans, "qt": qt}


def sample(rng, mode, cell):
    k, w, sp, nt = cell
    if mode == "cur":
        e = gen_example(rng, k, w)
        e["qt"] = 0 if e["qtype"] == "WHAT" else 1
        return e
    return gen_hard(rng, k, w, sp, nt)


def make_set(seed, n, mode, cells):
    rng = random.Random(seed)
    return [sample(rng, mode, cells[i % len(cells)]) for i in range(n)]


def collate(exs):
    T = max(len(e["toks"]) for e in exs)
    x = torch.full((len(exs), T), PAD, dtype=torch.long)
    lens, ans, qt = [], [], []
    for i, e in enumerate(exs):
        x[i, :len(e["toks"])] = torch.tensor(e["toks"])
        lens.append(len(e["toks"])); ans.append(e["ans"]); qt.append(e["qt"])
    return x, torch.tensor(lens), torch.tensor(ans), torch.tensor(qt)


# ---------------- 模型 ----------------
class PosEmb(nn.Module):
    """最小补丁：h = Emb(x) + p_t。Loom0.forward 里 h=self.emb(x)，替换即可，不改原文件。"""
    def __init__(self, vocab, d):
        super().__init__()
        self.e = nn.Embedding(vocab, d)
        self.p = nn.Parameter(torch.zeros(MAXT, d))
        nn.init.normal_(self.e.weight, 0, 0.02)
        nn.init.normal_(self.p, 0, 0.02)

    def forward(self, x):
        return self.e(x) + self.p[:x.shape[1]].unsqueeze(0)


class Net(nn.Module):
    def __init__(self, whiten=True, pos=False, readout="bilinear"):
        super().__init__()
        self.loom = Loom0(VOCAB, n=N_SLOT, r=R, d=D, use_whiten=whiten)
        self.loom.head = nn.Identity()
        if pos:
            self.loom.emb = PosEmb(VOCAB, D)
        self.readout = readout
        self.loom.keep_hist = (readout == "linear")
        feat = N_SLOT * R if readout == "linear" else R
        self.trunk = nn.Sequential(nn.Linear(feat, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.h_ans = nn.Linear(64, ANS_DIM)

    def features(self, x, lens):
        out, _ = self.loom(x)                       # B,T,R（= o_t）
        b = torch.arange(out.size(0))
        if self.readout == "linear":
            Ws = torch.stack(self.loom._hist[0], 1)  # B,T,n,r
            return Ws[b, (lens - 1).clamp(min=0)].flatten(1)
        return out[b, (lens - 1).clamp(min=0)]

    def forward(self, x, lens):
        return self.h_ans(self.trunk(self.features(x, lens)))


class GruNet(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.rnn = nn.GRU(d, d, batch_first=True)
        self.h = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, ANS_DIM))

    def forward(self, x, lens):
        o, _ = self.rnn(self.emb(x))
        return self.h(o[torch.arange(x.size(0)), (lens - 1).clamp(min=0)])


# ---------------- 训练 / 评估 ----------------
def train(model, cells, mode, steps=1000, B=64, seed=0, lr=3e-3):
    torch.manual_seed(seed)
    rng = random.Random(seed + 11)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        exs = [sample(rng, mode, cells[rng.randrange(len(cells))]) for _ in range(B)]
        x, lens, a, _ = collate(exs)
        loss = F.cross_entropy(model(x, lens), a)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def build(seed, cls=Net, **kw):
    torch.manual_seed(seed)
    return cls(**kw)


@torch.no_grad()
def acc(model, exs, bs=256):
    model.eval()
    ok = 0
    for i in range(0, len(exs), bs):
        x, lens, a, qt = collate(exs[i:i + bs])
        lg = model(x, lens)
        m = torch.full_like(lg, -1e4)
        m[qt == 0, :N_ATTR] = lg[qt == 0, :N_ATTR]
        m[qt == 1, N_ATTR:] = lg[qt == 1, N_ATTR:]
        ok += int((m.argmax(-1) == a).sum())
    return round(ok / len(exs), 4)


@torch.no_grad()
def feats(model, exs, bs=256):
    model.eval(); Fs, ys = [], []
    for i in range(0, len(exs), bs):
        x, lens, a, _ = collate(exs[i:i + bs])
        Fs.append(model.features(x, lens)); ys.append(a)
    return torch.cat(Fs), torch.cat(ys)


def probe(model, tr, te, steps=600):
    """冻住状态（编码器），只在冻结特征上训一个线性读出。"""
    with torch.no_grad():
        Ft, yt = feats(model, tr); Fe, ye = feats(model, te)
    head = nn.Linear(Ft.size(-1), ANS_DIM)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-2, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad(); F.cross_entropy(head(Ft), yt).backward(); opt.step()
    with torch.no_grad():
        return round(float((head(Fe).argmax(-1) == ye).float().mean()), 4)


def majority(te):
    import collections
    c = collections.Counter(e["ans"] for e in te)
    top = c.most_common(1)[0][0]
    return round(sum(1 for e in te if e["ans"] == top) / len(te), 4)


def oracle_what(te):
    """手搓状态: 槽=实体, 行 = [onehot(attr) ‖ onehot(slot)], Λ=I。
    证明「读出」本身能表达 WHAT（若它 1.0，则瓶颈在写入而非读出）。"""
    ok = n = 0
    for e in te:
        if e["qt"] != 0:
            continue
        toks = e["toks"]
        # 从序列里恢复 (实体 -> 属性)
        pair = {}
        for i in range(0, len(toks) - 2, 3):
            if toks[i] == OP_BIND:
                pair[toks[i + 1] - ENT0] = toks[i + 2] - ATTR0
        W = torch.zeros(N_SLOT, R)
        for ent, at in pair.items():
            W[ent, at] = 1.0; W[ent, N_ATTR + ent] = 1.0
        q = torch.zeros(N_SLOT)
        q[toks[-1] - ENT0] = 1.0
        S = W @ W.T
        a = F.softmax(S @ q / math.sqrt(R), 0)
        o = a @ W
        ok += int(int(o[:N_ATTR].argmax()) == e["ans"]); n += 1
    return round(ok / max(n, 1), 4)


def main():
    tr_cells = [(2, 0, 0.0, False)]
    te_cells = [(2, 0, 0.0, False)]
    res = {"meta": {"task": "CLEFT-BIND diag (k=2,w=0)", "steps": 1000,
                    "n_ent": N_ENT, "n_attr": N_ATTR, "n_slot": N_SLOT, "r": R,
                    "chance_argmax": round(1 / max(N_ATTR, N_ENT), 4),
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, "C1": {}, "C2": {},
           "C3": {}, "C4": {}}

    te_cur = make_set(2000, 512, "cur", te_cells)
    te_hard = make_set(2000, 512, "hard", te_cells)
    tr_cur = make_set(1000, 2048, "cur", tr_cells)
    tr_hard = make_set(1000, 2048, "hard", tr_cells)
    res["meta"]["majority_cur"] = majority(te_cur)
    res["meta"]["majority_hard"] = majority(te_hard)
    res["meta"]["oracle_what_hard"] = oracle_what(te_hard)

    # ---- C1 课程：cur 任务，逐级加难度 ----
    print("== C1 curriculum (cur task) ==", flush=True)
    ladder = [("k2_w0", [(2, 0, 0, False)]),
              ("k2_w2", [(2, 2, 0, False)]),
              ("k4_w2", [(4, 2, 0, False)]),
              ("k4_w2_swap_not", [(4, 2, 0.25, True)])]
    model = build(0, whiten=True)
    for name, cells in ladder:
        train(model, cells, "cur", steps=1000, seed=0)
        a = acc(model, make_set(3000, 512, "cur", cells))
        res["C1"][name] = a
        print(f"   {name}: {a}", flush=True)

    # ---- C3 读出对比（hard 任务，k2w0）----
    print("== C3 readouts (hard task) ==", flush=True)
    for i, (name, kw) in enumerate((("whiten", dict(whiten=True)), ("plain", dict(whiten=False)),
                                    ("linear", dict(readout="linear")))):
        m = build(100 + i, **kw)
        m = train(m, tr_cells, "hard", steps=1000, seed=1)
        res["C3"][name] = acc(m, te_hard)
        # ---- C2 探针：冻住该编码器，只训线性读出 ----
        res["C2"][name] = probe(m, tr_hard, te_hard)
        print(f"   {name}: acc {res['C3'][name]}  probe {res['C2'][name]}", flush=True)

    # ---- C4 归因 ----
    print("== C4 attribution ==", flush=True)
    m = build(200, whiten=True, pos=True)
    m = train(m, tr_cells, "hard", steps=1000, seed=2)
    res["C4"]["bilinear_pos"] = acc(m, te_hard)
    res["C4"]["bilinear_pos_probe"] = probe(m, tr_hard, te_hard)
    m2 = build(201, whiten=True, pos=True, readout="linear")
    m2 = train(m2, tr_cells, "hard", steps=1000, seed=2)
    res["C4"]["linear_pos"] = acc(m2, te_hard)
    g = build(300, GruNet, d=64)
    g = train(g, tr_cells, "hard", steps=1000, seed=3, lr=5e-3)
    res["C4"]["gru"] = acc(g, te_hard)
    print("  ", json.dumps(res["C4"], ensure_ascii=False), flush=True)

    res["verdict"] = {
        "learns_2ent_cur": res["C1"]["k2_w0"] > 0.8,
        "learns_2ent_hard": res["C3"]["whiten"] > 0.8,
        "task_is_sane_gru": res["C4"]["gru"] > 0.8,
        "readout_can_express_what": res["meta"]["oracle_what_hard"] > 0.95,
        "position_fixes": res["C4"]["bilinear_pos"] - res["C3"]["whiten"] > 0.2,
    }
    with open("cleft_bind_diag.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("-> cleft_bind_diag.json")


if __name__ == "__main__":
    main()
