"""
CLEFT-BIND：区分「Λ 真的参与绑定」与「Λ 只是数值条件数」。

任务（k×w 因子设计）:
  [BIND e a]*k  ->  [OVER/NOT e a]*w  ->  (SWAP e1 e2)?  ->  CLEFT query
  query = WHAT e (答属性) 或 WHICH a (答实体，含同属性干扰)
四头: 答案 / 基数 k / 逐实体精度 c / 矛盾位。

消融（唯一差异）: use_whiten=True  → a = softmax(W Λ^{-1} W^T q / √r)
                 use_whiten=False → a = softmax(W   W^T q / √r)
其余参数、初始化、数据、步数完全相同。

用法:  python cleft_bind.py                 # 全量，约 3-6 分钟 CPU
       python cleft_bind.py --steps 5       # 冒烟
输出:  cleft_bind_results.json
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

from loom0_toy import Loom0

# ---------------- 词表 / 常量 ----------------
N_ENT, N_ATTR, N_SLOT, R, D = 8, 8, 8, 16, 48
OP_BIND, OP_OVER, OP_NOT, OP_SWAP, OP_QW, OP_QA = range(6)
ENT0 = 6
ATTR0 = ENT0 + N_ENT
PAD = ATTR0 + N_ATTR
VOCAB = PAD + 1
ANS_DIM = N_ATTR + N_ENT          # WHAT -> [0,N_ATTR) 属性; WHICH -> [N_ATTR,) 实体
K_CLASSES = 9                     # k ∈ 1..8 -> 下标 k-1


# ---------------- 数据生成 ----------------
def gen_example(rng, k, w):
    """返回 dict: toks / ans / k / conf(8) / contra / same_attr / qtype。"""
    E = rng.sample(range(N_ENT), k)
    cur, conf, negd = {}, {}, {}
    # 一半样本刻意缩小属性池 -> 制造同属性干扰（distractor 子集的来源）
    if rng.random() < 0.55:
        pool = rng.sample(range(N_ATTR), max(2, (k + 1) // 2))
    else:
        pool = rng.sample(range(N_ATTR), min(N_ATTR, k))
    stmts = []
    for i, e in enumerate(E):
        a = pool[i % len(pool)] if rng.random() < 0.85 else rng.randrange(N_ATTR)
        cur[e], conf[e], negd[e] = a, 1.0, -1
        stmts.append((OP_BIND, e, a))

    contra = 0
    for _ in range(w):
        e = rng.choice(E)
        if rng.random() < 0.30 and cur[e] >= 0:          # 否定（排除）
            negd[e] = cur[e]
            stmts.append((OP_NOT, e, cur[e]))
            cur[e], conf[e] = -1, 0.0
        else:                                            # 覆盖
            a = rng.randrange(N_ATTR) if rng.random() < 0.4 else max(cur[e], 0)
            if negd.get(e, -1) == a:
                contra = 1                               # 先否定又绑回同一属性
            stmts.append((OP_OVER, e, a))
            cur[e], conf[e] = a, 0.5

    swapped = 0
    if k >= 2 and rng.random() < 0.20:                   # 交换（纯置换，只能靠槽帧区分）
        swapped = 1
        x, y = rng.sample(E, 2)
        stmts.append((OP_SWAP, x, y))
        cur[x], cur[y] = cur[y], cur[x]
        conf[x], conf[y] = conf[y], conf[x]

    live = [e for e in E if cur[e] >= 0]
    if not live:
        cur[E[0]] = rng.randrange(N_ATTR)
        live = [E[0]]
        conf[E[0]] = 0.5

    if rng.random() < 0.5:                               # WHAT e -> 属性
        e = rng.choice(live)
        a = cur[e]
        ans = a                                          # 属性类
        toks_q = [OP_QW, ENT0 + e]
        qtype = "WHAT"
        same = sum(1 for o in live if cur[o] == a) >= 2
    else:                                                # WHICH a -> 实体
        cand = {}
        for e in live:
            cand.setdefault(cur[e], []).append(e)
        a = rng.choice(list(cand.keys()))
        es = cand[a]
        e = rng.choice(es)
        ans = N_ATTR + e                                 # 实体类
        toks_q = [OP_QA, ATTR0 + a]
        qtype = "WHICH"
        same = len(es) >= 2

    toks = []
    for op, x, y in stmts:
        if op == OP_SWAP:
            toks += [op, ENT0 + x, ENT0 + y]
        else:
            toks += [op, ENT0 + x, ATTR0 + y]
    toks += toks_q

    cf = [0.0] * N_ENT
    for e, v in conf.items():
        cf[e] = v
    return {"toks": toks, "ans": ans, "k": k, "w": w, "swap": swapped, "conf": cf,
            "contra": contra, "same": int(same), "qtype": qtype}


def make_set(seed, n, cells):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        k, w = cells[i % len(cells)]
        out.append(gen_example(rng, k, w))
    return out


def collate(exs, perm=None):
    """perm: 实体置换（π），用于换名协变子集。"""
    T = max(len(e["toks"]) for e in exs)
    x = torch.full((len(exs), T), PAD, dtype=torch.long)
    lens, ans, ks, cf, ctr, same, qt = [], [], [], [], [], [], []
    for i, e in enumerate(exs):
        toks = list(e["toks"])
        if perm is not None:
            toks = [ENT0 + perm[t - ENT0] if ENT0 <= t < ENT0 + N_ENT else t for t in toks]
        x[i, :len(toks)] = torch.tensor(toks)
        lens.append(len(toks))
        a = e["ans"]
        if perm is not None and e["qtype"] == "WHICH":
            a = N_ATTR + perm[a - N_ATTR]
        ans.append(a); ks.append(e["k"] - 1); cf.append(e["conf"])
        ctr.append(e["contra"]); same.append(e["same"])
        qt.append(0 if e["qtype"] == "WHAT" else 1)
    return (x, torch.tensor(lens), torch.tensor(ans), torch.tensor(ks),
            torch.tensor(cf), torch.tensor(ctr), torch.tensor(same), torch.tensor(qt))


# ---------------- 模型 ----------------
class BindNet(nn.Module):
    def __init__(self, use_whiten):
        super().__init__()
        self.loom = Loom0(VOCAB, n=N_SLOT, r=R, d=D, use_whiten=use_whiten)
        self.loom.head = nn.Identity()          # 只借状态动力学，读出换成四头
        self.trunk = nn.Sequential(nn.Linear(R, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU())
        self.h_ans = nn.Linear(64, ANS_DIM)
        self.h_k = nn.Linear(64, K_CLASSES)
        self.h_c = nn.Linear(64, N_ENT)
        self.h_ctr = nn.Linear(64, 2)

    def forward(self, x, lens):
        out, _ = self.loom(x)                    # B,T,R
        z = out[torch.arange(out.size(0)), (lens - 1).clamp(min=0)]
        h = self.trunk(z)
        return self.h_ans(h), self.h_k(h), self.h_c(h), self.h_ctr(h)


# ---------------- 训练 ----------------
def train(use_whiten, steps, seed, cells, B=64):
    torch.manual_seed(seed)
    model = BindNet(use_whiten)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    rng = random.Random(seed + 7)
    t0 = time.time()
    ema, nan = float("nan"), False
    model.train()
    for step in range(steps):
        exs = [gen_example(rng, *cells[rng.randrange(len(cells))]) for _ in range(B)]
        x, lens, a, kk, cf, ct, _, _ = collate(exs)
        la, lk, lc, lt = model(x, lens)
        loss = (F.cross_entropy(la, a) + 0.3 * F.cross_entropy(lk, kk)
                + 0.3 * F.binary_cross_entropy_with_logits(lc, cf)
                + 0.3 * F.cross_entropy(lt, ct))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        lv = float(loss.detach())
        ema = lv if math.isnan(ema) else 0.9 * ema + 0.1 * lv
        if not math.isfinite(lv):
            nan = True
            break
    return model, {"loss_ema": None if nan else round(ema, 4), "nan": nan,
                   "sec": round(time.time() - t0, 1)}


# ---------------- 评估 ----------------
def auroc(score, label):
    score, label = torch.as_tensor(score).flatten(), torch.as_tensor(label).flatten()
    P = int(label.sum()); N = len(label) - P
    if P == 0 or N == 0:
        return float("nan")
    order = torch.argsort(score)
    ranks = torch.empty_like(order, dtype=torch.float)
    ranks[order] = torch.arange(1, len(score) + 1, dtype=torch.float)
    return float((ranks[label > 0].sum() - P * (P + 1) / 2) / (P * N))


@torch.no_grad()
def evaluate(model, exs, bs=128):
    model.eval()
    n = len(exs)
    right = torch.zeros(n, dtype=torch.bool)
    right_same = torch.zeros(n, dtype=torch.bool)
    same_m = torch.zeros(n, dtype=torch.bool)
    right_ren = torch.zeros(n, dtype=torch.bool)
    right_ren_all = torch.zeros(n, dtype=torch.bool)
    ke, ct, cs, ps, pv = [], [], [], [], []
    for i in range(0, n, bs):
        chunk = exs[i:i + bs]
        x, lens, a, kk, cf, ctg, same, qt = collate(chunk)
        perm = [int(v) for v in torch.randperm(N_ENT, generator=torch.Generator().manual_seed(12345))]
        xr, _, ar, *_ = collate(chunk, perm=perm)
        la, lk, lc, lt = model(x, lens)
        lar, _, _, _ = model(xr, lens)
        m = torch.full_like(la, -1e4)                       # 只在该 query 类型内取 argmax
        m[qt == 0, :N_ATTR] = la[qt == 0, :N_ATTR]
        m[qt == 1, N_ATTR:] = la[qt == 1, N_ATTR:]
        mr = torch.full_like(lar, -1e4)
        mr[qt == 0, :N_ATTR] = lar[qt == 0, :N_ATTR]
        mr[qt == 1, N_ATTR:] = lar[qt == 1, N_ATTR:]
        r = m.argmax(-1) == a
        right[i:i + len(chunk)] = r
        sm = same.bool()
        same_m[i:i + len(chunk)] = sm
        right_same[i:i + len(chunk)] = r & sm
        right_ren[i:i + len(chunk)] = (mr.argmax(-1) == ar) & sm
        right_ren_all[i:i + len(chunk)] = (mr.argmax(-1) == ar)
        ke.append((lk.argmax(-1) + 1 - (kk + 1)).abs().float())
        ct.append((lt.argmax(-1) == ctg).float())
        cs.append(cf)
        ps.append(torch.sigmoid(lc))
        live = cf > 0
        pv.append(torch.stack([live.flatten(), (cf > 0.75).flatten().float()], -1))
    kerr = float(torch.cat(ke).mean())
    prec_s, prec_l = [], []
    for p, c in zip(ps, cs):
        live = c > 0
        prec_s.append(p[live]); prec_l.append((c[live] > 0.75).float())
    prec_s = torch.cat(prec_s); prec_l = torch.cat(prec_l)
    sm = same_m
    per_cell = {}
    for (k_, w_) in sorted({(e["k"], e["w"]) for e in exs}):
        idx = torch.tensor([i for i, e in enumerate(exs) if e["k"] == k_ and e["w"] == w_])
        if len(idx):
            per_cell[f"k{k_}_w{w_}"] = round(float(right[idx].float().mean()), 4)
    return {
        "ans_acc": round(float(right.float().mean()), 4),
        "ans_acc_sameattr": round(float(right[same_m].float().mean()), 4) if sm.any() else None,
        "sameattr_frac": round(float(sm.float().mean()), 4),
        "rename_acc": round(float(right_ren_all.float().mean()), 4),
        "rename_acc_sameattr": round(float(right_ren[same_m].float().mean()), 4) if sm.any() else None,
        "k_mae": round(kerr, 3),
        "prec_auroc": None if math.isnan(auroc(prec_s, prec_l)) else round(auroc(prec_s, prec_l), 4),
        "contra_acc": round(float(torch.cat(ct).mean()), 4),
        "per_cell": per_cell,
        "n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-test", type=int, default=512)
    ap.add_argument("--out", default="cleft_bind_results.json")
    args = ap.parse_args()

    train_cells = [(2, 0), (2, 2), (4, 0), (4, 2)]
    test_cells = [(2, 0), (2, 2), (4, 2), (6, 4), (8, 8)]
    tr = make_set(1000, 4000, train_cells)
    te = make_set(2000, args.n_test, test_cells)

    res = {"meta": {
        "task": "CLEFT-BIND", "n_ent": N_ENT, "n_attr": N_ATTR, "n_slot": N_SLOT,
        "r": R, "d": D, "steps": args.steps, "seeds": list(range(args.seeds)),
        "n_test": args.n_test,
        "train_cells": train_cells, "test_cells": test_cells,
        "chance_ans_acc": round(0.5 / N_ATTR + 0.5 / N_ENT, 4),
        "torch": torch.__version__, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "两档唯一差异 = 读出用不用 Λ^{-1}；同 seed 下参数初始化逐位相同",
    }, "arms": {"whiten": [], "no_whiten": []}, "per_seed": [], "mean": {}, "std": {},
        "delta_mean": {}, "verdict": ""}

    for seed in range(args.seeds):
        rec = {"seed": seed}
        for name, whiten in (("whiten", True), ("no_whiten", False)):
            print(f"=== seed {seed} / {name} (use_whiten={whiten}) ===", flush=True)
            model, info = train(whiten, args.steps, seed, train_cells)
            m_tr = evaluate(model, tr[:512])
            m_te = evaluate(model, te)
            res["arms"][name].append({"seed": seed, "train": m_tr, "test": m_te,
                                      "info": info,
                                      "max_cond": round(min(float(model.loom._diag["max_cond"]), 1e12), 1)})
            rec[name] = m_te
            print("   test:", json.dumps(m_te, ensure_ascii=False), flush=True)
        res["per_seed"].append(rec)

    keys = ("ans_acc", "ans_acc_sameattr", "rename_acc", "rename_acc_sameattr",
            "k_mae", "prec_auroc", "contra_acc")
    for name in ("whiten", "no_whiten"):
        for k in keys:
            vals = [a["test"][k] for a in res["arms"][name] if a["test"][k] is not None]
            if vals:
                res["mean"][f"{name}/{k}"] = round(sum(vals) / len(vals), 4)
                if len(vals) > 1:
                    mu = sum(vals) / len(vals)
                    res["std"][f"{name}/{k}"] = round(
                        (sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5, 4)
    for k in keys:
        a, b = f"whiten/{k}", f"no_whiten/{k}"
        if a in res["mean"] and b in res["mean"]:
            res["delta_mean"][k] = round(res["mean"][a] - res["mean"][b], 4)

    learned = res["mean"].get("whiten/ans_acc", 0) > res["meta"]["chance_ans_acc"] + 0.06
    res["meta"]["learned"] = bool(learned)
    d = res["delta_mean"]
    if not learned:
        res["verdict"] = "INCONCLUSIVE_UNLEARNED"
    elif (d.get("ans_acc") or 0) >= 0.02 or (d.get("ans_acc_sameattr") or 0) >= 0.05 \
            or (d.get("prec_auroc") or 0) >= 0.02:
        res["verdict"] = "PRECISION_BINDS"
    else:
        res["verdict"] = "DECORATION"

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({"mean": res["mean"], "std": res["std"],
                      "delta_mean": res["delta_mean"], "verdict": res["verdict"]},
                     ensure_ascii=False, indent=2))
    print("->", args.out)


if __name__ == "__main__":
    main()
