# -*- coding: utf-8 -*-
"""生成质量批量对比：r=4 vs r=1，N 个提示 × 2 种解码，配对统计。

为什么：10 个样本看不出是不是个例。这里做
  · 贪心（T=0）+ 采样（T=0.9, top_k=50，两模型同一随机种子 → 配对）
  · 指标：生成长度、最长重复子串、字符 5-gram 去重率、token 多样性、是否 EOS 收尾
  · 汇总：均值、r=4 胜率、配对符号检验的 p 值

用法:
  python gen_battery.py --n 100 --max-new 100
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from smallmodel import SmallLM

VOCAB, PAD, EOS = 6400, 0, 2
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
TOK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout="res" if "gate" in s else "mean",
                mlp_bias=any(k.endswith(".bg") for k in s)).to(dev)
    m.load_state_dict(s)
    m.eval()
    return m, ck, r


@torch.no_grad()
def generate(m, ids, max_new, temperature, top_k, gen=None, dev="cuda"):
    x = ids
    out = []
    hit_eos = False
    for _ in range(max_new):
        logits = m(x[:, -340:]).float()[:, -1, :]
        if temperature <= 0:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            lg = logits / temperature
            if top_k:
                v, _ = torch.topk(lg, top_k)
                lg[lg < v[:, [-1]]] = -float("inf")
            probs = torch.softmax(lg, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=gen)
        out.append(int(nxt[0, 0]))
        if int(nxt[0, 0]) == EOS:
            hit_eos = True
            break
        x = torch.cat([x, nxt], dim=1)
    return out, hit_eos


def longest_repeat(s):
    """最长重复子串长度（长度 3 起，用后缀数组太慢，这里用二分 + 哈希）。"""
    n = len(s)
    if n < 6:
        return 0
    lo, hi, best = 3, n // 2, 0
    while lo <= hi:
        mid = (lo + hi) // 2
        seen = set()
        hit = False
        for i in range(n - mid + 1):
            sub = s[i:i + mid]
            if sub in seen:
                hit = True
                break
            seen.add(sub)
        if hit:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def metrics(text, toks, hit_eos, max_new):
    grams = [text[i:i + 5] for i in range(max(0, len(text) - 4))]
    return {
        "chars": len(text),
        "tokens": len(toks),
        "hit_eos": int(hit_eos),
        "longest_rep": longest_repeat(text),
        "dedup5": len(set(grams)) / max(1, len(grams)),
        "tok_div": len(set(toks)) / max(1, len(toks)),
    }


def sign_test(wins, losses):
    """配对符号检验（双尾，正态近似）。"""
    n = wins + losses
    if n == 0:
        return 1.0
    z = (min(wins, losses) + 0.5 - n / 2) / math.sqrt(n / 4)
    # 正态近似 p（双尾）
    return max(0.0, min(1.0, math.erfc(abs(z) / math.sqrt(2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "gen_battery.json"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))

    m4, ck4, _ = load_model(os.path.join(HERE, "..", "ckpt", "r4_aligned.pt"), dev)
    m1, ck1, _ = load_model(os.path.join(HERE, "..", "ckpt", "r1_aligned.pt"), dev)

    rows = []
    t0 = time.time()
    for mode, (T, K) in (("greedy", (0.0, 0)), ("sample", (args.temperature, args.top_k))):
        for i in range(args.n):
            toks = [int(t) for t in va[i] if t != PAD]
            prompt = toks[: args.prompt_len]
            ids = torch.tensor([prompt], dtype=torch.long, device=dev)
            gen = None
            if T > 0:
                gen = torch.Generator(device=dev)
                gen.manual_seed(args.seed + i)      # 两个模型用同一 seed → 配对
            g4, e4 = generate(m4, ids, args.max_new, T, K, gen, dev)
            if T > 0:
                gen = torch.Generator(device=dev)
                gen.manual_seed(args.seed + i)
            g1, e1 = generate(m1, ids, args.max_new, T, K, gen, dev)
            rows.append({"mode": mode, "i": i,
                         "r4": metrics(tk.decode(g4), g4, e4, args.max_new),
                         "r1": metrics(tk.decode(g1), g1, e1, args.max_new)})
        print("  {} 完成（{:.0f} 秒）".format(mode, time.time() - t0), flush=True)

    # 汇总
    summary = {}
    for mode in ("greedy", "sample"):
        sub = [r for r in rows if r["mode"] == mode]
        rep = {}
        for key in ("chars", "longest_rep", "dedup5", "tok_div", "hit_eos"):
            v4 = [r["r4"][key] for r in sub]
            v1 = [r["r1"][key] for r in sub]
            rep[key] = {
                "r4_mean": float(np.mean(v4)), "r1_mean": float(np.mean(v1)),
                "r4_std": float(np.std(v4)), "r1_std": float(np.std(v1)),
            }
        # 胜率（去重率越高越好；最长重复越短越好；hit_eos 越高越好）
        def wr(key, better="high"):
            w = l = 0
            for r in sub:
                a, b = r["r4"][key], r["r1"][key]
                if a == b:
                    continue
                if (a > b) == (better == "high"):
                    w += 1
                else:
                    l += 1
            return w, l, sign_test(w, l)
        rep["winrate"] = {k: wr(k, "low" if k == "longest_rep" else "high")
                          for k in ("longest_rep", "dedup5", "chars", "hit_eos")}
        summary[mode] = rep

    out = {"ckpt": {"r4": ck4["opt_step"], "r1": ck1["opt_step"]},
           "n": args.n, "summary": summary, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("\n  === 汇总（n={}）===".format(args.n))
    for mode in ("greedy", "sample"):
        s = summary[mode]
        print("\n  [{}]".format("贪心 T=0" if mode == "greedy" else
                               "采样 T={:.1f} top_k={}".format(args.temperature, args.top_k)))
        print("    {:<14}{:>12}{:>12}{:>12}".format("指标", "r=4", "r=1", "差"))
        for k in ("chars", "longest_rep", "dedup5", "tok_div", "hit_eos"):
            a, b = s[k]["r4_mean"], s[k]["r1_mean"]
            print("    {:<14}{:>12.3f}{:>12.3f}{:>+12.3f}".format(k, a, b, a - b))
        print("    胜率/符号检验:")
        for k, (w, l, p) in s["winrate"].items():
            print("      {:<12} r4 胜 {:>3} : 负 {:>3}   p={:.4f}".format(k, w, l, p))
    print("\n  已保存 ->", args.out)


if __name__ == "__main__":
    main()
