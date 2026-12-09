# -*- coding: utf-8 -*-
"""生成对比：r=4 vs r=1，同一提示、同一解码方式，续写 100 token。

为什么需要：ppl / top-1 / top-5 都是"平均正确率"，看不出
  · 是否重复自己（退化重复）
  · 是否跑题
  · 是否在标点/换行/格式上崩掉
  · 是否记住了训练集的套话（模板复用）
这些只有看生成文本才能发现。

用法（服务器上）:
  python gen_compare.py --ckpt-r4 ../ckpt/r4_aligned.pt --ckpt-r1 ../ckpt/r1_aligned.pt \
      --n 10 --max-new 100
"""
import argparse
import os
import time

import numpy as np
import torch

from smallmodel import SmallLM

VOCAB, PAD, BOS, EOS = 6400, 0, 1, 2
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, "..", "data"))
TOK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    s = ck["model"]
    r = s["row_emb"].shape[0]
    nb = len([k for k in s if k.endswith(".Wq.weight")])
    mb = any(k.endswith(".bg") for k in s)
    ro = "res" if "gate" in s else "mean"
    m = SmallLM(VOCAB, d=512, r=r, n_blocks=nb, n_heads=8, n_kv=2, hd=64,
                inter=1408, readout=ro, mlp_bias=mb).to(dev)
    m.load_state_dict(s)
    m.eval()
    return m, ck, r


@torch.no_grad()
def generate(m, ids, max_new=100, temperature=0.0, top_k=0, dev="cuda"):
    """temperature=0 走贪心；否则按温度采样。"""
    x = ids
    out = []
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
            nxt = torch.multinomial(probs, 1)
        out.append(int(nxt[0, 0]))
        x = torch.cat([x, nxt], dim=1)
        if int(nxt[0, 0]) == EOS:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-r4", default=os.path.join(HERE, "..", "ckpt", "r4_aligned.pt"))
    ap.add_argument("--ckpt-r1", default=os.path.join(HERE, "..", "ckpt", "r1_aligned.pt"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "gen_compare.txt"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TOK)
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))

    m4, ck4, r4 = load_model(args.ckpt_r4, dev)
    m1, ck1, r1 = load_model(args.ckpt_r1, dev)
    print("  r=4 ckpt step={} best_ppl={:.3f}".format(ck4["opt_step"], np.exp(min(ck4["best"], 20))))
    print("  r=1 ckpt step={} best_ppl={:.3f}".format(ck1["opt_step"], np.exp(min(ck1["best"], 20))))
    print("  解码: {} · 续写 {} token · {} 个提示\n".format(
        "贪心" if args.temperature <= 0 else "温度 {:.2f}".format(args.temperature),
        args.max_new, args.n), flush=True)

    lines = []
    t0 = time.time()
    for i in range(args.n):
        toks = [int(t) for t in va[i] if t != PAD]
        prompt = toks[: args.prompt_len]
        ids = torch.tensor([prompt], dtype=torch.long, device=dev)
        g4 = generate(m4, ids, args.max_new, args.temperature, args.top_k, dev)
        g1 = generate(m1, ids, args.max_new, args.temperature, args.top_k, dev)
        head = "=" * 78
        lines.append(head)
        lines.append("【提示 {}】{}".format(i + 1, tk.decode(prompt)[:200]))
        lines.append("-" * 78)
        lines.append("r=4 续写:\n" + tk.decode(g4))
        lines.append("-" * 78)
        lines.append("r=1 续写:\n" + tk.decode(g1))
        # 简易退化指标
        def rep_stats(seq):
            if not seq:
                return 0.0, 0.0
            # 最长重复片段（长度 5 的子串重复率）
            grams = [tuple(seq[j:j + 5]) for j in range(max(0, len(seq) - 4))]
            uniq = len(set(grams)) / max(1, len(grams))
            return uniq, len(set(seq)) / max(1, len(seq))
        for tag, g in (("r=4", g4), ("r=1", g1)):
            u, d = rep_stats(g)
            lines.append("  [{}] 长度 {}  5-gram 去重率 {:.2f}  词类多样性 {:.2f}".format(
                tag, len(g), u, d))
        lines.append("")
        print("  提示 {}/{} 完成（{:.0f} 秒）".format(i + 1, args.n, time.time() - t0), flush=True)

    txt = "\n".join(lines)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print("\n  已保存 ->", args.out)
    print(txt)


if __name__ == "__main__":
    main()
