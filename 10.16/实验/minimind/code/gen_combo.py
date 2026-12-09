# -*- coding: utf-8 -*-
"""组合任务泛化测试：5 个自己写的多重技能提示，贪心续写。

这些提示**不在训练/验证语料的模板里**（语料是单任务一问一答），
每个都要求同时做两三种技能，用来检验组合泛化。

用法: python gen_combo.py [--max-new 120]
"""
import argparse
import os

import torch

from smallmodel import SmallLM

VOCAB, EOS = 6400, 2
HERE = os.path.dirname(os.path.abspath(__file__))

PROMPTS = [
    # ① 翻译 + 英文创作
    "请先把“我喜欢在公园里散步”翻译成英文，然后用英文写一句关于公园的话。\n答案：",
    # ② 概括 + 情绪判断 + 建议（三步链）
    "请概括下面这段话，然后判断它的情绪，最后给一句建议。\n段落：新郎在婚礼上捧着鲜花对新娘微笑，亲友们都在鼓掌欢呼。\n答案：",
    # ③ 关键词写诗 + 解释（创作 + 自解释）
    "用“人工智能”“海洋”“未来”三个关键词写一首四行诗，然后解释这首诗的意思。\n答案：",
    # ④ 算术 + 过程说明（推理 + 表达）
    "班里有25个学生，12人喜欢科幻，8人喜欢推理，其余喜欢其他类型。请问喜欢其他类型的有多少人？请先写出计算过程，再给出答案。\n答案：",
    # ⑤ 语态改写 + 翻译（语法操作 + 跨语言）
    "把“他们去了公园，湖很漂亮”改写成被动语态，然后翻译成法语。\n答案：",
]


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
    return m, ck


@torch.no_grad()
def greedy(m, ids, max_new, dev):
    x = ids
    out = []
    eos = False
    for _ in range(max_new):
        nxt = m(x[:, -340:]).float()[:, -1, :].argmax(-1, keepdim=True)
        t = int(nxt[0, 0])
        if t == EOS:
            eos = True
            break
        out.append(t)
        x = torch.cat([x, nxt], dim=1)
    return out, eos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "results", "gen_combo.txt"))
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(HERE, "..", "data",
                                          "minimind2_small_baseline", "tokenizer.json"))
    m4, ck4 = load_model(os.path.join(HERE, "..", "ckpt", "r4_aligned.pt"), dev)
    m1, ck1 = load_model(os.path.join(HERE, "..", "ckpt", "r1_aligned.pt"), dev)

    L = []
    L.append("组合任务泛化测试 · 贪心解码 · 续写 {} token".format(args.max_new))
    L.append("r=4 step={} | r=1 step={}".format(ck4["opt_step"], ck1["opt_step"]))
    for i, p in enumerate(PROMPTS, 1):
        ids = torch.tensor([tk.encode(p, add_special_tokens=False).ids],
                           dtype=torch.long, device=dev)
        o4, e4 = greedy(m4, ids, args.max_new, dev)
        o1, e1 = greedy(m1, ids, args.max_new, dev)
        L.append("\n" + "=" * 74)
        L.append("【组合任务 {}】{}".format(i, p.replace("\n", " ⏎ ")))
        L.append("-" * 74)
        L.append("▸ r=4（{} token{}）".format(len(o4), "，EOS" if e4 else ""))
        L.append(tk.decode(o4))
        L.append("")
        L.append("▸ r=1（{} token{}）".format(len(o1), "，EOS" if e1 else ""))
        L.append(tk.decode(o1))
    txt = "\n".join(L)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
