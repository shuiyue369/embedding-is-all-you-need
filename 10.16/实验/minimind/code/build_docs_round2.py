# -*- coding: utf-8 -*-
"""构建第 2 轮训练数据：全量语料里**全新的 1,270,238 篇**（第 1,270,238 ~ 2,540,475 篇）。

为什么需要：
  第 1 轮（docs_mini.npy）只用了全量语料的 15%（1,270,238 / 8,468,827）。
  第 2 轮换成全新的 15%，用来观察「同一模型在**没见过的数据**上从头退火一轮」
  会走到哪里，以及 r=1 与 r=4 谁先出现过拟合（train 降 + val 涨）。

格式与第 1 轮完全一致（官方口径）：
  BOS(1) + ids[:maxlen-2] + EOS(2)，补 pad(0) 到 maxlen=340

产出：
  data/docs_full2.npy      (1,268,238, 340) uint16  训练集（剔除验证）
  data/docs_full2_val.npy  (2,000, 340) uint16      验证集（随机，seed=1234）

用法：
  python build_docs_round2.py
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
SRC = os.path.join(DATA, "pretrain_t2t.jsonl")
TK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")
BOS, EOS, PAD = 1, 2, 0
MAXLEN = 340
SKIP = 1_270_238          # 第 1 轮已经用掉的篇数
TAKE = 1_270_238          # 本轮取多少篇
N_VAL = 2000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--skip", type=int, default=SKIP)
    ap.add_argument("--take", type=int, default=TAKE)
    ap.add_argument("--maxlen", type=int, default=MAXLEN)
    ap.add_argument("--val-docs", type=int, default=N_VAL)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default=os.path.join(DATA, "docs_full2.npy"))
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TK)

    # 随机选定验证集下标（在本轮 take 篇之内）
    rs = np.random.RandomState(args.seed)
    val_idx = rs.choice(args.take, args.val_docs, replace=False)
    mask = np.zeros(args.take, dtype=bool)
    mask[val_idx] = True
    n_tr = int((~mask).sum())
    print("  本轮取 {:,} 篇（跳过前 {:,} 篇）；训练 {:,} 篇，验证 {:,} 篇".format(
        args.take, args.skip, n_tr, args.val_docs), flush=True)

    tr = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.uint16,
                                   shape=(n_tr, args.maxlen))
    va = np.zeros((args.val_docs, args.maxlen), dtype=np.uint16)

    i = 0        # 已读到的篇序号
    k = 0        # 本轮内的序号
    it = 0       # 写入训练集的序号
    iv = 0       # 写入验证集的序号
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if i < args.skip:
                i += 1
                continue
            if k >= args.take:
                break
            try:
                text = json.loads(line).get("text") or ""
            except Exception:
                i += 1
                k += 1
                continue
            ids = tk.encode(text, add_special_tokens=False).ids[: args.maxlen - 2]
            toks = [BOS] + ids + [EOS]
            row = np.zeros(args.maxlen, dtype=np.uint16)
            row[: len(toks)] = toks
            if mask[k]:
                va[iv] = row
                iv += 1
            else:
                tr[it] = row
                it += 1
            k += 1
            i += 1
            if k % 200000 == 0:
                print("    已处理 {:,} / {:,}".format(k, args.take), flush=True)

    tr.flush()
    del tr
    np.save(args.out.replace("docs_full2", "docs_full2_val"), va)
    print("  完成：训练 {:,} 篇 → {}；验证 {:,} 篇 → docs_full2_val.npy".format(
        it, os.path.basename(args.out), iv))
    arr = np.load(args.out, mmap_mode="r")
    print("  非 pad 占比 {:.1f}%（与第 1 轮 62.9% 应接近）".format(
        float((arr != PAD).mean()) * 100))


if __name__ == "__main__":
    main()
