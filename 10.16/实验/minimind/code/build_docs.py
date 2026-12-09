# -*- coding: utf-8 -*-
"""按官方 PretrainDataset 的方式把 mini 语料编码成定长矩阵。

官方 dataset/lm_dataset.py 的做法（逐字对应）：
    tokens = tokenizer(text, add_special_tokens=False,
                       max_length=max_length-2, truncation=True).input_ids
    tokens = [bos] + tokens + [eos]          # bos=1, eos=2
    input_ids = tokens + [pad] * (max_length - len(tokens))   # pad=0
    labels = input_ids.clone(); labels[input_ids == pad] = -100

产出：docs.npy  (N, 340) uint16，直接可 memmap
      官方参数 max_length=340（train_pretrain.py 的 --max_seq_len 默认值）

留出：官方在**整份**文件上训 2 遍。为了能测 ppl，我们把最后 2000 篇留出。
      注意这个留出对官方模型是**不利**的（它训练时见过这些文档），
      对我们的模型是**有利**的？不 —— 我们留出后不训它们，所以也是"没见过"。
      但对官方是"见过"，所以对比对官方有利，方向安全。
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
TK = os.path.join(DATA, "minimind2_small_baseline", "tokenizer.json")

BOS, EOS, PAD = 1, 2, 0
MAXLEN = 340


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(DATA, "pretrain_t2t_mini.jsonl"))
    ap.add_argument("--out", default=os.path.join(DATA, "docs_mini.npy"))
    ap.add_argument("--maxlen", type=int, default=MAXLEN)
    ap.add_argument("--val-docs", type=int, default=2000)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(TK)
    print("  分词器 vocab={}  bos={} eos={} pad={} maxlen={}".format(
        tk.get_vocab_size(), BOS, EOS, PAD, args.maxlen), flush=True)

    rows, val_rows = [], []
    n = n_trunc = 0
    t0 = time.time()
    with open(args.src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                text = json.loads(line).get("text") or ""
            except Exception:
                continue
            ids = tk.encode(text, add_special_tokens=False).ids[: args.maxlen - 2]
            if len(ids) == args.maxlen - 2:
                n_trunc += 1
            toks = [BOS] + ids + [EOS]
            row = np.zeros(args.maxlen, dtype=np.uint16)
            row[: len(toks)] = toks
            rows.append(row)
            n += 1
            if n % 200000 == 0:
                print("    {:,} 篇  {:.0f}s".format(n, time.time() - t0), flush=True)

    allrows = np.stack(rows)
    print("  共 {:,} 篇，其中截断 {:,} 篇（{:.1f}%）".format(
        n, n_trunc, n_trunc / max(1, n) * 100))

    # 用与 mm_val2 完全相同的随机划分（mm_val_idx.npy，seed=1234），
    # 避免落到文件尾部的英文多选题区（那会让 ppl 虚高到 1300+）
    idxp = os.path.join(DATA, "mm_val_idx.npy")
    if os.path.exists(idxp):
        val_idx = np.load(idxp)
        mask = np.zeros(n, dtype=bool)
        mask[val_idx] = True
        val = allrows[mask]
        tr = allrows[~mask]
        print("  用 mm_val_idx.npy 的随机划分：验证 {} 篇".format(len(val)))
    else:
        val = allrows[-args.val_docs:]
        tr = allrows[:-args.val_docs]
        print("  警告：未找到 mm_val_idx.npy，退回尾部划分")
    np.save(args.out, tr)
    np.save(args.out.replace("docs_mini", "docs_mini_val"), val)
    ntok = int((tr != PAD).sum())
    nslot = tr.size
    print("  训练 {}  验证 {}".format(tr.shape, val.shape))
    print("  训练数组 {:.1f} MB（含 pad），非 pad token {:,}（{:.1f}%）".format(
        tr.nbytes / 1e6, ntok, ntok / nslot * 100))
    print("  验证非 pad token {:,}".format(int((val != PAD).sum())))
    with open(os.path.join(DATA, "docs_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"docs": int(n), "truncated": int(n_trunc), "maxlen": args.maxlen,
                   "train_shape": list(tr.shape), "val_shape": list(val.shape),
                   "train_nonpad": ntok, "val_nonpad": int((val != PAD).sum()),
                   "bos": BOS, "eos": EOS, "pad": PAD}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
