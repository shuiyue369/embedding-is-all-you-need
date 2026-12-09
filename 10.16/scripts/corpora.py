# -*- coding: utf-8 -*-
"""语料加载（只读工作区原始数据，不修改任何原文件）。

三个可用语料：
  1. 诗词语料  C:\\Users\\34318\\Desktop\\数据集\\poetry_train.csv  —— 388,599 首，14,341,836 字
  2. 情感分类  datasets\\ChnSentiCorp_htl_all.csv              —— 7,766 条，997,947 字
  3. 句对匹配  datasets\\LCQMC_dev.csv                          —— 8,801 对，219,911 字
"""
import csv
import io
import os
import random
from collections import Counter

WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
POETRY = os.path.join(os.environ.get("DSH_POETRY_DIR",
                                     r"C:\Users\34318\Desktop\数据集"), "poetry_train.csv")
DATASETS = os.path.join(WORKSPACE, "datasets")
PAD, UNK = 0, 1


# ---------------------------------------------------------------- 诗词（LM）
def load_poems(limit=0, min_len=8):
    out = []
    with io.open(POETRY, encoding="utf-8", errors="replace") as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            if not row:
                continue
            t = row[-1].strip()
            if len(t) >= min_len:
                out.append(t)
            if limit and len(out) >= limit:
                break
    return out


def build_char_vocab(texts, max_vocab=1000, min_freq=2):
    c = Counter()
    for t in texts:
        c.update(t)
    items = [(ch, n) for ch, n in c.items() if n >= min_freq and ch != "\ufffd"]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    itos = ["<pad>", "<unk>"] + [ch for ch, _ in items[:max_vocab - 2]]
    stoi = {ch: i for i, ch in enumerate(itos)}
    return stoi, itos


def encode_stream(texts, stoi, sep="\n"):
    ids = []
    for t in texts:
        ids.extend(stoi.get(ch, UNK) for ch in t)
        ids.append(stoi.get(sep, UNK))
    return ids


def make_lm_batches(ids, block, batch, steps, seed=0):
    """流式取 (x,y)：一个 batch 从流里按顺序切 batch 段，各段内部连续。"""
    rng = random.Random(seed)
    n = len(ids) - block - 1
    starts = [rng.randrange(0, n) for _ in range(steps * batch)]
    k = 0
    import torch
    for _ in range(steps):
        xs, ys = [], []
        for _ in range(batch):
            s = starts[k]
            k += 1
            xs.append(ids[s:s + block])
            ys.append(ids[s + 1:s + block + 1])
        yield (torch.tensor(xs, dtype=torch.long),
               torch.tensor(ys, dtype=torch.long))


# ---------------------------------------------------------------- 分类
def load_senti():
    rows = []
    with io.open(os.path.join(DATASETS, "ChnSentiCorp_htl_all.csv"),
                 encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            rows.append((r["review"], int(r["label"])))
    return rows


def load_lcqmc():
    rows = []
    with io.open(os.path.join(DATASETS, "LCQMC_dev.csv"),
                 encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            rows.append((r["sentence1"] + "<sep>" + r["sentence2"], int(r["label"])))
    return rows


def split(rows, seed=42, frac=(0.8, 0.1, 0.1)):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n = len(idx)
    a = int(n * frac[0])
    b = a + int(n * frac[1])
    return ([rows[i] for i in idx[:a]],
            [rows[i] for i in idx[a:b]],
            [rows[i] for i in idx[b:]])


def make_cls_batches(rows, stoi, block, batch, shuffle=True, seed=0):
    import torch
    idx = list(range(len(rows)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for i in range(0, len(idx) - batch + 1, batch):
        xs, ms, ys = [], [], []
        for j in idx[i:i + batch]:
            text, lab = rows[j]
            ids = [stoi.get(ch, UNK) for ch in text][:block]
            m = [1] * len(ids)
            ids = ids + [PAD] * (block - len(ids))
            m = m + [0] * (block - len(m))
            xs.append(ids)
            ms.append(m)
            ys.append(lab)
        yield (torch.tensor(xs, dtype=torch.long),
               torch.tensor(ms, dtype=torch.long),
               torch.tensor(ys, dtype=torch.long))


if __name__ == "__main__":
    p = load_poems(20000)
    stoi, itos = build_char_vocab(p, 1000)
    ids = encode_stream(p, stoi)
    print("poems", len(p), "chars", sum(len(x) for x in p), "vocab", len(itos),
          "encoded", len(ids))
    s = load_senti()
    tr, va, te = split(s)
    print("senti", len(s), len(tr), len(va), len(te),
          "chars", sum(len(t) for t, _ in s))
    l = load_lcqmc()
    tr2, va2, te2 = split(l, frac=(0.7, 0.15, 0.15))
    print("lcqmc", len(l), len(tr2), len(va2), len(te2),
          "chars", sum(len(t) for t, _ in l))
