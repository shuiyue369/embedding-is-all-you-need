# -*- coding: utf-8 -*-
"""冻结"原语料"的词表、训练集、验证集（必须在下载新类别之前跑）。

原因：
  corpora_thuc.load_thucnews() 读 data/THUCNews/*.jsonl，按文件名排序后拼接，
  验证集取 docs[-800:]。一旦新增 7 个类别文件，排序和 docs[-800:] 都会变，
  验证集就跟之前所有实验不可比了，而且词表会变（V 从 4002 变），
  导致旧 checkpoint 加载失败。

所以这里把"原语料"的一切固定下来：
  vocab.json      stoi/itos（V=4002）
  train_ids.npy   原训练集（4 个完整文件的 docs[:-800]）的编码
  val_ids.npy     原验证集（docs[-800:]）的编码
  orig_files.json 原语料用了哪些文件

之后新增语料一律用同一个 stoi 编码，再拼到 train_ids 后面。
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, os.path.join(HERE, "..", "train"))
import corpora_thuc  # noqa: E402

OUT = HERE
THUC = corpora_thuc.THUC_DIR


def main():
    files = sorted(glob.glob(os.path.join(THUC, "*.jsonl")))
    print("当前目录下的 .jsonl 文件（.part 不算）:")
    for f in files:
        print("  {}  {:.1f} MB".format(os.path.basename(f),
                                       os.path.getsize(f) / 1e6))
    if len(files) != 4:
        print("\n!! 期望 4 个文件（家居/彩票/时政/星座），实际 {}".format(len(files)))
        print("   如果已经下载了新类别，这个快照就不再是'原语料'了，请检查。")
        ans = input("   仍要继续？[y/N] ").strip().lower()
        if ans != "y":
            return

    docs = corpora_thuc.load_thucnews()
    tr, va = docs[:-800], docs[-800:]
    stoi, itos = corpora_thuc.build_char_vocab(tr, max_vocab=4000)
    print("\n篇数 {}  训练 {}  验证 {}".format(len(docs), len(tr), len(va)))
    print("训练字符 {:,}   验证字符 {:,}".format(
        sum(len(d) for d in tr), sum(len(d) for d in va)))
    print("词表 {}".format(len(itos)))

    tr_ids = corpora_thuc.encode_stream(tr, stoi)
    va_ids = corpora_thuc.encode_stream(va, stoi)
    print("训练 token {:,}   验证 token {:,}".format(len(tr_ids), len(va_ids)))
    unk = int((tr_ids == 1).sum())
    print("<unk> 占训练 {:.3f}%".format(unk / len(tr_ids) * 100))

    with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"stoi": stoi, "itos": itos}, f, ensure_ascii=False)
    np.save(os.path.join(OUT, "train_ids.npy"), tr_ids)
    np.save(os.path.join(OUT, "val_ids.npy"), va_ids)
    with open(os.path.join(OUT, "orig_files.json"), "w", encoding="utf-8") as f:
        json.dump([os.path.basename(p) for p in files], f, ensure_ascii=False)

    print("\n已保存: vocab.json / train_ids.npy / val_ids.npy / orig_files.json")
    print("文件大小:")
    for n in ("vocab.json", "train_ids.npy", "val_ids.npy", "orig_files.json"):
        p = os.path.join(OUT, n)
        print("  {}  {:.1f} MB".format(n, os.path.getsize(p) / 1e6))


if __name__ == "__main__":
    main()
