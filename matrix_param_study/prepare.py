# -*- coding: utf-8 -*-
"""
Tiny Shakespeare -> char-level train.bin / val.bin / meta.pkl（nanoGPT 同款格式，90/10 划分）。

数据已经复制到 data/tinyshakespeare/；本脚本用于复现/校验：
  python prepare.py --out /tmp/check
"""

import argparse
import os
import pickle
import urllib.request

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
URL = ("https://ghproxy.net/https://raw.githubusercontent.com/karpathy/char-rnn/"
       "master/data/tinyshakespeare/input.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(BASE_DIR, "data", "tinyshakespeare", "input.txt"))
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "data", "tinyshakespeare"))
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(args.input):
        if not args.download:
            raise SystemExit("input.txt not found: %s (use --download)" % args.input)
        os.makedirs(os.path.dirname(args.input), exist_ok=True)
        print("downloading", URL)
        urllib.request.urlretrieve(URL, args.input)

    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read()
    print("length of text: %d characters" % len(text))

    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    print("vocab_size:", vocab_size)
    print("chars:", "".join(chars))

    data = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = int(len(data) * 0.9)
    train_ids, val_ids = data[:n], data[n:]
    os.makedirs(args.out, exist_ok=True)
    train_ids.tofile(os.path.join(args.out, "train.bin"))
    val_ids.tofile(os.path.join(args.out, "val.bin"))
    with open(os.path.join(args.out, "meta.pkl"), "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "stoi": stoi, "itos": itos}, f)
    print("train: %d tokens, val: %d tokens" % (len(train_ids), len(val_ids)))
    print("wrote to", args.out)


if __name__ == "__main__":
    main()
