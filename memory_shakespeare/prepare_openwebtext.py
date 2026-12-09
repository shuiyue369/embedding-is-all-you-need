# -*- coding: utf-8 -*-
"""Prepare OpenWebText (the public GPT-2 training set) as flat binary token files.

Mirrors nanoGPT's prepare.py, but streams parquet shards so it never holds the
whole 40 GB corpus in RAM.

usage:
  python prepare_openwebtext.py --out /root/data/owt --tokenizer gpt2 --workers 16
  python prepare_openwebtext.py --out /root/data/owt --tokenizer bytes

outputs: <out>/train.bin, <out>/val.bin, <out>/meta.json
  gpt2  -> uint16 ids (vocab 50257)
  bytes -> uint8 ids (vocab 256)
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pyarrow.parquet as pq

SRC = "/root/data/openwebtext"


def encode_batch(texts, tokenizer):
    if tokenizer == "gpt2":
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        ids = []
        for t in texts:
            ids.extend(enc.encode_ordinary(t))
            ids.append(50256)          # <|endoftext|>
        return np.asarray(ids, dtype=np.uint16)
    out = []
    for t in texts:
        out.extend(t.encode("utf-8", "replace"))
        out.extend(b"\n\n")
    return np.asarray(out, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--out", default="/root/data/owt")
    ap.add_argument("--tokenizer", choices=["gpt2", "bytes"], default="gpt2")
    ap.add_argument("--val_docs", type=int, default=20000)
    ap.add_argument("--limit_docs", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    if not files:
        raise SystemExit("no parquet under %s" % args.src)

    train_path = os.path.join(args.out, "train.bin")
    val_path = os.path.join(args.out, "val.bin")
    seen = 0
    t0 = time.time()
    with open(train_path, "wb") as ftr, open(val_path, "wb") as fva:
        for path in files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
                texts = batch.column("text").to_pylist()
                for i, text in enumerate(texts):
                    arr = encode_batch([text], args.tokenizer)
                    if seen < args.val_docs:
                        fva.write(arr.tobytes())
                    else:
                        ftr.write(arr.tobytes())
                    seen += 1
                if seen % 20000 < 1024:
                    el = time.time() - t0
                    print("%d docs | %.2f GB | %.0f doc/s"
                          % (seen, (os.path.getsize(train_path) + os.path.getsize(val_path)) / 1e9,
                             seen / max(el, 1e-9)), flush=True)
                if args.limit_docs and seen >= args.limit_docs:
                    break
            if args.limit_docs and seen >= args.limit_docs:
                break
    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": 50257 if args.tokenizer == "gpt2" else 256,
        "dtype": "uint16" if args.tokenizer == "gpt2" else "uint8",
        "val_docs": args.val_docs,
        "train_bytes": os.path.getsize(train_path),
        "val_bytes": os.path.getsize(val_path),
        "docs": seen,
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
