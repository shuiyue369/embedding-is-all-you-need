# -*- coding: utf-8 -*-
"""Convert MiniPile parquet shards into raw byte corpora."""
import glob
import os
import time

import pyarrow.parquet as pq

SRC = "/root/data/minipile"
OUT = "/root/data"


def convert(pattern, out_path):
    files = sorted(glob.glob(os.path.join(SRC, pattern)))
    t0 = time.time()
    total = 0
    with open(out_path, "wb") as f:
        for path in files:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=512, columns=["text"]):
                for text in batch.column("text").to_pylist():
                    b = text.encode("utf-8", "replace")
                    f.write(b)
                    f.write(b"\n\n")
                    total += len(b) + 2
            print("  %s -> %.2f GB so far (%.0f s)" % (os.path.basename(path), total / 1e9,
                                                       time.time() - t0), flush=True)
    print("[done] %s %.2f GB in %.0f s" % (out_path, total / 1e9, time.time() - t0), flush=True)


if __name__ == "__main__":
    convert("train-*.parquet", os.path.join(OUT, "minipile_train.bin"))
    convert("validation-*.parquet", os.path.join(OUT, "minipile_val.bin"))
    convert("test-*.parquet", os.path.join(OUT, "minipile_test.bin"))
