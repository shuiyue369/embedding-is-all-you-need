# -*- coding: utf-8 -*-
"""Download the full MiniPile parquet set through hf-mirror with parallel range requests."""
import os
import shutil
import subprocess
import sys
import threading
import time

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "data", "minipile")
HOST = "https://hf-mirror.com/datasets/JeanKaddour/minipile/resolve/main/data/"
UA = "Mozilla/5.0"

SHARDS = [
    "train-00000-of-00012-6fbcb5acda05b3c0.parquet",
    "train-00001-of-00012-2bb9d088068a84c9.parquet",
    "train-00002-of-00012-efb6c8de04272068.parquet",
    "train-00003-of-00012-47006e5a888a9324.parquet",
    "train-00004-of-00012-a6a94a0207e8e96c.parquet",
    "train-00005-of-00012-d255c96cd87a0aa7.parquet",
    "train-00006-of-00012-89040916c30140e6.parquet",
    "train-00007-of-00012-239b43e016d4ac92.parquet",
    "train-00008-of-00012-3273ba93936ad8ef.parquet",
    "train-00009-of-00012-0b640f47936d940a.parquet",
    "train-00010-of-00012-d266658ccbfa0537.parquet",
    "train-00011-of-00012-aec474909333c631.parquet",
    "validation-00000-of-00001-a2192e61a091cecb.parquet",
    "test-00000-of-00001-010a6231c4b54d31.parquet",
]

CHUNK = 8 * 1024 * 1024
THREADS = 8


def curl(args, timeout=180):
    return subprocess.run(["curl.exe", "-L", "-s", "-A", UA, "--max-time", str(timeout)] + args,
                          capture_output=True)



def resolve_cdn(url):
    """The mirror answers with a 302 to the real CDN; download from there directly."""
    r = curl(["-I", url])
    loc = None
    for line in r.stdout.decode("latin-1").splitlines():
        if line.lower().startswith("location:"):
            loc = line.split(":", 1)[1].strip()
    return loc or url


def remote_size(url):
    r = curl(["-I", url])
    sizes = []
    for line in r.stdout.decode("latin-1").splitlines():
        if line.lower().startswith("content-length:"):
            try:
                sizes.append(int(line.split(":")[1].strip()))
            except ValueError:
                pass
    sizes = [s for s in sizes if s > 0]
    if sizes:
        return max(sizes)
    r = curl(["-r", "0-0", "-D", "-", "-o", os.devnull, url])
    for line in r.stdout.decode("latin-1").splitlines():
        if line.lower().startswith("content-range:"):
            return int(line.split("/")[-1].strip())
    return 0


def download(name):
    url = HOST + name
    path = os.path.join(OUT, name)
    url = resolve_cdn(url)
    size = remote_size(url)
    if size <= 0:
        print("[size unknown] %s" % name, flush=True)
        return False
    if os.path.exists(path) and os.path.getsize(path) == size:
        print("[skip] %s %.1f MB" % (name, size / 1e6), flush=True)
        return True
    parts = []
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    lock = threading.Lock()
    state = {"done": 0, "t0": time.time()}

    def worker(chunk_ids):
        for idx in chunk_ids:
            s, e = ranges[idx]
            p = os.path.join(OUT, "_chunk_%05d" % idx)
            for attempt in range(4):
                r = curl(["-r", "%d-%d" % (s, e), "-o", p, url], timeout=600)
                if r.returncode == 0 and os.path.exists(p) and os.path.getsize(p) == e - s + 1:
                    break
                time.sleep(2 * (attempt + 1))
            else:
                raise RuntimeError("chunk %d failed for %s" % (idx, name))
            with lock:
                state["done"] += e - s + 1

    ids = list(range(len(ranges)))
    per = (len(ids) + THREADS - 1) // THREADS
    groups = [ids[i:i + per] for i in range(0, len(ids), per)]
    threads = [threading.Thread(target=worker, args=(g,)) for g in groups]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    with open(path, "wb") as out:
        for idx in ids:
            p = os.path.join(OUT, "_chunk_%05d" % idx)
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 1024 * 1024)
            os.remove(p)
    dt = time.time() - state["t0"]
    got = os.path.getsize(path)
    print("[ok] %s %.1f MB in %.0f s (%.2f MB/s)" % (name, got / 1e6, dt, got / 1e6 / dt), flush=True)
    return got == size


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(OUT):
        if name.startswith("_chunk_") or name.endswith(".bin") and name.startswith("t_"):
            os.remove(os.path.join(OUT, name))
    t0 = time.time()
    ok = True
    for name in SHARDS:
        if not download(name):
            ok = False
    total = 0
    for n in SHARDS:
        p = os.path.join(OUT, n)
        if os.path.exists(p):
            total += os.path.getsize(p)
    print("%s total %.2f GB in %.1f min" % ("DONE" if ok else "PARTIAL",
                                            total / 1e9, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
