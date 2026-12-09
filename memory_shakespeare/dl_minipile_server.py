# -*- coding: utf-8 -*-
"""Download MiniPile on the server: resolve the CDN redirect, then fetch chunks in parallel."""
import os
import shutil
import subprocess
import threading
import time

OUT = "/root/data/minipile"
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
CHUNK = 16 * 1024 * 1024
THREADS = 8


def curl(args, timeout=600):
    return subprocess.run(["curl", "-L", "-s", "--noproxy", "*", "-A", UA,
                           "--max-time", str(timeout)] + args, capture_output=True)


def resolve(url):
    r = curl(["-I", url], timeout=60)
    loc = None
    for line in r.stdout.decode("latin-1").splitlines():
        if line.lower().startswith("location:"):
            loc = line.split(":", 1)[1].strip()
    return loc or url


def size_of(url):
    r = curl(["-I", url], timeout=60)
    sizes = []
    for line in r.stdout.decode("latin-1").splitlines():
        if line.lower().startswith("content-length:"):
            try:
                sizes.append(int(line.split(":")[1].strip()))
            except ValueError:
                pass
    sizes = [s for s in sizes if s > 0]
    return max(sizes) if sizes else 0


def download(name):
    url = resolve(HOST + name)
    path = os.path.join(OUT, name)
    size = size_of(url)
    if size <= 0:
        print("[size?] " + name, flush=True)
        return False
    if os.path.exists(path) and os.path.getsize(path) == size:
        print("[skip] " + name, flush=True)
        return True
    ranges = [(s, min(s + CHUNK - 1, size - 1)) for s in range(0, size, CHUNK)]
    ids = list(range(len(ranges)))
    per = (len(ids) + THREADS - 1) // THREADS
    groups = [ids[i:i + per] for i in range(0, len(ids), per)]
    t0 = time.time()

    def worker(chunk_ids):
        for idx in chunk_ids:
            s, e = ranges[idx]
            p = os.path.join(OUT, "_c%05d" % idx)
            for attempt in range(4):
                r = curl(["-r", "%d-%d" % (s, e), "-o", p, url])
                if r.returncode == 0 and os.path.exists(p) and os.path.getsize(p) == e - s + 1:
                    break
                time.sleep(1 + attempt)
            else:
                raise RuntimeError("chunk failed " + name + " " + str(idx))

    threads = [threading.Thread(target=worker, args=(g,)) for g in groups]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    with open(path, "wb") as out:
        for idx in ids:
            p = os.path.join(OUT, "_c%05d" % idx)
            with open(p, "rb") as f:
                shutil.copyfileobj(f, out, 4 * 1024 * 1024)
            os.remove(p)
    dt = time.time() - t0
    print("[ok] %s %.0f MB %.0f s %.1f MB/s" % (name, size / 1e6, dt, size / 1e6 / dt), flush=True)
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in SHARDS:
        try:
            download(name)
        except Exception as exc:
            print("[FAIL] %s %s" % (name, exc), flush=True)
    total = sum(os.path.getsize(os.path.join(OUT, n)) for n in SHARDS
                if os.path.exists(os.path.join(OUT, n)))
    print("DONE %.2f GB" % (total / 1e9), flush=True)


if __name__ == "__main__":
    main()
