# -*- coding: utf-8 -*-
"""流式下载 THUCNews 类别（边下边写盘，带进度，支持断点续传）。

用法：
  python dl_thuc.py --cats 体育,科技,娱乐
"""
import argparse
import os
import sys
import time
import urllib.request

BASE = "https://hf-mirror.com/datasets/Tongjilibo/THUCNews/resolve/main/"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DST = os.path.join(ROOT, "data", "THUCNews")
os.makedirs(DST, exist_ok=True)


def download(cat, retries=5):
    """cat 形如 '体育'；实际文件名是 '体育.jsonl'（之前漏了后缀导致 404）"""
    name = cat if cat.endswith(".jsonl") else cat + ".jsonl"
    enc = urllib.parse.quote(name)
    url = BASE + enc
    out = os.path.join(DST, name)
    part = out + ".part"
    for attempt in range(1, retries + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url)
        req.add_header("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)")
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                total = int(r.headers.get("Content-Length", 0)) + have
                mode = "ab" if have else "wb"
                t0 = time.time()
                last = 0.0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)      # 1 MB
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        el = time.time() - t0
                        if el - last > 3 or el < 1:
                            last = el
                            mb = have / 1e6
                            sp = mb / max(el, 1e-6)
                            pct = 100.0 * have / total if total else 0
                            eta = (total - have) / max(sp * 1e6, 1) / 60
                            print(f"  {cat}: {mb:7.1f} MB ({pct:5.1f}%) "
                                  f"{sp:5.2f} MB/s  ETA {eta:5.1f} min", flush=True)
            os.replace(part, out)
            print(f"  {cat}: 完成 {os.path.getsize(out)/1e6:.1f} MB", flush=True)
            return True
        except Exception as e:
            print(f"  {cat}: 第 {attempt} 次失败 ({type(e).__name__}: {e})", flush=True)
            time.sleep(3)
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cats", default="体育,科技,娱乐")
    a = ap.parse_args()
    ok = []
    for c in a.cats.split(","):
        if download(c):
            ok.append(c)
    print(f"\n完成 {len(ok)}/{len(a.cats.split(','))}: {ok}", flush=True)
