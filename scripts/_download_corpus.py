# -*- coding: utf-8 -*-
"""下载 PoetryMTEB/ChineseClassicalPoetryDatabase 的 corpus 分片（180MB）。

本机 curl/PowerShell 出不了网，只能用 python。
"""
import os
import sys
import time
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
URL = ("https://hf-mirror.com/datasets/PoetryMTEB/"
       "ChineseClassicalPoetryDatabase/resolve/main/corpus/"
       "data-00000-of-00001.parquet")
OUT = (r"C:\Users\34318\Desktop\embedding is all you need\datasets"
       r"\classical_poetry_965k.parquet")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) > 1_000_000:
        print(f"已存在，跳过下载：{OUT} "
              f"({os.path.getsize(OUT)/1e6:.1f} MB)", flush=True)
        return
    req = urllib.request.Request(URL, headers={"User-Agent": UA})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        print(f"开始下载 总大小 {total/1e6:.1f} MB", flush=True)
        got = 0
        with open(OUT + ".part", "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if got % (20 << 20) < (1 << 20):
                    print(f"  {got/1e6:7.1f} MB  "
                          f"({100*got/max(total,1):5.1f}%)  "
                          f"{time.time()-t0:.0f}s", flush=True)
    os.replace(OUT + ".part", OUT)
    print(f"完成 {os.path.getsize(OUT)/1e6:.1f} MB -> {OUT} "
          f"用时 {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
