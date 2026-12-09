# -*- coding: utf-8 -*-
"""测多个镜像的可用性与下载速度，找最快的那个。

对每个镜像请求同一个 1MB 左右的范围，测吞吐。
"""
import time
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
PATH = ("datasets/PoetryMTEB/ChineseClassicalPoetryDatabase/resolve/main/"
        "corpus/data-00000-of-00001.parquet")

MIRRORS = [
    "https://hf-mirror.com",
    "https://hf-api.gitee.com",
    "https://huggingface.sukaka.top",
    "https://hf.renj.io",
    "https://huggingface.siliconflow.cn",
    "https://modelscope.cn",
]


def probe(base):
    url = f"{base}/{PATH}"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            got = 0
            while got < (1 << 20):          # 只读 1MB 测速度
                c = r.read(1 << 16)
                if not c:
                    break
                got += len(c)
            dt = max(time.time() - t0, 1e-6)
            total = int(r.headers.get("Content-Length") or 0)
            return True, got, dt, total
    except Exception as e:
        return False, 0, time.time() - t0, f"{type(e).__name__}: {str(e)[:50]}"


print(f"{'镜像':<42}{'结果':<10}{'读取MB':>9}{'秒':>7}{'MB/s':>9}{'总大小MB':>11}")
for m in MIRRORS:
    ok, got, dt, extra = probe(m)
    if ok:
        print(f"{m:<42}{'OK':<10}{got/1e6:>9.2f}{dt:>7.1f}"
              f"{got/1e6/dt:>9.2f}{extra/1e6:>11.1f}")
    else:
        print(f"{m:<42}{'FAIL':<10}{'-':>9}{dt:>7.1f}{'-':>9}{str(extra):>11}")
