# -*- coding: utf-8 -*-
"""定位下载失败的 HTTP 状态码。"""
import time
import urllib.error
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
PROXY = "http://127.0.0.1:10808"
URLS = {
    "官方 resolve(原样)":
        "https://huggingface.co/datasets/PoetryMTEB/"
        "ChineseClassicalPoetryDatabase/resolve/main/corpus/"
        "data-00000-of-00001.parquet",
    "官方 + ?download=true":
        "https://huggingface.co/datasets/PoetryMTEB/"
        "ChineseClassicalPoetryDatabase/resolve/main/corpus/"
        "data-00000-of-00001.parquet?download=true",
    "镜像 resolve":
        "https://hf-mirror.com/datasets/PoetryMTEB/"
        "ChineseClassicalPoetryDatabase/resolve/main/corpus/"
        "data-00000-of-00001.parquet",
}
op = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))

for name, u in URLS.items():
    for method in ("HEAD", "GET"):
        req = urllib.request.Request(
            u, headers={"User-Agent": UA}, method=method)
        t0 = time.time()
        try:
            with op.open(req, timeout=30) as r:
                got = 0
                if method == "GET":
                    got = len(r.read(1 << 16))
                print(f"{name:<22}{method:<5} OK  status={r.status}  "
                      f"len={r.headers.get('Content-Length')}  "
                      f"读={got}  {time.time()-t0:.1f}s")
        except urllib.error.HTTPError as e:
            body = b""
            try:
                body = e.read()[:120]
            except Exception:
                pass
            print(f"{name:<22}{method:<5} HTTPError {e.code} {e.reason}  "
                  f"body={body[:100]!r}")
        except Exception as e:
            print(f"{name:<22}{method:<5} {type(e).__name__}: "
                  f"{str(e)[:70]}")
