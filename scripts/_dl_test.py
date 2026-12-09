# -*- coding: utf-8 -*-
"""最小化测试：走代理完整下载，打印真实异常。"""
import time
import traceback
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
PROXY = "http://127.0.0.1:10808"
URL = ("https://huggingface.co/datasets/PoetryMTEB/"
       "ChineseClassicalPoetryDatabase/resolve/main/corpus/"
       "data-00000-of-00001.parquet")
OUT = (r"C:\Users\34318\Desktop\embedding is all you need\datasets"
       r"\_dl_test.bin")

op = urllib.request.build_opener(
    urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))
req = urllib.request.Request(URL, headers={"User-Agent": UA})
t0 = time.time()
got = 0
try:
    with op.open(req, timeout=60) as r:
        print(f"status={r.status} len={r.headers.get('Content-Length')}",
              flush=True)
        with open(OUT, "wb") as f:
            while True:
                c = r.read(1 << 20)
                if not c:
                    break
                f.write(c)
                got += len(c)
                if got % (20 << 20) < (1 << 20):
                    el = time.time() - t0
                    print(f"  {got/1e6:7.1f} MB  {el:.0f}s  "
                          f"{got/1e6/el:.3f} MB/s", flush=True)
    print(f"完成 {got/1e6:.1f} MB  {time.time()-t0:.0f}s", flush=True)
except Exception as e:
    print(f"异常 {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()
    print(f"已写 {got/1e6:.1f} MB", flush=True)
