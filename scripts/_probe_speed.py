# -*- coding: utf-8 -*-
"""对比 hf-mirror 与 huggingface 官方（走代理）的下载速度，选快的那个。"""
import time
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
PATH = ("datasets/PoetryMTEB/ChineseClassicalPoetryDatabase/resolve/main/"
        "corpus/data-00000-of-00001.parquet")
PROXY = "http://127.0.0.1:10808"
SOURCES = {
    "hf-mirror(代理)": f"https://hf-mirror.com/{PATH}",
    "huggingface官方(代理)": f"https://huggingface.co/{PATH}",
    "hf-mirror(直连)": f"https://hf-mirror.com/{PATH}",
}


def probe(name, url, use_proxy):
    handlers = [urllib.request.ProxyHandler(
        {"http": PROXY, "https": PROXY})] if use_proxy else \
        [urllib.request.ProxyHandler({})]
    op = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Range": "bytes=0-4194303"})
    t0 = time.time()
    try:
        with op.open(req, timeout=30) as r:
            got = 0
            while got < (4 << 20):
                c = r.read(1 << 16)
                if not c:
                    break
                got += len(c)
            dt = max(time.time() - t0, 1e-6)
            return got / 1e6 / dt, got / 1e6, dt
    except Exception as e:
        return None, type(e).__name__, str(e)[:50]


print(f"{'源':<24}{'MB/s':>9}{'读取MB':>10}{'秒':>7}")
best = None
for name, url in SOURCES.items():
    up = "(代理)" in name
    mbps, got, dt = probe(name, url, up)
    if mbps:
        print(f"{name:<24}{mbps:>9.2f}{got:>10.2f}{dt:>7.1f}")
        if best is None or mbps > best[1]:
            best = (name, mbps, url, up)
    else:
        print(f"{name:<24}{'FAIL':>9}{str(got):>10}{str(dt)[:20]:>7}")
print()
if best:
    print(f"最快: {best[0]}  {best[1]:.2f} MB/s")
    print(f"URL : {best[2]}")
    print(f"PROXY={'http://127.0.0.1:10808' if best[3] else '不用'}")
