# -*- coding: utf-8 -*-
"""稳健下载器：HTTP Range 断点续传 + 多次重试 + 可选代理。

hf-mirror 单连接很慢且会中途断流，所以：
  · 用 Range 从已下载的字节处继续，不重头来
  · 每次失败等几秒重连，最多重试 N 次
  · 每 8MB 打印一次进度

代理：优先用 --proxy 参数，其次读环境变量 HTTPS_PROXY / https_proxy。
例如: python _download_corpus2.py --proxy http://127.0.0.1:7890
"""
import argparse
import os
import sys
import time
import urllib.error
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
URL = ("https://hf-mirror.com/datasets/PoetryMTEB/"
       "ChineseClassicalPoetryDatabase/resolve/main/corpus/"
       "data-00000-of-00001.parquet")
OUT = (r"C:\Users\34318\Desktop\embedding is all you need\datasets"
       r"\classical_poetry_965k.parquet")
PART = OUT + ".part"
EXPECT = 180_559_406          # 已知文件大小
MAX_RETRY = 400
CHUNK = 1 << 20


def apply_proxy(proxy):
    if not proxy:
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if proxy:
        op = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
        urllib.request.install_opener(op)
        print(f"使用代理: {proxy}", flush=True)
    else:
        print("未使用代理（如很慢，用 --proxy http://127.0.0.1:端口）",
              flush=True)


def total_size(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA},
                                 method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("Content-Length") or EXPECT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="", help="如 http://127.0.0.1:10808")
    ap.add_argument("--url", default=URL, help="下载 URL")
    ap.add_argument("--keep-part", action="store_true",
                    help="保留已有 .part 续传（默认删除重下，避免交错写坏）")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT) and os.path.getsize(OUT) == EXPECT:
        print(f"已完成: {OUT}", flush=True)
        return
    if os.path.exists(PART) and not args.keep_part:
        n = os.path.getsize(PART)
        os.remove(PART)
        print(f"已删除旧 .part ({n/1e6:.1f} MB)，从头下", flush=True)
    apply_proxy(args.proxy)
    print(f"URL: {args.url}", flush=True)
    try:
        total = total_size(args.url)
    except Exception as e:
        total = EXPECT
        print(f"HEAD 失败({type(e).__name__})，用已知大小 {total}", flush=True)
    print(f"目标 {total/1e6:.1f} MB -> {OUT}", flush=True)

    retry = 0
    t0 = time.time()
    last_report = 0
    while retry < MAX_RETRY:
        have = os.path.getsize(PART) if os.path.exists(PART) else 0
        if have >= total:
            break
        hdr = {"User-Agent": UA}
        if have:
            hdr["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(URL, headers=hdr)
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    print(f"  服务器不支持断点(status={r.status})，重头下",
                          flush=True)
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab"
                with open(PART, mode) as f:
                    while True:
                        c = r.read(CHUNK)
                        if not c:
                            break
                        f.write(c)
                        have += len(c)
                        if have - last_report >= (8 << 20):
                            last_report = have
                            el = max(time.time() - t0, 1e-6)
                            print(f"  {have/1e6:7.1f}/{total/1e6:.1f} MB "
                                  f"({100*have/total:5.1f}%)  "
                                  f"{el:.0f}s  均速 "
                                  f"{(have-(os.path.getsize(PART)-have))/1e6/el:.2f} MB/s",
                                  flush=True)
        except Exception as e:
            retry += 1
            time.sleep(min(2 + retry * 0.5, 15))
            if retry % 10 == 0:
                print(f"  重试 {retry} 次 ({type(e).__name__})  已下 "
                      f"{have/1e6:.1f} MB", flush=True)
            continue
    have = os.path.getsize(PART) if os.path.exists(PART) else 0
    if have >= total:
        os.replace(PART, OUT)
        print(f"完成 {os.path.getsize(OUT)/1e6:.1f} MB -> {OUT} "
              f"用时 {time.time()-t0:.0f}s  重试 {retry} 次", flush=True)
    else:
        print(f"未完成：{have/1e6:.1f}/{total/1e6:.1f} MB，重试 {retry} 次",
              flush=True)


if __name__ == "__main__":
    main()
