# -*- coding: utf-8 -*-
"""并发直下 nvidia 运行库轮子（pip 的下载器被限速，直连可以跑满带宽）。"""
import os
import re
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://pypi.tuna.tsinghua.edu.cn/simple/"
OUT = "/root/whls"

WANT = {
    "nvidia-cublas-cu12": "12.1.3.1",
    "nvidia-cudnn-cu12": "9.1.0.70",
    "nvidia-cuda-runtime-cu12": "12.1.105",
    "nvidia-cuda-nvrtc-cu12": "12.1.105",
    "nvidia-cuda-cupti-cu12": "12.1.105",
    "nvidia-cufft-cu12": "11.0.2.54",
    "nvidia-curand-cu12": "10.3.2.106",
    "nvidia-cusolver-cu12": "11.4.5.107",
    "nvidia-cusparse-cu12": "12.1.0.106",
    "nvidia-nccl-cu12": "2.21.5",
    "nvidia-nvtx-cu12": "12.1.105",
    "nvidia-nvjitlink-cu12": "12.1.105",
    "triton": "3.0.0",
}


def resolve(pkg, ver):
    html = urllib.request.urlopen(BASE + pkg + "/", timeout=60).read().decode()
    for href, fn in re.findall(r'href="([^"]+)"[^>]*>([^<]+\.whl)</a>', html):
        if ver in fn and "x86_64" in fn and "cp310" not in fn.replace("py3-", ""):
            if "py3-none" in fn or "cp310" in fn:
                return urllib.parse.urljoin(BASE + pkg + "/", href), fn
    # 退一步：任意匹配版本 + 平台
    for href, fn in re.findall(r'href="([^"]+)"[^>]*>([^<]+\.whl)</a>', html):
        if ver in fn and "x86_64" in fn:
            return urllib.parse.urljoin(BASE + pkg + "/", href), fn
    raise RuntimeError(f"{pkg}=={ver} 找不到 x86_64 轮子")


def download(url, path):
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    os.replace(tmp, path)
    return os.path.getsize(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    for pkg, ver in WANT.items():
        try:
            url, fn = resolve(pkg, ver)
            dst = os.path.join(OUT, fn)
            if os.path.exists(dst) and os.path.getsize(dst) > 1000:
                print(f"  已有 {fn}")
                continue
            jobs.append((pkg, url, dst))
        except Exception as e:
            print(f"  ✗ {pkg}: {e}")
    print(f"  待下载 {len(jobs)} 个文件，并发 6")

    def work(j):
        pkg, url, dst = j
        try:
            n = download(url, dst)
            print(f"  ✓ {os.path.basename(dst)}  {n/2**20:.0f} MB")
            return True
        except Exception as e:
            print(f"  ✗ {pkg}: {e}")
            return False

    with ThreadPoolExecutor(max_workers=6) as ex:
        ok = list(ex.map(work, jobs))
    print(f"  完成 {sum(ok)}/{len(jobs)}")


if __name__ == "__main__":
    main()
