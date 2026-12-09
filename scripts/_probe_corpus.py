# -*- coding: utf-8 -*-
"""探测可用的外部语料（本机 python 能出网，curl/PowerShell 不能）。"""
import json
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def fetch(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout)


CANDIDATES = [
    "PoetryMTEB/ChineseClassicalPoetryDatabase",
    "liwu/MNBVC",
    "modelscope/chinese-poetry-collection",
    "TieLu/wikipedia-zh-cn",
    "wikimedia/wikipedia",
    "shibing624/medical",
    "BAAI/IndustryCorpus2",
]

for name in CANDIDATES:
    url = f"https://hf-mirror.com/api/datasets/{name}"
    try:
        j = json.load(fetch(url))
        print(f"=== {j.get('id')} ===")
        di = (j.get("cardData") or {}).get("dataset_info") or {}
        cfgs = di.get("configs") or []
        if not cfgs:
            print("   (无 dataset_info，看 siblings)")
        for cfg in cfgs:
            print(f"   config={cfg.get('config_name')}  "
                  f"size={cfg.get('dataset_size')}  "
                  f"download={cfg.get('download_size')}")
            for s in (cfg.get("splits") or []):
                print(f"      split={s.get('name')}  "
                      f"examples={s.get('num_examples')}  "
                      f"bytes={s.get('num_bytes')}")
        sib = [s["rfilename"] for s in (j.get("siblings") or [])]
        print(f"   文件数={len(sib)}")
        for f in sib[:12]:
            print(f"      {f}")
        print(f"   下载量={j.get('downloads')}  likes={j.get('likes')}")
    except Exception as e:
        print(f"=== {name} === FAIL {type(e).__name__}: {str(e)[:80]}")
    print()
