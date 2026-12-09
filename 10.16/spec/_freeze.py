# -*- coding: utf-8 -*-
"""冻结正在运行的脚本：生成逐字节副本 + sha 记录 + FROZEN.md，并复制工作副本 v2。"""
import datetime
import hashlib
import os
import shutil

BASE = r"10.16\spec"
PAIRS = [("models/rowmodel_spec.py", "models/FROZEN_v1_rowmodel_spec.py"),
         ("train/train_spec.py", "train/FROZEN_v1_train_spec.py")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def main():
    recs = []
    for src, dst in PAIRS:
        s = os.path.join(BASE, src)
        d = os.path.join(BASE, dst)
        h = sha(s)
        body = open(s, encoding="utf-8").read()
        hdr = (
            "# -*- coding: utf-8 -*-\n"
            "# ================= 冻结副本 DO NOT EDIT =================\n"
            "# 这是**当前正在运行**的脚本的逐字节副本，仅用于回溯。\n"
            f"# 源文件     : {src}\n"
            f"# sha256[:16]: {h}\n"
            f"# 冻结时间   : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n"
            "# ========================================================\n"
        )
        open(d, "w", encoding="utf-8").write(hdr + body)
        recs.append((src, dst, h))
        print(f"冻结 {src} -> {dst}  sha={h}")

    shutil.copy2(os.path.join(BASE, "models/rowmodel_spec.py"),
                 os.path.join(BASE, "models/rowmodel_spec_v2.py"))
    print("工作副本 -> models/rowmodel_spec_v2.py")

    md = [
        "# 冻结说明（FROZEN）",
        "",
        f"生成时间：{datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "## 正在运行的任务",
        "",
        "5 block 深度对照（THUCNews, vocab 4000, batch 32, 82M token, RoPE=ON, "
        "row_init=orth）",
        "",
        "- `train_spec.py --r 1` 跑完后自动接 `--r 4`",
        "- 日志：`logs/_r1_b5.txt`、`logs/_r4_b5.txt`",
        "- 结果：`results/train_spec.jsonl`",
        "",
        "## 禁止修改（这些就是正在跑的）",
        "",
    ]
    for src, dst, h in recs:
        md.append(f"- `{src}` — sha256[:16] `{h}`（副本 `{dst}`）")
    md += [
        "",
        "## 可以修改",
        "",
        "- `models/rowmodel_spec_v2.py` — 从 v1 复制的工作副本，供下一轮实验使用",
        "",
        "## 注意",
        "",
        "训练期间**不要在同一张卡上跑其他 GPU 任务**。",
        "之前一次就是因为探测 batch 时申请 4.82GB > 4.29GB，把 CUDA context 弄崩，",
        "连带正在跑的训练一起死掉（日志只剩表头）。",
        "所有验证脚本一律用 CPU 跑。",
    ]
    open(os.path.join(BASE, "FROZEN.md"), "w", encoding="utf-8").write("\n".join(md))
    print("已写 FROZEN.md")


if __name__ == "__main__":
    main()
