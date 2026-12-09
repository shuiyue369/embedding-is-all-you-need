# -*- coding: utf-8 -*-
"""从服务器拉取各 r 的结果 jsonl，生成 r=1 vs r=2 对照表。

关键点：不同阶段的 cosine 调度长度不同，**跨阶段不能按同 token 比较**，
只能比各自达到的最优值（"模型上限"口径）。所以表格按阶段分开。
"""
import json
import os
import subprocess

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
OUTDIR = os.path.join(ROOT, "10.16", "spec", "results", "server")
KEY = os.path.join(os.environ["TEMP"], "dsh_ssh", "srv.pem")
HOST = "root@101.96.226.200"

FILES = {
    "r1_300M": "/root/exp/results/upper_r1.jsonl",
    "r2_300M": "/root/exp/results/upper_r2.jsonl",
    "r1_long": "/root/exp/results/long_r1.jsonl",
    "r2_long": "/root/exp/results/long_r2.jsonl",
}
STAGES = [
    ("阶段 A：300M 预算（cosine 按 18310 步展开）", "r1_300M", "r2_300M"),
    ("阶段 B：长训 1.2B 预算（cosine 按 73242 步展开）", "r1_long", "r2_long"),
]


def scp(remote, local):
    cmd = ["scp", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
           "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
           "-o", "ConnectTimeout=15", f"{HOST}:{remote}", local]
    return subprocess.run(cmd, capture_output=True, text=True).returncode == 0


def load(path):
    if not os.path.exists(path):
        return {}
    d = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            z = json.loads(line)
        except Exception:
            continue
        d[z["tokens"]] = z
    return d


def fmt(v, spec):
    return "-" if v is None else format(v, spec)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    got = {}
    for name, remote in FILES.items():
        local = os.path.join(OUTDIR, name + ".jsonl")
        if scp(remote, local):
            got[name] = load(local)
            print(f"  拉取 {name}: {len(got[name])} 点")
        else:
            got[name] = {}
            print(f"  {name}: 服务器无此文件")

    L = ["# r=1 vs r=2 结果对照（自动生成）", "",
         "评估集 524,288 token，top-5 标准误约 **0.14pp**（差异需 >0.28pp 才算显著）。", "",
         "> 不同阶段的 cosine 调度长度不同，**跨阶段不能按同 token 比较**，"
         "只能比各自达到的最优值。", ""]

    for title, k1, k2 in STAGES:
        r1, r2 = got.get(k1) or {}, got.get(k2) or {}
        L.append(f"## {title}")
        L.append("")
        if not r1 and not r2:
            L.append("（暂无数据）")
            L.append("")
            continue
        L.append("| token(M) | r=1 val | r=2 val | Δval | r=1 ppl | r=2 ppl "
                 "| r=1 top5 | r=2 top5 | Δtop5 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for t in sorted(set(r1) | set(r2)):
            a, b = r1.get(t), r2.get(t)
            dv = (b["val_loss"] - a["val_loss"]) if (a and b) else None
            d5 = ((b["top5"] - a["top5"]) * 100) if (a and b) else None
            L.append(
                f"| {t/1e6:.1f} "
                f"| {fmt(a and a['val_loss'], '.4f')} "
                f"| {fmt(b and b['val_loss'], '.4f')} "
                f"| {fmt(dv, '+.4f')} "
                f"| {fmt(a and a['ppl'], '.2f')} "
                f"| {fmt(b and b['ppl'], '.2f')} "
                f"| {fmt(a and a['top5']*100, '.2f')+'%' if a else '-'} "
                f"| {fmt(b and b['top5']*100, '.2f')+'%' if b else '-'} "
                f"| {fmt(d5, '+.2f')+'pp' if d5 is not None else '-'} |")
        both = [(t, r1[t], r2[t]) for t in sorted(set(r1) & set(r2))]
        if both:
            neg = sum(1 for _, a, b in both if b["val_loss"] < a["val_loss"])
            tail = both[-5:]
            md = sum(b["val_loss"] - a["val_loss"] for _, a, b in tail) / len(tail)
            m5 = sum(b["top5"] - a["top5"] for _, a, b in tail) / len(tail) * 100
            L += ["", f"**可比点 {len(both)} 个：r=2 更优 {neg} 个，"
                      f"r=1 更优 {len(both)-neg} 个。**",
                  f"最近 {len(tail)} 点平均：Δval {md:+.4f}、Δtop5 {m5:+.2f}pp"]
        L.append("")

    L += ["## 各模型迄今最优（跨阶段 = “模型上限”口径）", ""]
    for nm, keys in (("r=1", ("r1_300M", "r1_long")),
                     ("r=2", ("r2_300M", "r2_long"))):
        rows = [z for k in keys for z in (got.get(k) or {}).values()]
        if not rows:
            L.append(f"- **{nm}**：暂无")
            continue
        best = min(rows, key=lambda z: z["val_loss"])
        last = max(rows, key=lambda z: z["tokens"])
        L.append(f"- **{nm}**：最优 val {best['val_loss']:.4f} / "
                 f"ppl {best['ppl']:.2f} / top5 {best['top5']*100:.2f}% "
                 f"（在 {best['tokens']/1e6:.1f}M token）；"
                 f"最新 {last['tokens']/1e6:.1f}M → val {last['val_loss']:.4f}")

    out = os.path.join(ROOT, "10.16", "spec", "对照表_r1_vs_r2.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
