# -*- coding: utf-8 -*-
"""检查历史 r=4 / r=8 运行：是否正常学习？行秩如何？"""
import glob
import json
import os

D = os.path.join("10.16", "spec", "results")


def main():
    for f in sorted(glob.glob(os.path.join(D, "*.jsonl"))):
        nm = os.path.basename(f)
        rows = []
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                z = json.loads(line)
            except Exception:
                continue
            if "val_loss" in z and "tokens" in z:
                rows.append(z)
        if not rows:
            continue
        g = {}
        for z in rows:
            g.setdefault(z.get("tag", nm), []).append(z)
        print(f"--- {nm} ---")
        for tag, rs in g.items():
            rs.sort(key=lambda z: z["tokens"])
            a, b = rs[0], rs[-1]
            drop = a["val_loss"] - b["val_loss"]
            verdict = "正常学习" if drop > 0.5 else ("学习缓慢" if drop > 0.1 else "几乎没学")
            print(f"   {tag:<40} {len(rs):>2}点  "
                  f"{a['tokens']/1e6:6.1f}M {a['val_loss']:.4f} -> "
                  f"{b['tokens']/1e6:6.1f}M {b['val_loss']:.4f}  "
                  f"降 {drop:+.4f}  [{verdict}]")


if __name__ == "__main__":
    main()
