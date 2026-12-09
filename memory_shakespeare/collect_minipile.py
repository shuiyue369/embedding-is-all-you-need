# -*- coding: utf-8 -*-
"""Collect the three MiniPile runs from the server and print a comparison table."""
import json

import ssh_lib

RUNS = [
    ("memory n=20 m=200 v2", "minipile_memory_n20_m200_v2", 5580746),
    ("memory (old, slow)", "minipile_memory_n20_m200", 5580746),
    ("FFN-B d=240 h=952", "minipile_ffn_d240_h952", 5579760),
    ("FFN-A d=400 h=51", "minipile_ffn_d400_h51", 5581200),
]


def main():
    c = ssh_lib.client()
    out = {}
    for label, name, params in RUNS:
        path = "/root/memlm/runs/%s/metrics.jsonl" % name
        try:
            o, _ = ssh_lib.run(c, "cat " + path)
        except Exception as exc:
            print("%-20s missing (%s)" % (label, exc))
            continue
        recs = [json.loads(line) for line in o.splitlines() if line.strip()]
        if not recs:
            print("%-20s no metrics yet" % label)
            continue
        best = min(recs, key=lambda r: r["val_loss"])
        last = recs[-1]
        out[name] = {"label": label, "params": params, "records": recs}
        print("%-20s step %5d/%d  val %.4f (ppl %6.2f)  best %.4f @%d  %.0fs  %.0fMB"
              % (label, last["step"], 20000, last["val_loss"], last["val_ppl"],
                 best["val_loss"], best["step"], last["elapsed_s"], last["peak_reserved_mb"]))
    with open("minipile_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    c.close()


if __name__ == "__main__":
    main()
