"""Collapse results/*.json into one compact CSV + Markdown (a few KB)."""
import csv, glob, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
D, T, S, C = 512, 256, 4, 128

LABEL = {"std": "standard, mlp 2048", "std_h1152": "standard, mlp 1152 (param-matched)",
         "std_h1346": "standard, mlp 1346 (param-matched)",
         "axial_split": "axial, per-block proj", "axial_shared": "axial, shared proj",
         "axial_lean": "axial, shared + slot-MLP"}
ORDER = list(LABEL)

def macs(a):
    if a.startswith("std"):
        h = {"std_h1152": 1152, "std_h1346": 1346}.get(a, 2048)
        return 4 * (3 * D * D + D * D + T * D + 2 * D * h) + D * 65
    slot = 3 * C * C + C * C + 2 * S * C
    ctx = S * (3 * C * C + C * C) + S * T * C
    return 4 * (slot + ctx + (2 * D * 2048 if a != "axial_lean" else S * 2 * C * 512)) + D * 65

runs = {}
for p in glob.glob(os.path.join(RES, "*.json")):
    r = json.load(open(p, encoding="utf-8"))
    runs[r["arch"]] = r
archs = [a for a in ORDER if a in runs]
steps = [c["step"] for c in runs[archs[0]]["curve"]]

with open(os.path.join(RES, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["config", "label", "params", "macs_per_token", "ms_per_step",
                "tok_per_s", "wall_s", "final_val_loss", "best_val_loss"]
               + [f"val@{s}" for s in steps] + ["sample"])
    for a in archs:
        r = runs[a]
        c = {x["step"]: x["val_loss"] for x in r["curve"]}
        w.writerow([a, LABEL[a], r["params_total"], macs(a), round(r["step_time_ms"], 1),
                    round(r["tok_per_s"]), round(r["wall_s"], 1),
                    round(r["final_val_loss"], 4), round(r["best_val_loss"], 4)]
                   + [round(c[s], 4) for s in steps] + [r["sample"]])

lines = ["# axial block attention vs standard transformer — tiny shakespeare",
         "",
         "d=512, 4 layers, 4 heads, block 256, batch 32, 1200 steps, seed 1234, char-level (vocab 65).",
         "All runs share the same data order and LR schedule (6e-4 cosine, 100-step warmup).",
         "",
         "| config | params | MACs/token | ms/step | tok/s | val@1200 |",
         "|---|---|---|---|---|---|"]
for a in archs:
    r = runs[a]
    lines.append(f"| {LABEL[a]} | {r['params_total']/1e6:.2f}M | {macs(a)/1e6:.2f}M | "
                 f"{r['step_time_ms']:.1f} | {r['tok_per_s']/1e3:.1f}k | {r['final_val_loss']:.4f} |")
lines += ["", "## validation curve", "", "| step | " + " | ".join(LABEL[a] for a in archs) + " |",
          "|---|" + "---|" * len(archs)]
for i, s in enumerate(steps):
    lines.append(f"| {s} | " + " | ".join(f"{runs[a]['curve'][i]['val_loss']:.4f}" for a in archs) + " |")
open(os.path.join(RES, "summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[7:]))
print()
for f in ("summary.csv", "summary.md"):
    print(f, os.path.getsize(os.path.join(RES, f)), "bytes")
