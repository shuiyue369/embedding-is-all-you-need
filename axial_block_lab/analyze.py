"""Collect results, print a table, draw the comparison figure."""
import glob, json, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
D, T, S, C = 512, 256, 4, 128

LABEL = {
    "std":          "standard, mlp 2048  (12.8M)",
    "std_h1152":    "standard, mlp 1152  (9.1M) param-matched",
    "axial_split":  "axial, per-block proj  (9.9M)",
    "axial_shared": "axial, shared proj  (9.1M)",
    "axial_lean":   "axial, shared + slot-MLP  (1.2M)",
}
COLOR = {"std": "#1f77b4", "std_h1152": "#17becf", "axial_split": "#ff7f0e",
         "axial_shared": "#2ca02c", "axial_lean": "#d62728"}

def macs(arch):
    if arch.startswith("std"):
        h = {"std_h1152": 1152, "std_h1346": 1346}.get(arch, 2048)
        return 4 * (3 * D * D + D * D + T * D + 2 * D * h) + D * 65
    slot = 3 * C * C + C * C + 2 * S * C
    ctx = S * (3 * C * C + C * C) + S * T * C
    mlp = 2 * D * 2048 if arch != "axial_lean" else S * 2 * C * 512
    return 4 * (slot + ctx + mlp) + D * 65

def main():
    runs = {os.path.basename(p).rsplit("_s", 1)[0]: json.load(open(p, encoding="utf-8"))
            for p in glob.glob(os.path.join(RES, "*.json"))}
    order = [a for a in LABEL if a in runs]
    print(f"{'config':12s} {'params':>8s} {'MACs/tok':>9s} {'ms/step':>8s} "
          f"{'tok/s':>9s} {'wall':>6s} {'val@600':>8s} {'val@1200':>9s}")
    for a in order:
        r = runs[a]
        c = {x["step"]: x["val_loss"] for x in r["curve"]}
        print(f"{a:12s} {r['params_total']/1e6:8.2f} {macs(a)/1e6:9.2f} "
              f"{r['step_time_ms']:8.1f} {r['tok_per_s']/1e3:9.1f} "
              f"{r['wall_s']:5.0f}s {c.get(600, float('nan')):8.4f} "
              f"{r['final_val_loss']:9.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for a in order:
        r = runs[a]
        st = [x["step"] for x in r["curve"]]
        vl = [x["val_loss"] for x in r["curve"]]
        el = [x["elapsed_s"] / 60 for x in r["curve"]]
        axes[0].plot(st, vl, "-o", ms=3, color=COLOR[a], lw=1.8, label=LABEL[a])
        axes[1].plot(el, vl, "-o", ms=3, color=COLOR[a], lw=1.8, label=LABEL[a])
    axes[0].set_xlabel("optimizer step"); axes[1].set_xlabel("wall-clock minutes")
    for ax in axes:
        ax.set_ylabel("validation loss (nats/char)"); ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5); ax.set_ylim(1.4, 2.6)
    axes[0].set_title("equal tokens seen (16.4M chars/step... 8192 tok/step)")
    axes[1].set_title("equal wall-clock (RTX 500 Ada laptop, 4 GB)")
    fig.suptitle("tiny-shakespeare char-level | d=512, 4 layers, block 256, batch 32, 1200 steps")
    fig.tight_layout()
    out = os.path.join(HERE, "comparison.png")
    fig.savefig(out, dpi=130)
    print("wrote", out)

if __name__ == "__main__":
    main()
