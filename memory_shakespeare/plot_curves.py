# -*- coding: utf-8 -*-
"""Two panels: small-scale (MiniPile 5.58M) and 124M scale vs the GPT-2 baseline."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- small scale: MiniPile, 5.58M params, 20k steps x 768 tok ----------
SMALL = {
 "5.8% memory":  [5.5965,2.2611,2.0413,1.9427,1.8860,1.8436,1.8103,1.7726,1.7451,1.7207,1.6950,1.6700,1.6428,1.6225,1.6007,1.5834,1.5651,1.5532,1.5490,1.5432,1.5405],
 "12.1% memory": [5.6418,2.2622,2.0208,1.9225,1.8608,1.8192,1.7835,1.7615,1.7321,1.7051,1.6792,1.6551,1.6307,1.6107,1.5874,1.5715,1.5526,1.5417,1.5346,1.5297,1.5283],
 "32.6% memory": [5.5971,2.2413,1.9750,1.8871,1.8213,1.7839,1.7454,1.7275,1.6918,1.6712,1.6395,1.6185,1.5881,1.5727,1.5490,1.5398,1.5210,1.5094,1.5035,1.4983,1.4960],
 "52.9% memory": [5.5253,2.2302,1.9498,1.8598,1.8010,1.7657,1.7376,1.7151,1.6784,1.6583,1.6312,1.6069,1.5845,1.5611,1.5431,1.5291,1.5117,1.4983,1.4921,1.4863,1.4847],
 "79.5% memory": [5.5727,2.2983,2.0251,1.9016,1.8143,1.7560,1.7197,1.6880,1.6613,1.6384,1.6173,1.5934,1.5659,1.5477,1.5315,1.5167,1.5009,1.4867,1.4809,1.4753,1.4736],
 "90.2% memory": [5.5454,2.3415,2.0792,1.9441,1.8610,1.7997,1.7523,1.7309,1.6857,1.6664,1.6414,1.6212,1.5906,1.5703,1.5555,1.5386,1.5202,1.5103,1.5039,1.4977,1.4950],
 "FFN baseline (d=240,h=952)": [5.5327,2.3855,2.1284,2.0226,1.9219,1.8599,1.8050,1.7705,1.7370,1.6997,1.6703,1.6449,1.6197,1.5928,1.5783,1.5566,1.5378,1.5277,1.5191,1.5137,1.5105],
}
tokens_small = [i * 768 for i in range(20001)][::1000] + [19999 * 768]

fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

ax = axes[0]
for name, vals in SMALL.items():
    xs = [i * 768 for i in range(len(vals))]
    xs[-1] = 19999 * 768
    style = dict(lw=2.4, color="black", ls="--") if name.startswith("FFN") else dict(lw=1.6)
    ax.plot([x / 1e6 for x in xs], vals, label=name, **style)
ax.set_xlabel("tokens seen (millions)")
ax.set_ylabel("validation loss")
ax.set_title("MiniPile, 5.58M params, 20k steps: memory share sweep")
ax.set_ylim(1.455, 1.60)
ax.set_xlim(0, 15.6)
ax.grid(alpha=.3)
ax.legend(fontsize=8)

# ---------- 124M scale ----------
curves = json.load(open("runs/curves_124m.json"))
ax = axes[1]
b = curves["gpt2_baseline_124m"]
ax.plot([p[0] / 1e9 for p in b], [p[1] for p in b], lw=2.4, color="black", label="GPT-2 baseline 124.7M")
s = curves["s39_2ch_124m"]
ax.plot([p[0] / 1e9 for p in s], [p[1] for p in s], lw=2.0, color="#d95f02",
        label="ConvMemory 2ch stride39 (stopped 2.37B)")
f = curves["4ch_124m"]
ax.plot([p[0] / 1e9 for p in f], [p[1] for p in f], lw=2.4, color="#1b9e77",
        marker="o", ms=4, label="ConvMemory 4ch 50/50 (running)")
for key, lab, c in (("A_s39_200m", "stride39 200M run", "#bbbbbb"),
                    ("B_s24_200m", "stride24 200M run", "#888888")):
    d = curves[key]
    ax.plot([p[0] / 1e9 for p in d], [p[1] for p in d], lw=1.0, color=c, alpha=.8, label=lab)
ax.set_xlabel("tokens seen (billions)")
ax.set_ylabel("validation loss")
ax.set_title("124M scale on FineWeb: ConvMemory vs GPT-2")
ax.grid(alpha=.3)
ax.legend(fontsize=8)
ax.set_xlim(0, 10.2)
ax.set_ylim(3.2, 4.8)
for t, lab in ((1.0, "1B"), (2.0, "2B")):
    ax.axvline(t, color="#cccccc", lw=.8, ls=":")
ax.annotate("baseline 3.673 @2B", xy=(2.0, 3.673), xytext=(2.4, 3.55),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=.7, color="black"))
ax.annotate("2ch 3.851 @2.29B", xy=(2.29, 3.889), xytext=(3.2, 4.15),
            fontsize=8, color="#d95f02",
            arrowprops=dict(arrowstyle="->", lw=.7, color="#d95f02"))

fig.tight_layout()
fig.savefig("runs/curves_small_and_124m.png", dpi=130)
print("saved runs/curves_small_and_124m.png")
