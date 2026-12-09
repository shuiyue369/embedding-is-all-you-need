# -*- coding: utf-8 -*-
"""E1 same-checkpoint ablations: A full / B no-residual / C smoothed / D shifted."""
import json, math, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smallmodel import SmallLM
from official_train import eval_docs, PAD, IGN, VOCAB
import act_train_small as ATS

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")


def gauss_smooth(v, sig, delta):
    K = len(v)
    if sig <= 0:
        return v.copy()
    half = int(min(K - 1, math.ceil(3 * sig / delta)))
    j = np.arange(-half, half + 1)
    ker = np.exp(-0.5 * (j * delta / sig) ** 2)
    ker = ker / ker.sum()
    pad = np.concatenate([np.zeros(half), v, np.zeros(half)])
    return np.convolve(pad, ker, mode="valid")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "E1_hat_v05"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(RES, "_ckpt_" + tag + ".pt"), map_location=dev, weights_only=False)
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    m = SmallLM(VOCAB, d=256, r=1, n_blocks=4, n_heads=4, n_kv=2, hd=64, inter=704, readout="res").to(dev)
    ATS.attach(m, 704, 64, 1.0, False, "hatd", "silu", "sym", 0.0, True, -0.5, 5.5, "equal", 0.05)
    m.load_state_dict(ck["model"])
    m.eval()
    K = m.blocks[0].act.K
    lo = m.blocks[0].act.lo
    hi = m.blocks[0].act.hi
    delta = (hi - lo) / (K - 1)
    v0 = [b.act.v.detach().cpu().numpy().copy() for b in m.blocks]
    print("ckpt step %s  K=%d  range [%.1f,%.1f]  delta=%.4f" % (ck.get("step"), K, lo, hi, delta))

    def setv(vs):
        for b, v in zip(m.blocks, vs):
            with torch.no_grad():
                b.act.v.copy_(torch.tensor(v, dtype=torch.float32, device=dev))

    def ev(vs):
        setv(vs)
        return eval_docs(m, va, dev, maxb=120)[0]

    rows = []
    base = ev(v0)
    rows.append(("A 完整", base))
    print("A full              val %.4f  ppl %.3f" % (base, math.exp(base)))
    vB = ev([np.zeros(K) for _ in range(4)])
    rows.append(("B 去残差", vB))
    print("B no-residual       val %.4f  ppl %.3f   d %+0.4f" % (vB, math.exp(vB), vB - base))
    sm2 = None
    for mult in (1, 2, 4):
        sm = [gauss_smooth(v, mult * delta, delta) for v in v0]
        if mult == 2:
            sm2 = sm
        vv = ev(sm)
        rows.append(("C smooth %dD" % mult, vv))
        print("C smooth %dD (%0.3f)  val %.4f  ppl %.3f   d %+0.4f" % (mult, mult * delta, vv, math.exp(vv), vv - base))
    high = [v0[i] - sm2[i] for i in range(4)]
    shifts = [5, 11, 17, -7, -15]
    ds = []
    for s in shifts:
        vs = [sm2[i] + np.roll(high[i], s) for i in range(4)]
        vv = ev(vs)
        ds.append(vv)
        print("D shift %+3d knots   val %.4f  ppl %.3f   d %+0.4f" % (s, vv, math.exp(vv), vv - base))
    print("D mean val %.4f  d %+0.4f  (range %+0.4f .. %+0.4f)" % (
        float(np.mean(ds)), float(np.mean(ds) - base), float(min(ds) - base), float(max(ds) - base)))
    print("")
    print("spike stats (sigma=2D reference)")
    for i, v in enumerate(v0):
        lo_v = gauss_smooth(v, 2 * delta, delta)
        hi_v = v - lo_v
        print("  L%d |v|max=%.3f  high max=%.3f  high rms=%.4f" % (
            i, float(np.abs(v).max()), float(np.abs(hi_v).max()), float(np.sqrt((hi_v ** 2).mean()))))
    out = {"tag": tag, "step": ck.get("step"), "A": float(base), "B": float(vB),
           "shifts": shifts, "D": [float(x) for x in ds],
           "rows": [[n, float(v)] for n, v in rows]}
    with open(os.path.join(RES, "e1_ablation.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("saved results/e1_ablation.json")


if __name__ == "__main__":
    main()
