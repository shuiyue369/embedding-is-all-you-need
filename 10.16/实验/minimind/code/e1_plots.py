# -*- coding: utf-8 -*-
"""E1 deliverable plots: per layer full activation / base+residual / derivative / pre-act histogram."""
import json, math, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from smallmodel import SmallLM
import act_train_small as ATS

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "E1_hat_v05"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(os.path.join(RES, "_ckpt_" + tag + ".pt"), map_location=dev, weights_only=False)
    m = SmallLM(6400, d=256, r=1, n_blocks=4, n_heads=4, n_kv=2, hd=64, inter=704, readout="res").to(dev)
    ATS.attach(m, 704, 64, 1.0, False, "hatd", "silu", "sym", 0.0, True, -0.5, 5.5, "equal", 0.05)
    m.load_state_dict(ck["model"])
    m.eval()
    va = np.load(os.path.join(DATA, "docs_mini_val.npy"))
    buf = [[] for _ in range(4)]
    def mk(i):
        def h(mod, inp, out):
            buf[i].append(out.detach().float().flatten()[::97].cpu().numpy())
        return h
    hs = [b.gate_proj.register_forward_hook(mk(i)) for i, b in enumerate(m.blocks)]
    with torch.no_grad():
        for s in range(0, 320, 16):
            ids = torch.as_tensor(np.asarray(va[s:s+16]), dtype=torch.long).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                m(ids[:, :-1])
    for h in hs:
        h.remove()

    x = np.linspace(-7, 6, 1200)
    fig, axes = plt.subplots(4, 4, figsize=(19, 12))
    for i, blk in enumerate(m.blocks):
        act = blk.act
        xt = torch.tensor(x, dtype=torch.float32, device=dev)
        with torch.no_grad():
            full = act(xt.view(1, 1, -1)).view(-1).cpu().numpy()
            v = act.v.detach().cpu().numpy().copy()
            act.v.zero_()
            base = act(xt.view(1, 1, -1)).view(-1).cpu().numpy()
            act.v.copy_(torch.tensor(v, dtype=torch.float32, device=dev))
        resid = full - base
        deriv = np.gradient(full, x)
        ax = axes[i][0]
        ax.plot(x, full, lw=1.4, label="E1 full")
        ax.plot(x, base, "--", lw=1.0, label="frozen base (D)")
        ax.axhline(0, color="k", lw=.5)
        ax.legend(fontsize=7)
        ax.set_title("L%d activation" % i)
        ax.grid(alpha=.25)
        ax = axes[i][1]
        ax.plot(x, resid, lw=1.2, color="C3")
        ax.axhline(0, color="k", lw=.5)
        ax.set_title("L%d residual r(x)" % i)
        ax.grid(alpha=.25)
        ax = axes[i][2]
        ax.plot(x, deriv, lw=1.2, color="C2")
        ax.axhline(0, color="k", lw=.5)
        ax.set_title("L%d derivative" % i)
        ax.grid(alpha=.25)
        ax = axes[i][3]
        z = np.concatenate(buf[i])
        ax.hist(z, bins=120, range=(-7, 6), color="C0", alpha=.8)
        ax.set_title("L%d pre-activation hist" % i)
        ax.grid(alpha=.25)
    plt.tight_layout()
    out = os.path.join(RES, "fig_e1.png")
    plt.savefig(out, dpi=120)
    print("saved", out)


if __name__ == "__main__":
    main()
