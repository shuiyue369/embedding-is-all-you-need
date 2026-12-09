import json

for f in ("r3", "r4"):
    d = json.load(open("/root/exp/results/diag_%s_full.json" % f))
    pn = d["param_norms"]
    extra = pn.get("Bp", 0) + pn.get("n1g", 0) + pn.get("n2g", 0) + pn.get("bq", 0) + pn.get("bk", 0) + pn.get("bv", 0)
    print("  %s  step %3d  原样 %.4f  退化 %.4f  行参数贡献 %+.4f   行参数总范数 %.1f"
          % (f, d["step"], d["loss_raw"], d["loss_degenerate"],
             d["loss_raw"] - d["loss_degenerate"], extra))
