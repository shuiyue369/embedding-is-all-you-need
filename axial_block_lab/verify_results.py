import glob, json, os
RES = r"C:\Users\34318\Desktop\embedding is all you need\axial_block_lab\results"
ok = True
for p in sorted(glob.glob(os.path.join(RES, "*.json"))):
    r = json.load(open(p, encoding="utf-8"))
    need = {"arch", "seed", "steps", "params_total", "curve", "final_val_loss",
            "best_val_loss", "wall_s", "tok_per_s", "step_time_ms", "sample"}
    miss = need - set(r)
    c = r["curve"]
    good = (not miss and len(c) >= 8 and abs(c[-1]["val_loss"] - r["final_val_loss"]) < 1e-9
            and len(r["sample"]) > 100)
    ok &= good
    print(f"{os.path.basename(p):26s} {'OK ' if good else 'BAD'} pts={len(c):2d} "
          f"final={r['final_val_loss']:.4f} best={r['best_val_loss']:.4f} "
          f"params={r['params_total']/1e6:.2f}M sample={len(r['sample'])}ch"
          + ("" if not miss else f" MISSING={miss}"))
print("\nALL COMPLETE" if ok else "\nPROBLEM")
