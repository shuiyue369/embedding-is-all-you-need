import json, os
base = r"C:\Users\34318\Desktop\embedding is all you need\memory_shakespeare"
runs = ["baseline", "memory", "probe_L8_m281", "probe_n6_m222"]
for r in runs:
    d = os.path.join(base, "runs", r)
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    recs = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"), encoding="utf-8") if l.strip()]
    best = min(recs, key=lambda x: x["val_loss"])
    last = recs[-1]
    print(r)
    print("  params", cfg["n_params"])
    print("  model", cfg["model_config"])
    print("  steps", last["step"] + 1, "time_s %.1f" % last["elapsed_s"], "tokens", last["tokens_seen"])
    print("  best_val %.4f @%d  final_val %.4f  ppl %.4f" % (best["val_loss"], best["step"], last["val_loss"], last["val_ppl"]))
    print("  peak_alloc %.1f MB  peak_reserved %.1f MB" % (last["peak_alloc_mb"], last["peak_reserved_mb"]))
    print("  evals:", ["%d:%.4f" % (x["step"], x["val_loss"]) for x in recs])
