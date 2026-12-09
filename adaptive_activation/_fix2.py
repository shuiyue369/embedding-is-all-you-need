import csv
CSV = "results/sweep.csv"
rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
fields = ["run_id","phase","act","lr","seed","steps","warmup","best_val","diverged","seconds"]
# 丢掉被 id 冲突污染的 stage G
kept = [r for r in rows if r["phase"] != "G"]
# 用单独占卡的复现值替代
for warm, val, sec in ((300, 1.5160, 381.3), (50, 1.6094, 347.5)):
    kept.append({"run_id": f"V|fourier_sigmoid|0.0095|1338|3000|w{warm}", "phase": "V",
                 "act": "fourier_sigmoid", "lr": 0.0095, "seed": 1338, "steps": 3000,
                 "warmup": warm, "best_val": val, "diverged": 0, "seconds": sec})
with open(CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in kept:
        w.writerow(r)
print("rows:", len(kept))
