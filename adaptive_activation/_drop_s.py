import csv
CSV = "results/sweep.csv"
rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
fields = ["run_id","phase","act","lr","seed","steps","warmup","best_val","diverged","seconds"]
kept = [r for r in rows if r["phase"] != "S"]
with open(CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in kept:
        w.writerow(r)
print("rows:", len(kept))
