import json, glob, os, statistics as st
for d in ("runs/final", "runs/longctx"):
    print("\n==", d)
    groups = {}
    for p in glob.glob(os.path.join(d, "*.json")):
        j = json.load(open(p, encoding="utf-8"))
        groups.setdefault(j["name"], []).append(j)
    base = groups.get("full", [])
    for name, rs in groups.items():
        b = [r["best_val"] for r in rs]; f = [r["final_val"] for r in rs]; t = [r["step_time_ms_median"] for r in rs]
        print(f"{name:10s} n={len(rs)} best={st.mean(b):.4f}+-{st.pstdev(b):.4f} final={st.mean(f):.4f} "
              f"ms={st.mean(t):.1f} params={rs[0]['params']} pairs={rs[0]['attention_pairs']} "
              f"flops={rs[0]['flops_per_token']/1e6:.3f}M")
    if base:
        print(f"full baseline: best={st.mean([r['best_val'] for r in base]):.4f} ms={st.mean([r['step_time_ms_median'] for r in base]):.1f}")
