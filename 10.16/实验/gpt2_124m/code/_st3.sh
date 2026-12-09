#!/bin/bash
date -u
echo "--- 最后 4 行 ---"
tail -n 4 /root/exp/logs/r4rn_full.log
echo "--- 评估点 ---"
python3 - <<'EOF'
import json, os
p = "/root/exp/results/r4rn_full.jsonl"
if not os.path.exists(p):
    print("  还没有评估记录"); raise SystemExit
base = {47: 6.8478, 94: 6.3279, 141: 6.0331, 188: 5.8094, 235: 5.6026, 282: 5.4168, 329: 5.2699, 376: 5.1517, 423: 5.0624, 470: 5.0065, 517: 4.9765, 564: 4.9682, 572: 4.9681}
print("  step   r4rn_val   r4rn_ppl   行秩  余弦   r1_val   Δ(相对 r=1)")
for l in open(p, encoding="utf-8"):
    z = json.loads(l)
    if z.get("final"):
        print("  [final] val %.4f ppl %.2f tokens %.3fB" % (z["val_loss"], z["ppl"], z["tokens"]/1e9))
        continue
    s = z["step"]
    b = base.get(s)
    d = ("%+.4f" % (z["val_loss"] - b)) if b else "   —  "
    print("  %4d   %.4f   %8.2f   %.2f  %.3f   %s    %s" % (
        s, z["val_loss"], z["ppl"], z.get("row_effrank", 0), z.get("row_cos", 0),
        ("%.4f" % b) if b else "  —  ", d))
EOF
