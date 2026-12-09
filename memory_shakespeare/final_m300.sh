#!/bin/bash
tail -3 /root/memlm/train_m300.log
echo "--- curve ---"
python3 - <<'EOF'
import json
for name in ("minipile_memory_n20_m300_s6",):
    recs = [json.loads(l) for l in open("/root/memlm/runs/%s/metrics.jsonl" % name) if l.strip()]
    print(name, " ".join("%d:%.4f" % (r["step"], r["val_loss"]) for r in recs))
EOF
