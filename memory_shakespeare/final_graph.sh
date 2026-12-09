#!/bin/bash
tail -3 /root/memlm/train_graph.log
echo "--- curve ---"
python3 - <<'EOF'
import json
recs = [json.loads(l) for l in open("/root/memlm/runs/minipile_memory_n14_m794_s12_graph/metrics.jsonl") if l.strip()]
print(" ".join("%d:%.4f" % (r["step"], r["val_loss"]) for r in recs))
EOF
