#!/bin/bash
python3 - <<'EOF'
import importlib.metadata as im
for r in im.requires("torch"):
    print(r)
EOF
