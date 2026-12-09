import re
from pathlib import Path
import numpy as np

root = Path(r"C:\Users\34318\Desktop\embedding is all you need")
paths = {
    "new_sparse": root / "remote_diag/sparse_current.log",
    "old_sparse": root / "remote_audit/sparse_s101.log",
    "baseline": root / "remote_audit/r1.log",
    "matrix_r4": root / "remote_diag/r4.log",
}
curves = {}
for name, path in paths.items():
    text = path.read_text(encoding="utf-8")
    points = [(int(s), float(v)) for s, v in re.findall(r"step\s+(\d+) loss ([0-9.]+)", text)]
    curves[name] = dict(points)
    print(name, "last logged step", max(curves[name]))

print("\n100-step-window mean training loss ending at step")
headers = [800, 1000, 1140, 1400, 1600, 1800, 2000]
print("model".ljust(12), *(str(x).rjust(9) for x in headers))
for name, curve in curves.items():
    vals = []
    for end in headers:
        window = [v for s, v in curve.items() if end - 99 <= s <= end]
        vals.append(f"{np.mean(window):9.4f}" if window else " " * 9)
    print(name.ljust(12), *vals)

print("\nnew_sparse recent 100-step means")
curve = curves["new_sparse"]
for end in range(400, max(curve) + 1, 200):
    window = [v for s, v in curve.items() if end - 99 <= s <= end]
    if window:
        print(end, round(float(np.mean(window)), 5))
