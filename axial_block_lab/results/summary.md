# axial block attention vs standard transformer — tiny shakespeare

d=512, 4 layers, 4 heads, block 256, batch 32, 1200 steps, seed 1234, char-level (vocab 65).
All runs share the same data order and LR schedule (6e-4 cosine, 100-step warmup).

| config | params | MACs/token | ms/step | tok/s | val@1200 |
|---|---|---|---|---|---|
| standard, mlp 2048 | 12.76M | 13.14M | 81.3 | 100.8k | 1.5092 |
| standard, mlp 1152 (param-matched) | 9.09M | 9.47M | 66.7 | 122.8k | 1.5126 |
| axial, per-block proj | 9.87M | 10.26M | 125.1 | 65.5k | 1.6423 |
| axial, shared proj | 9.08M | 10.26M | 120.2 | 68.2k | 1.6325 |
| axial, shared + slot-MLP | 1.22M | 3.97M | 103.7 | 79.0k | 1.8648 |

## validation curve

| step | standard, mlp 2048 | standard, mlp 1152 (param-matched) | axial, per-block proj | axial, shared proj | axial, shared + slot-MLP |
|---|---|---|---|---|---|
| 150 | 2.3500 | 2.3709 | 2.4604 | 2.4715 | 2.4710 |
| 300 | 1.9065 | 1.9293 | 2.2535 | 2.2853 | 2.3430 |
| 450 | 1.7262 | 1.7354 | 2.0668 | 2.1159 | 2.2056 |
| 600 | 1.6229 | 1.6385 | 1.9179 | 1.9273 | 2.0603 |
| 750 | 1.5541 | 1.5629 | 1.7960 | 1.7897 | 1.9811 |
| 900 | 1.5234 | 1.5329 | 1.7175 | 1.7088 | 1.9286 |
| 1050 | 1.5153 | 1.5156 | 1.6670 | 1.6595 | 1.8872 |
| 1200 | 1.5092 | 1.5126 | 1.6423 | 1.6325 | 1.8648 |
