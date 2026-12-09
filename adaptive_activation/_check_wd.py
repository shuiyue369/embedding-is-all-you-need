import math, torch
from model import GPT, GPTConfig

cfg = GPTConfig(block_size=256, vocab_size=65, n_layer=4, n_head=4, n_embd=128, bias=False,
                act="fourier_tanh",
                act_kwargs=dict(n_terms=8, half_period=math.pi, per_channel=True,
                                learnable_amp_shared=True, learnable_dc=True, learnable_gain=True))
m = GPT(cfg)

decay, no_decay = [], []
for n, p in m.named_parameters():
    (decay if p.dim() >= 2 and n.split(".")[-1] not in ("phase", "coef", "dc", "gain")
     else no_decay).append((n, p))

print("decay group   :", len(decay), "tensors")
print("no_decay group:", len(no_decay), "tensors")
print("\nshape params inside decay group (should be EMPTY):")
bad = [n for n, p in decay if n.split(".")[-1] in ("phase", "coef", "dc", "gain")]
print("  ", bad if bad else "none")
print("\nshape params inside no_decay group:")
for n, p in no_decay:
    if n.split(".")[-1] in ("phase", "coef", "dc", "gain"):
        print(f"   {n:40s} shape={tuple(p.shape)}")
