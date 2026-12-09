import math, torch
from model import GPT, GPTConfig

base = dict(block_size=64, vocab_size=65, n_layer=2, n_head=2, n_embd=32, dropout=0.0, bias=False)

def mk(**kw):
    return GPT(GPTConfig(**{**base, **kw}))

m0 = mk(act="fourier_leaky_relu", act_kwargs={"n_terms": 8, "half_period": math.pi, "per_channel": True})
m1 = mk(act="fourier_leaky_relu", act_kwargs={"n_terms": 8, "half_period": math.pi, "per_channel": True, "learnable_amp": True})
m2 = mk(act="fourier_tanh", act_kwargs={"n_terms": 8, "half_period": math.pi, "per_channel": True},
        act_per_block=["fourier_tanh", "fourier_relu"])
print("phase only      :", f"{m0.num_parameters():,}", "act params", f"{m0.activation_params():,}")
print("amp+phase       :", f"{m1.num_parameters():,}", "act params", f"{m1.activation_params():,}")
print("per-block bases :", f"{m2.num_parameters():,}", [type(b.mlp.act).__name__ for b in m2.transformer.h])

x = torch.randint(0, 65, (2, 32))
for name, m in (("amp+phase", m1), ("per-block", m2)):
    logits, loss = m(x, x) if False else m(x)
    print(f"{name}: forward ok, logits {tuple(logits.shape)}")

# 初始化等价性：幅度是 Parameter 时，初值仍应等于截断级数
act = m1.transformer.h[0].mlp.act
xs = torch.linspace(-2, 2, 401)
with torch.no_grad():
    y = act(xs.view(-1, 1).repeat(1, 128))[:, 0]
import torch.nn.functional as F
ref = F.leaky_relu(xs, 0.01)
print("init vs leaky_relu  max|err| =", float((y - ref).abs().max()))
