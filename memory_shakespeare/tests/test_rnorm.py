import torch
import torch.nn.functional as F
import model50 as M


class SmallCfg:
    vocab_size = 65
    block_size = 32
    n_layer = 2
    n = 3
    N = 9
    n_channel = 2
    m = 7
    stride1 = 2
    stride2 = 2
    d_attn = 8
    n_head = 2
    head_dim = 4
    latent_hidden = 4
    rnorm = True
    dropout = 0.0

    @property
    def s(self):
        return (self.m - self.n) // self.stride1 + 1

    @property
    def qkv_dim(self):
        return 3 * self.d_attn

    def check(self):
        assert self.s == 3
        assert (self.m - self.s) // self.stride2 + 1 == self.n


cfg = SmallCfg()
cfg.check()
torch.manual_seed(0)
mem = M.ConvMemory50(cfg)
z = torch.randn(1, 4, cfg.N) * 5.0
out = mem(z, chunk_size=2, use_checkpoint=False)
rms = out.pow(2).mean(-1).sqrt()
print('output rms per token:', [round(v, 5) for v in rms.flatten().tolist()])
assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5), rms
print('rmsnorm output is unit-RMS per token: ok')

cfg2 = SmallCfg(); cfg2.rnorm = False
m1 = M.MemoryGPT50(cfg)
m2 = M.MemoryGPT50(cfg2)
n1 = sum(p.numel() for p in m1.parameters())
n2 = sum(p.numel() for p in m2.parameters())
print('params rnorm=%d  no-rnorm=%d  identical=%s' % (n1, n2, n1 == n2))
assert n1 == n2

idx = torch.randint(0, cfg.vocab_size, (1, 8))
out2 = m1(idx, chunk_size=2, use_checkpoint=True)
out2.square().mean().backward()
assert m1.blocks[0].memory.M1.grad is not None
print('rnorm gradient path ok')
