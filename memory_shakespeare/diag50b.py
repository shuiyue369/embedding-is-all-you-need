import math
import torch
import torch.nn.functional as F
import model50 as M
from data import SequentialFineweb

ck = torch.load('/root/convmem/runs50b/run1/last.pt', map_location='cpu', weights_only=False)
cfg = M.Config50B()
torch.manual_seed(1337)
model = M.MemoryGPT50(cfg)
model.load_state_dict(ck['model'])
model = model.cuda().eval()
print('checkpoint step', ck.get('step'))

ds = SequentialFineweb('/root/data/fineweb10B', 512, rank=0, world_size=1)
x, _ = ds.sample(2)
x = x.cuda()

print('layer | gamma | ||attn_branch||/||x|| | ||mem_branch||/||u|| | ||u||/||x||')
with torch.no_grad():
    h = model.token_embedding(x) + model.position_embedding(torch.arange(x.shape[1], device='cuda'))[None]
    for li, blk in enumerate(model.blocks):
        a = blk.attn(blk.ln_attn(h))
        u = h + model.eta_attn * a
        r = blk.memory(blk.ln_mem(u), chunk_size=256, use_checkpoint=False)
        m = model.eta_mem * blk.gamma * r
        print('L%d | %.3f | %.3f | %.3f | %.3f'
              % (li, blk.gamma.item(),
                 (model.eta_attn * a).norm().item() / h.norm().item(),
                 m.norm().item() / u.norm().item(),
                 u.norm().item() / h.norm().item()))
        h = u + m
    print('final LN output norm: %.2f' % model.ln_f(h).norm().item())
