"""Reproduce the earlier uniform-attention ablation on the qk0.02 checkpoints."""
import math
import torch
import torch.nn.functional as F
import ts_patch_shuffle as S
from ts_patch import Cfg, Model

dev = 'cuda'
cfg = Cfg()
cfg.qk_init = 0.02
cfg.qk_center = False

for seed in (1337, 1338, 1339):
    torch.manual_seed(1337)
    m = Model(cfg, 'on').to(dev)
    m.load_state_dict(torch.load('runs_ts_patch/patchon_s%d_best.pt' % seed,
                                 map_location='cpu', weights_only=False)['model'])
    m.eval()
    vn = S.val(m, 'normal')
    vu = S.val(m, 'uniform')
    vs = S.val(m, 'shuffle')
    print('qk0.02 s%d normal %.4f | uniform %+.4f | shuffled %+.4f'
          % (seed, vn, vu - vn, vs - vn))
