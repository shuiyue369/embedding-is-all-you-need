
import torch, sys, os
sys.path.insert(0, r'C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare')
from model import attention_row_stats
T=8
idx=torch.arange(T)
causal=idx[None,:]<=idx[:,None]
a=torch.ones(1,1,T,T).tril(); a=a/a.sum(-1,keepdim=True)
feats,ent=attention_row_stats(a,causal,4)
print('causal',causal.int())
print('a row 3',a[0,0,3])
print('feats row 3',feats[0,0,3])
print('mean feats',feats.mean(dim=(0,2)))
# check dist
dist=(idx[None,:]-idx[:,None]).clamp(min=0).float()/max(T-1,1)
print('dist',dist)
print('mean dist row 3', (a[0,0,3]*dist[3]).sum())
