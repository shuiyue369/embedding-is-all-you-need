
import os, sys, torch, numpy as np
sys.path.insert(0, r'C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare')
import rescore
xs, ys = rescore.load_fixed_val()
print('xs', tuple(xs.shape), 'ys', tuple(ys.shape))
print('xs0', xs[0,:6].tolist(), 'ys0', ys[0,:6].tolist())
print('aligned?', torch.equal(ys[:, :-1], xs[:, 1:]))
model, ck, mc = rescore.build(os.path.join(rescore.RUNS,'diag_r1500','last.pt'))
print('iter', ck.get('iter'), 'mode', mc.get('self_obs'), 'training', model.training)
print('eval bs32', rescore.evaluate(model, xs, ys, bs=32))
print('eval bs64', rescore.evaluate(model, xs, ys, bs=64))
# per-batch 64
outs=[]
with torch.no_grad():
    for i in range(0,len(xs),64):
        x=xs[i:i+64].to('cuda'); y=ys[i:i+64].to('cuda')
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _,loss=model(x,y)
        outs.append(float(loss))
print('perbatch64 mean', float(np.mean(outs)), 'n', len(outs))
