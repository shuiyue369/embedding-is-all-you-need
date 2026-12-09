
import numpy as np, os
R=r'C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare\runs'
for arm in ['diag_r1500','so_temp_r1500','ctrl_temp_r1500']:
    print('==',arm)
    for L in range(4):
        p=os.path.join(R,'%s_L%d.npz'%(arm,L))
        if not os.path.exists(p): continue
        z=np.load(p); a=z['alpha']; e=z['entropy']
        print(' L%d alpha shape %s mean %.5f std %.5f min %.4f max %.4f | ent %.3f'%(L,a.shape,a.mean(),a.std(),a.min(),a.max(),e.mean()))
        if a.shape[-1]==1 and a.shape[0]==1:
            pass
