
import json, os
p=r'C:\Users\34318\Desktop\embedding is all you need\nanogpt_shakespeare\runs\rescore.json'
z={x['run']:x for x in json.load(open(p,encoding='utf-8'))}
print('keys', list(z))
for k in ['diag_r1500','so_temp_r1500']:
    print(k, 'has diag', 'diag' in z[k], 'keys', list(z[k]))
    if 'diag' in z[k]: print('  layers', len(z[k]['diag']['layers']))
print('npz files:', [f for f in os.listdir(os.path.dirname(p)) if f.endswith('.npz')][:20])
