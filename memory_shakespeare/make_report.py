"""Generate the morning report table from the run logs (no fabrication)."""
import glob
import os
import re

BASE = '/root/convmem'


def parse(path):
    pts, fin = {}, None
    if not os.path.exists(path):
        return pts, fin
    for line in open(path):
        m = re.search(r'step (\d+)/(\d+) \| (?:main|train) ([0-9.]+).*?val ([0-9.]+)', line)
        if m:
            pts[int(m.group(1))] = float(m.group(4))
        f = re.search(r'FINAL (\S+) \| val ([0-9.]+)', line)
        if f:
            fin = float(f.group(2))
    return pts, fin


def running(name):
    import subprocess
    out = subprocess.run(['pgrep', '-f', name], capture_output=True, text=True)
    return out.returncode == 0


ARMS = [
    ('w2_clean', 'clean Wide-2 (30M, aborted early)'),
    ('w2_aux', 'aux 0.1'),
    ('w2_spatial', 'spatial latent 3x3'),
    ('w2_topk', 'topk 0.1'),
    ('w2_featpass', 'featpass'),
    ('w2_auxspatial', 'aux 0.1 + spatial'),
]
g30, fin30 = parse(os.path.join(BASE, 'runs_depth', 'gpt2_30m.out'))
g60, fin60 = parse(os.path.join(BASE, 'runs_depth', 'gpt2_60m.out'))
c60, finc60 = parse(os.path.join(BASE, 'runs_w2', 'w2_combo_60m.out'))

lines = []
lines.append('# Morning report (generated from logs)')
lines.append('')
lines.append('## 30M arms vs matched-schedule GPT-2')
lines.append('')
lines.append('| arm | step 500 | 1000 | 1500 | 2000 | 2500 | 3000 | 3500 | FINAL |')
lines.append('|---|---|---|---|---|---|---|---|---|')
gp = [g30.get(s) for s in (500, 1000, 1500, 2000, 2500, 3000, 3500)]
lines.append('| GPT-2 4L (30M sched) | ' + ' | '.join(('%.4f' % v) if v else '-' for v in gp) + ' | %.4f |' % (fin30 or float('nan')))
for name, desc in ARMS:
    pts, fin = parse(os.path.join(BASE, 'runs_w2', name + '.out'))
    if not pts:
        lines.append('| %s | - | - | - | - | - | - | - | - |' % desc)
        continue
    row = [('%.4f' % pts[s]) if s in pts else '-' for s in (500, 1000, 1500, 2000, 2500, 3000, 3500)]
    tail = ('%.4f' % fin) if fin else ('running' if running(name) else 'aborted')
    lines.append('| %s | %s | %s |' % (desc, ' | '.join(row), tail))
lines.append('')
lines.append('## 60M confirmation')
lines.append('')
lines.append('| step | GPT-2 4L (60M sched) | combo aux+spatial (60M) |')
lines.append('|---|---|---|')
for s in sorted(set(list(g60) + list(c60))):
    a = ('%.4f' % g60[s]) if s in g60 else '-'
    b = ('%.4f' % c60[s]) if s in c60 else '-'
    lines.append('| %d | %s | %s |' % (s, a, b))
lines.append('')
lines.append('FINAL GPT-2 60M: %s' % (('%.4f' % fin60) if fin60 else 'running/absent'))
lines.append('FINAL combo 60M: %s' % (('%.4f' % finc60) if finc60 else 'running/absent'))
out = os.path.join(BASE, 'MORNING_REPORT.md')
open(out, 'w').write('\n'.join(lines))
print('\n'.join(lines))
