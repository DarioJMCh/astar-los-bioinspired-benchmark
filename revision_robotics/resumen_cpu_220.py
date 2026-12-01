#!/usr/bin/env python3
"""E7 (R1-3/R2-3): resumen de cpu_220.csv (A, muestreo) y cpu_220_exacto.csv (B, exacto).
CPU secuencial en un núcleo, 220 consultas, rep 0. Por método: mediana de CPU, cociente por consulta frente a A*+LOS
(mediana con IC 95 % por bootstrap de consultas, B = 5000), cociente agregado (suma/suma), y el mismo cociente
solo en las 22 q0 (lo que se publicó) frente a las 198 q1–q9."""
import os as _os_root
def _via_root():
    d = _os_root.environ.get('VIA_ROOT') or _os_root.path.dirname(_os_root.path.abspath(__file__))
    while not _os_root.path.exists(_os_root.path.join(d, '.via_root')):
        p = _os_root.path.dirname(d)
        if p == d:
            raise RuntimeError('repository root (.via_root) not found; set VIA_ROOT')
        d = p
    return d
ROOT = _via_root()
import csv, collections
import numpy as np
H = ROOT + '/revision_robotics'
rng = np.random.default_rng(20261129)
out = []
for tag, f in (('A muestreo', 'cpu_220.csv'), ('B exacto', 'cpu_220_exacto.csv')):
    c = collections.defaultdict(dict)
    for r in csv.DictReader(open(f'{H}/{f}')):
        c[(r['esquema'], r['metodo'])][(r['map'], r['query'])] = float(r['cpu_s'])
    los = c[('det', 'A*+LOS')]; Q = sorted(los)
    out.append(f'=== {tag}: A*+LOS mediana {np.median(list(los.values())):.3f} s, total {sum(los.values()):.0f} s')
    out.append(f"  {'esq':4}{'método':17}{'CPU med s':>10}{'×LOS med':>9}{'IC95':>16}{'×LOS suma':>10}{'×LOS q0':>9}{'×LOS q1-9':>10}")
    for (esq, m), d in sorted(c.items(), key=lambda t: (t[0][0] != 'det', t[0][0], t[0][1])):
        x = np.array([d[q] / los[q] for q in Q])
        bs = [np.median(x[rng.integers(len(x), size=len(x))]) for _ in range(5000)]
        q0 = [q for q in Q if q[1] == '0']; q9 = [q for q in Q if q[1] != '0']
        s0 = sum(d[q] for q in q0) / sum(los[q] for q in q0); s9 = sum(d[q] for q in q9) / sum(los[q] for q in q9)
        out.append(f"  {esq:4}{m:17}{np.median(list(d.values())):10.3f}{np.median(x):9.2f}"
                   f"{'[%.2f; %.2f]' % tuple(np.percentile(bs, [2.5, 97.5])):>16}{sum(d.values()) / sum(los.values()):10.2f}{s0:9.2f}{s9:10.2f}")
    out.append('')
open(f'{H}/resumen_cpu_220.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
