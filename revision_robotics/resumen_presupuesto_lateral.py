#!/usr/bin/env python3
"""Tabla R2-1 lateral: mediana de L/L_LOS (y factibilidad) por presupuesto, 220 consultas x 3 reps.
Por consulta: mediana de 3 reps (como el paper); luego mediana y media sobre consultas."""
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
import csv, statistics as st
from collections import defaultdict
los = {}
for r in csv.DictReader(open(ROOT + '/via_v8/results/pruebas_v2_long.csv')):
    if r['method'] == 'A*+LOS': los[(r['map'], int(r['query']))] = float(r['length'])
d = defaultdict(list)
for r in csv.DictReader(open('presupuesto_10x_lateral.csv')):
    k = (r['optimizer'], int(r['gen']), r['map'], int(r['query']))
    d[k].append((float(r['length']) / los[(r['map'], int(r['query']))] - 1) * 100 if r['feasible'] == '1' else None)
gens = [10, 30, 45, 90, 180, 270, 450, 900]
print('opt              gen  x    nq  feas%  mediana%  media%  %q<=LOS')
for o in ['DE/best/1', 'DE/curr-to-best', 'PSO']:
    for g in gens:
        vals, nf, nt = [], 0, 0
        for (oo, gg, m, q), v in d.items():
            if oo != o or gg != g: continue
            nt += len(v); ok = [x for x in v if x is not None]; nf += len(ok)
            if ok: vals.append(st.median(ok))
        print(f'{o:16s} {g:4d} {g/90:4.1f} {len(vals):4d} {100*nf/nt:5.1f}  {st.median(vals):+8.3f} {st.mean(vals):+7.3f}  {100*sum(x<=1e-9 for x in vals)/len(vals):5.1f}')
