#!/usr/bin/env python3
"""R1-1/R2-2 lateral: cuánto mejora cada método la ruta A*+LOS cuando la vía se construye sobre ella.
Por consulta: mediana de 3 reps; luego mediana/media sobre consultas de (L/L_LOS - 1) en %."""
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
d = defaultdict(list); viol = 0; filas = list(csv.DictReader(open('semilla_los_lateral.csv')))
for r in filas:
    viol += float(r['seed_violation']) > 0
    d[(r['family'] + ':' + r['optimizer'], r['map'], r['query'])].append(
        ((float(r['L_over_los']) - 1) * 100, int(r['feasible']), float(r['cpu_s_paralelo'])))
print(f'{len(filas)} corridas; semilla infactible tras el ajuste: {viol}')
desc = {(m, q): v[0][0] for (k, m, q), v in d.items() if k.startswith('LOS+descenso')}
print('método                    nq  feas%  mediana%  media%   mín%   %q<-0.01%  mejor_que_desc%  cpu_med_s')
for k in sorted({k for k, _, _ in d}):
    meds, nf, nt, cpus, mejor = [], 0, 0, [], 0
    for (kk, m, q), v in d.items():
        if kk != k: continue
        nt += len(v); nf += sum(x[1] for x in v); mv = st.median(x[0] for x in v); meds.append(mv)
        cpus += [x[2] for x in v]; mejor += mv < desc[(m, q)] - 1e-6
    print(f'{k:24s} {len(meds):4d} {100*nf/nt:5.1f}  {st.median(meds):+8.3f} {st.mean(meds):+7.3f} {min(meds):+7.2f}'
          f'  {100*sum(x < -0.01 for x in meds)/len(meds):8.1f}  {100*mejor/len(meds):12.1f}  {st.median(cpus):8.2f}')
