"""Revisión 1 (auditoría externa, 30-nov-2026): bootstrap AGRUPADO POR MAPA de la diferencia mediana de longitud.
Remuestrea los 22 mapas con reemplazo, conservando sus 10 consultas, y recalcula la mediana de la diferencia relativa
(%) por consulta; IC 95 % por percentiles (10 000 réplicas, semilla fija). Valor por consulta = mediana de las corridas,
como en stats_r1.py. Se compara con el IC del bootstrap por consulta. Uso: python3 bootstrap_mapas_r1.py salida.json"""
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
import csv, collections, json, sys
import numpy as np
RR = ROOT + '/revision_robotics/'
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']
V8 = list(csv.DictReader(open(RR + 'pruebas_v2_long_exacto_acoc.csv')))
LOS = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in V8:
    m = r['method']
    if r['feasible'] != '1': continue
    if m == 'A*+descenso': k = ('lat', 'PR')
    elif m.startswith('BIO@A*:'): k = ('lat', m.split(':')[1])
    elif m == 'A*': k = ('det', 'A*')
    else: continue
    runs[k][(r['map'], r['query'])].append(float(r['length']))
for r in csv.DictReader(open(RR + 'circular_campana_exacto_acoc.csv')):
    if r['factible'] == '1': runs[('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])][(r['map'], r['query'])].append(float(r['L_podada']))
for r in csv.DictReader(open(RR + 'theta_220_exacto.csv')):
    if r['metodo'] == 'Theta*': runs[('det', 'Theta*')][(r['map'], r['query'])].append(float(r['length']))
MED = {k: {q: float(np.median(v)) for q, v in d.items()} for k, d in runs.items()}
mapas = sorted({q[0] for q in LOS}); rng = np.random.default_rng(20261130); B = 10000
idx_m = rng.integers(len(mapas), size=(B, len(mapas)))
TOL = 1e-4


def boot(A, Bref):
    qs = sorted(q for q in A if q in Bref)
    d = {q: (0.0 if abs(A[q] - Bref[q]) <= TOL else 100 * (A[q] - Bref[q]) / Bref[q]) for q in qs}
    pm = [np.array([d[q] for q in qs if q[0] == m]) for m in mapas]
    est = float(np.median(np.concatenate(pm)))
    reps = np.array([np.median(np.concatenate([pm[j] for j in fila])) for fila in idx_m])
    allq = np.array([d[q] for q in qs]); rq = np.random.default_rng(1)
    bq = np.array([np.median(allq[rq.integers(len(allq), size=len(allq))]) for _ in range(B)])
    return dict(est=est, ci_mapa=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                ci_consulta=[float(np.percentile(bq, 2.5)), float(np.percentile(bq, 97.5))], n=len(qs))


R = {}
for k in sorted(MED):
    R[f'{k[0]}|{k[1]}|vsLOS'] = boot(MED[k], LOS)
    if k[0] in ('lat', 'cir') and k[1] != 'PR':
        R[f'{k[0]}|{k[1]}|vsPR'] = boot(MED[k], MED[(k[0], 'PR')])
for k, v in R.items():
    cero = lambda ci: 'incluye 0' if ci[0] <= 0 <= ci[1] else ''
    print(f"{k:28s} {v['est']:+.3f}  consulta [{v['ci_consulta'][0]:+.3f}, {v['ci_consulta'][1]:+.3f}] {cero(v['ci_consulta']):9s}  mapa [{v['ci_mapa'][0]:+.3f}, {v['ci_mapa'][1]:+.3f}] {cero(v['ci_mapa'])}")
json.dump(R, open(sys.argv[1], 'w'), indent=1)
