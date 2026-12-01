#!/usr/bin/env python3
"""Analiza controles_r1.csv: variantes canónicas de DE (circular) y ACO-R (lateral y circular) frente a las
implementaciones evaluadas en el artículo, con las mismas semillas. Por consulta, mediana de las 3 corridas (como
stats_r1.py); diferencia relativa pareada (%), S/E/L, Wilcoxon de dos colas; y, para cada variante, mediana de
L/L_LOS y diferencia frente a A*+LOS y frente al refinamiento puntual del esquema.
Uso: python3 analizar_controles.py [salida.json]"""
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
import csv, collections, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); rd = lambda f: list(csv.DictReader(open(os.path.join(HERE, f))))
TOL = 1e-4
V8 = rd('pruebas_v2_long_exacto.csv')
LOS = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in V8:
    if r['method'] == 'BIO@A*:ACO': runs[('lat', 'ACO')][(r['map'], r['query'])].append(float(r['length']))
    if r['method'] == 'A*+descenso': runs[('lat', 'PR')][(r['map'], r['query'])].append(float(r['length']))
for r in rd('circular_campana_exacto.csv'):
    runs[('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])][(r['map'], r['query'])].append(float(r['L_podada']))
for r in rd('controles_r1.csv'):
    if r['feasible'] == '1': runs[(r['esquema'], r['metodo'])][(r['map'], r['query'])].append(float(r['length']))
MED = {k: {q: float(np.median(v)) for q, v in d.items()} for k, d in runs.items()}


def comp(A, B):
    qs = sorted(q for q in A if q in B); a = np.array([A[q] for q in qs]); b = np.array([B[q] for q in qs])
    rel = 100 * (a - b) / b; tie = np.abs(a - b) <= TOL
    return dict(n=len(qs), d=float(np.median(rel)), S=int(((a - b) < -TOL).sum()), E=int(tie.sum()), L=int(((a - b) > TOL).sum()),
                p=float(wilcoxon(rel[~tie]).pvalue) if (~tie).sum() else 1.0)


R = {}
nfeas = collections.Counter(); ntot = collections.Counter()
for r in rd('controles_r1.csv'):
    ntot[(r['esquema'], r['metodo'])] += 1; nfeas[(r['esquema'], r['metodo'])] += r['feasible'] == '1'
for (esq, can), orig in [(('cir', 'DE/rand/1c'), 'DE/rand/1'), (('cir', 'DE/best/1c'), 'DE/best/1'), (('cir', 'DE/curr-to-bestc'), 'DE/curr-to-best'),
                         (('cir', 'ACOc'), 'ACO'), (('lat', 'ACOc'), 'ACO')]:
    k = (esq, can)
    if k not in MED: continue
    sub = {q: MED[(esq, orig)][q] for q in MED[k]}
    out = dict(factibles=f'{nfeas[k]}/{ntot[k]}', med_canon=float(np.median([MED[k][q] / LOS[q] for q in MED[k]])),
               med_orig=float(np.median([sub[q] / LOS[q] for q in sub])),
               canon_vs_orig=comp(MED[k], sub), canon_vs_LOS=comp(MED[k], LOS), canon_vs_PR=comp(MED[k], MED[(esq, 'PR')]),
               orig_vs_LOS=comp(sub, LOS), orig_vs_PR=comp(sub, MED[(esq, 'PR')]))
    R[f'{esq}|{can}'] = out
    f = lambda c: f"{c['d']:+.3f}% {c['S']}/{c['E']}/{c['L']} p={c['p']:.2g}"
    print(f"{esq} {can:17s} n={out['canon_vs_orig']['n']:3d} fact {out['factibles']:9s} L/LOS canónica {out['med_canon']:.4f} evaluada {out['med_orig']:.4f}\n"
          f"     canónica vs evaluada {f(out['canon_vs_orig'])}\n     canónica vs A*+LOS  {f(out['canon_vs_LOS'])}   (evaluada {f(out['orig_vs_LOS'])})\n"
          f"     canónica vs PR      {f(out['canon_vs_PR'])}   (evaluada {f(out['orig_vs_PR'])})")
if len(sys.argv) > 1: json.dump(R, open(sys.argv[1], 'w'), indent=1)
