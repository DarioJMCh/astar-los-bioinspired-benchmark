#!/usr/bin/env python3
"""Revisión Robotics: compara la campaña con semillas nuevas (semillas_r1.csv, SeedSequence/SHA-256) con la campaña
principal (semillas Adler-32; *_exacto_acoc.csv, ACO-R canónico). Por esquema y método: mediana de L/L_LOS sobre las 220
consultas (mediana de 3 corridas por consulta) en ambas campañas, diferencia pareada por consulta (Wilcoxon de dos colas),
y comparación de la campaña nueva con A*+LOS (diferencia mediana, Wilcoxon, consultas más cortas), como en stats_r1.py.
Uso: python3 analizar_semillas_r1.py > analizar_semillas_r1.txt   (también escribe analizar_semillas_r1.json)"""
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
import csv, collections, json, os
import numpy as np
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: csv.DictReader(open(os.path.join(HERE, f)))
LOS = {(r['map'], r['query']): float(r['length']) for r in rd('pruebas_v2_long_exacto_acoc.csv') if r['method'] == 'A*+LOS'}
OLD = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd('pruebas_v2_long_exacto_acoc.csv'):
    if r['method'].startswith('BIO@A*:') and r['feasible'] == '1':
        OLD[('lat', r['method'].split(':')[1])][(r['map'], r['query'])].append(float(r['length']))
for r in rd('circular_campana_exacto_acoc.csv'):
    if r['factible'] == '1': OLD[('cir', r['metodo'])][(r['map'], r['query'])].append(float(r['L_podada']))
NEW = collections.defaultdict(lambda: collections.defaultdict(list)); nf = collections.Counter()
for r in rd('semillas_r1.csv'):
    k = (r['esquema'], r['metodo'])
    if r['feasible'] == '1': NEW[k][(r['map'], r['query'])].append(float(r['length']))
    else: nf[k] += 1


def p_w(d):
    d = d[d != 0]
    return float(wilcoxon(d).pvalue) if len(d) else 1.0


NOM = {'DE/curr-to-best': 'DE/current-to-best/1', 'ACO': 'ACO-R'}
out = {}
print(f"{'esquema':8s} {'método':22s} {'n':>4s} {'infact':>6s} {'L/LOS Adler':>11s} {'L/LOS SeedSeq':>13s} {'dif. pareada %':>14s} {'p':>8s} "
      f"{'Δ vs LOS %':>10s} {'p vs LOS':>9s} {'más cortas':>10s}")
for k in sorted(NEW):
    Q = sorted(q for q in NEW[k] if q in OLD[k] and len(NEW[k][q]) == 3)
    a = np.array([np.median(OLD[k][q]) / LOS[q] for q in Q]); b = np.array([np.median(NEW[k][q]) / LOS[q] for q in Q])
    d = (b - a) * 100; dl = (b - 1) * 100
    out['|'.join(k)] = dict(n=len(Q), infactibles=nf[k], med_adler=float(np.median(a)), med_seedseq=float(np.median(b)),
                           dif_pareada=float(np.median(d)), p_pareada=p_w(d), vsLOS=float(np.median(dl)), p_vsLOS=p_w(dl),
                           mas_cortas=int((b < 1 - 1e-12).sum()), mas_largas=int((b > 1 + 1e-12).sum()))
    o = out['|'.join(k)]
    print(f"{k[0]:8s} {NOM.get(k[1], k[1]):22s} {len(Q):4d} {nf[k]:6d} {o['med_adler']:11.4f} {o['med_seedseq']:13.4f} "
          f"{o['dif_pareada']:+14.3f} {o['p_pareada']:8.2g} {o['vsLOS']:+10.3f} {o['p_vsLOS']:9.2g} {o['mas_cortas']:4d}/{o['mas_largas']:<4d}")
json.dump(out, open(os.path.join(HERE, 'analizar_semillas_r1.json'), 'w'), indent=1)
