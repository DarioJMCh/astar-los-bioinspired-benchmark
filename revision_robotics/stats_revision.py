"""Revisión Robotics (R1-4, R2-6): reanálisis desde los CSV ya existentes (no corre optimizadores).
Por método y esquema, frente a A*+LOS:
  - diferencia relativa mediana con IC 95 % por bootstrap de consultas (B = 5000);
  - en celdas (diferencia absoluta mediana);
  - equivalencia: TOST con Wilcoxon de signo y rango, márgenes ±0,1 % y ±0,5 % de la longitud;
  - a nivel de corrida: % de corridas individuales más cortas que A*+LOS y diferencia mediana de TODAS
    las corridas (IC por bootstrap de consultas, conservando las 3 corridas de cada una);
  - sesgo de la mediana de 3: misma diferencia usando solo la repetición 0."""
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
from scipy.stats import wilcoxon
T = ROOT + '/'
V8 = list(csv.DictReader(open(T + 'via_v8/results/pruebas_v2_long.csv')))
V9 = list(csv.DictReader(open(T + 'via_v9_circulo/resultados_v9_completo.csv')))
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']
LOS = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
Q = sorted(LOS)
runs = collections.defaultdict(lambda: collections.defaultdict(dict))   # runs[(esq,alg)][q][rep] = L
for r in V8:
    q = (r['map'], r['query']); m = r['method']
    if r['feasible'] != '1': continue
    if m == 'A*+descenso': runs[('lat', 'PR')][q][0] = float(r['length'])
    elif m.startswith('BIO@A*:'): runs[('lat', m.split(':')[1])][q][int(r['rep'])] = float(r['length'])
for r in V9:
    if r['factible'] != '1': continue
    q = (r['map'], r['query']); a = 'PR' if r['metodo'] == 'descenso' else r['metodo']
    runs[('cir', a)][q][int(r['rep'])] = float(r['L_podada'])
rng = np.random.default_rng(20261127); B = 5000
def boot_med(M):          # M: matriz consultas x corridas (nan permitido) -> IC de la mediana global
    n = len(M); out = []
    for _ in range(B):
        S = M[rng.integers(n, size=n)]; out.append(np.nanmedian(S))
    return np.percentile(out, [2.5, 97.5])
def tost(d, m):
    d = d[np.abs(d) > 1e-12]
    if len(d) == 0: return 0.0
    p1 = wilcoxon(d + m, alternative='greater').pvalue; p2 = wilcoxon(d - m, alternative='less').pvalue
    return max(p1, p2)
print(f"{'esq':4}{'método':17}{'Δmed %':>9}{'IC95 %':>20}{'Δ celdas':>9}{'TOST0.1':>9}{'TOST0.5':>9}"
      f"{'%corr<LOS':>10}{'Δcorr %':>9}{'Δrep0 %':>9}")
filas = []
for esq in ('lat', 'cir'):
    for al in ALG + ['PR']:
        d = runs[(esq, al)]
        qs = [q for q in Q if d.get(q)]
        med = np.array([np.median(list(d[q].values())) for q in qs]); los = np.array([LOS[q] for q in qs])
        rel = 100 * (med / los - 1)
        M = np.full((len(qs), 3), np.nan)
        for i, q in enumerate(qs):
            for rep, L in d[q].items(): M[i, rep] = 100 * (L / LOS[q] - 1)
        ci = boot_med(rel[:, None])
        allruns = M[~np.isnan(M)]
        rep0 = np.array([M[i, 0] for i in range(len(qs)) if not np.isnan(M[i, 0])])
        f = dict(esq=esq, metodo=al, n=len(qs), d_med=np.median(rel), ci_lo=ci[0], ci_hi=ci[1],
                 d_celdas=np.median(med - los), tost01=tost(rel, 0.1), tost05=tost(rel, 0.5),
                 pct_corr_mas_cortas=100 * np.mean(allruns < -1e-9), d_todas=np.median(allruns),
                 d_rep0=np.median(rep0))
        filas.append(f)
        print(f"{esq:4}{al:17}{f['d_med']:9.3f}   [{ci[0]:7.3f}, {ci[1]:7.3f}]{f['d_celdas']:9.3f}"
              f"{f['tost01']:9.3g}{f['tost05']:9.3g}{f['pct_corr_mas_cortas']:10.1f}{f['d_todas']:9.3f}{f['d_rep0']:9.3f}")
with open('stats_revision.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(filas[0])); w.writeheader(); w.writerows(filas)
