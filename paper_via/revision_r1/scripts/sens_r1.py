"""Revisión 1 (R1-2): análisis del barrido de sensibilidad (revision_robotics/sensibilidad_exacto.csv, test exacto).
Una corrida (rep 0) por consulta y configuración. Para cada esquema, barrido, configuración y método: mediana de L/L_LOS
sobre las 220 consultas, diferencia relativa pareada frente a la configuración base del mismo método (mediana), S/E/L
frente a la base y Wilcoxon de dos colas con Holm dentro de cada esquema. El dominio (h, r) se compara con h=3 / r=6,
que es la base del DE/best/1 y, para el descenso, la corrida de la campaña principal (determinista: idéntica).
Uso: python3 sens_r1.py salida.json > tabla.tex"""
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
from scipy.stats import wilcoxon
RR = ROOT + '/revision_robotics/'
LOS = {(r['map'], r['query']): float(r['length']) for r in csv.DictReader(open(RR + 'pruebas_v2_long_exacto.csv')) if r['method'] == 'A*+LOS'}
D = collections.defaultdict(dict)
for r in csv.DictReader(open(RR + 'sensibilidad_exacto.csv')):
    if r['rep'] != '0' or r['feasible'] != '1': continue
    D[(r['esquema'], r['barrido'], r['config'], r['metodo'])][(r['map'], r['query'])] = float(r['length'])
# referencia del descenso con h=3 / r=6: campaña principal (determinista)
for r in csv.DictReader(open(RR + 'pruebas_v2_long_exacto.csv')):
    if r['method'] == 'A*+descenso': D[('lat', 'dom', 'h=3.0', 'descenso')][(r['map'], r['query'])] = float(r['length'])
for r in csv.DictReader(open(RR + 'circular_campana_exacto.csv')):
    if r['metodo'] == 'descenso': D[('cir', 'dom', 'r=6.0', 'descenso')][(r['map'], r['query'])] = float(r['L_podada'])
TOL = 1e-4


def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = [0.0] * m; run = 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (m - k) * ps[i])); adj[i] = run
    return adj


R = {}
for esq in ('lat', 'cir'):
    filas = []
    for (e, b, c, m), d in sorted(D.items()):
        if e != esq: continue
        if b == 'base' or (b == 'dom' and c in ('h=3.0', 'r=6.0')):
            ref = None
        else:
            ref = D[(esq, 'base', 'base', m)] if b != 'dom' else D[(esq, 'base', 'base', m)] if m != 'descenso' else D[(esq, 'dom', 'h=3.0' if esq == 'lat' else 'r=6.0', 'descenso')]
        qs = sorted(q for q in d if q in LOS)
        rat = np.array([d[q] / LOS[q] for q in qs])
        f = dict(esquema=esq, barrido=b, config=c, metodo=m, n=len(qs), med=float(np.median(rat)) if len(qs) else None)
        if ref is not None:
            qq = [q for q in qs if q in ref]
            a = np.array([d[q] for q in qq]); bb = np.array([ref[q] for q in qq])
            rel = 100 * (a - bb) / bb; tie = np.abs(a - bb) <= TOL
            f.update(d_vs_base=float(np.median(rel)), S=int(((a - bb) < -TOL).sum()), E=int(tie.sum()), L=int(((a - bb) > TOL).sum()),
                     p=float(wilcoxon(rel[~tie]).pvalue) if (~tie).sum() else 1.0, n_par=len(qq))
        # frente a A*+LOS (dos colas)
        a = np.array([d[q] for q in qs]); bb = np.array([LOS[q] for q in qs]); rel = 100 * (a - bb) / bb; tie = np.abs(a - bb) <= TOL
        f.update(d_vs_los=float(np.median(rel)), S_los=int(((a - bb) < -TOL).sum()), E_los=int(tie.sum()), L_los=int(((a - bb) > TOL).sum()),
                 p_los=float(wilcoxon(rel[~tie]).pvalue) if (~tie).sum() else 1.0)
        filas.append(f)
    con = [f for f in filas if 'p' in f]
    for f, pa in zip(con, holm([f['p'] for f in con])): f['pH'] = pa
    for f, pa in zip(filas, holm([f['p_los'] for f in filas])): f['pH_los'] = pa
    R[esq] = filas
json.dump(R, open(sys.argv[1], 'w'), indent=1)

NAME = {'DE/best/1': 'DE/best/1', 'DE/curr-to-best': 'DE/current-to-best/1', 'PSO': 'PSO', 'descenso': 'Pointwise refinement'}
ORD = {'base': 0, 'param': 1, 'pop': 2, 'dom': 3}


def lab(f):
    c, b = f['config'], f['barrido']
    if c == 'base': return 'Table~\\ref{tab:settings}'
    kv = dict(x.split('=') for x in c.split(','))
    num = lambda v: v[:-2] if v.endswith('.0') else v
    sym = {'F': 'F', 'CR': 'C_r', 'w': '\\omega', 'N': 'N', 'G': 'G', 'h': 'h', 'r': 'r'}
    return ', '.join(f"${sym[k]}={num(v)}$" for k, v in kv.items())


out = []
for esq, nom in (('lat', 'Lateral'), ('cir', 'Circular')):
    fs = sorted(R[esq], key=lambda f: (list(NAME).index(f['metodo']), ORD[f['barrido']], f['config']))
    for f in fs:
        if f['med'] is None: continue
        dv = '--' if 'd_vs_base' not in f else f"${f['d_vs_base']:+.3f}$"
        sel = '--' if 'S' not in f else f"{f['S']}/{f['E']}/{f['L']}"
        ph = '--' if 'pH' not in f else ('$<$0.001' if f['pH'] < 0.001 else f"{f['pH']:.3f}")
        pl = '$<$0.001' if f['pH_los'] < 0.001 else f"{f['pH_los']:.3f}"
        out.append(f"\\rowcolor{{yellow!45}}{NAME[f['metodo']]} & {nom} & {lab(f)} & {f['med']:.4f} & {dv} & {sel} & {ph} & ${f['d_vs_los']:+.3f}$ & {f['S_los']}/{f['E_los']}/{f['L_los']} & {pl} \\\\")
    out.append('\\midrule')
print('\n'.join(out[:-1]))
