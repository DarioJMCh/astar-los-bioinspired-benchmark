#!/usr/bin/env python3
"""Revisión Robotics: construye los CSV del manuscrito revisado con ACO-R canónico (acoc_*.csv, aco_canonico_campanas.py)
en lugar del ACO-R con sigma escalar. Los originales no se tocan; se escriben copias con sufijo _acoc:
  pruebas_v2_long_exacto_acoc.csv          (BIO@A*:ACO y BIO_SOLO:ACO)
  circular_campana_exacto_acoc.csv         (campana ACO)
  circular_campana_exacto_v9fmt_acoc.csv   (mismo cambio en el formato V9: L_podada, factible, nodos_despues, seg)
  semilla_los_lateral_exacto_acoc.csv      (BIO@LOS ACO)
  circular_semilla_los_exacto_acoc.csv     (semilla_los ACO)
Comprueba que cada longitud nueva coincide con controles_r1.csv (corrida independiente con las mismas semillas) y que
el número de filas y las claves no cambian. Uso: python3 fusionar_acoc.py"""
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
import csv, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: list(csv.DictReader(open(f'{HERE}/{f}')))
CT = {(r['esquema'], r['map'], r['query'], r['rep']): (float(r['length']), r['feasible']) for r in rd('controles_r1.csv') if r['metodo'] == 'ACOc'}
err = []


def nuevos(esq, Lc, fc):
    N = {}
    for r in rd(f'acoc_{esq}.csv'):
        k = (r['map'], r['query'], r['rep']); N[k] = r
        L0, f0 = CT[(esq,) + k]
        if abs(float(r[Lc]) - L0) > 1e-6 or str(r[fc]) != f0: err.append((esq, k, r[Lc], L0))
    assert len(N) == 660, (esq, len(N))
    return N


def escribe(src, dst, es_aco, clave, reemplazo):
    R = rd(src); n = 0; out = []
    for r in R:
        if es_aco(r): r = reemplazo(r, clave(r)); n += 1
        out.append(r)
    assert n in (660, 1320), (src, n)
    with open(f'{HERE}/{dst}', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0].keys())); w.writeheader(); w.writerows(out)
    print(f'{dst}: {len(out)} filas, {n} de ACO-R sustituidas')


K = lambda r: (r['map'], r['query'], r['rep'])
LAT, SOLO = nuevos('lat', 'length', 'feasible'), nuevos('solo', 'length', 'feasible')
CIR, LL, CL = nuevos('cir', 'L_podada', 'factible'), nuevos('lat_los', 'length', 'feasible'), nuevos('cir_los', 'L_podada', 'factible')


V8O = rd('pruebas_v2_long_exacto.csv')
REF = {(r['map'], r['query'], r['method']): float(r['length']) for r in V8O if r['method'] in ('A*', 'A*+LOS')}


def v8(r, k):
    n = (LAT if r['family'] == 'BIO@A*' else SOLO)[k]
    o = {c: n.get(c, '') for c in r}          # columnas que run_one no devuelve: se recalculan o quedan vacías
    if o['length'] != '':
        L = float(o['length'])
        o['L_over_straight'] = L / float(o['straight']); o['L_over_astar'] = L / REF[(k[0], k[1], 'A*')]
        o['L_over_los'] = L / REF[(k[0], k[1], 'A*+LOS')]
    return o
escribe('pruebas_v2_long_exacto.csv', 'pruebas_v2_long_exacto_acoc.csv', lambda r: r['method'] in ('BIO@A*:ACO', 'BIO_SOLO:ACO'), K, v8)
escribe('circular_campana_exacto.csv', 'circular_campana_exacto_acoc.csv', lambda r: r['metodo'] == 'ACO', K,
        lambda r, k: {c: CIR[k].get(c, r[c]) for c in r})
escribe('circular_campana_exacto_v9fmt.csv', 'circular_campana_exacto_v9fmt_acoc.csv', lambda r: r['metodo'] == 'ACO', K,
        lambda r, k: {**r, 'L_podada': CIR[k]['L_podada'], 'factible': CIR[k]['factible'], 'nodos_despues': CIR[k]['nodos'], 'seg': CIR[k]['cpu_paralelo']})
escribe('semilla_los_lateral_exacto.csv', 'semilla_los_lateral_exacto_acoc.csv', lambda r: r['family'] == 'BIO@LOS' and r['optimizer'] == 'ACO', K,
        lambda r, k: {c: LL[k].get(c, r[c]) for c in r})
escribe('circular_semilla_los_exacto.csv', 'circular_semilla_los_exacto_acoc.csv', lambda r: r['metodo'] == 'ACO', K,
        lambda r, k: {c: CL[k].get(c, r[c]) for c in r})
print('discrepancias con controles_r1.csv:', len(err), err[:5])
sys.exit(1 if err else 0)
