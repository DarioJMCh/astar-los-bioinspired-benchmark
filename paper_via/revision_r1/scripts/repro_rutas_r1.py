"""Revisión 1 (copia de figuras_tutor/repro_rutas_representativas.py): con la comprobación EXACTA.
Reproduce (no mide nada nuevo) las rutas de la consulta q0, repetición 0, en los 4 mapas representativos,
con la MISMA semilla de las campañas (pruebas_v2.run_one y campana_v9.tarea), y comprueba que la longitud
coincide con la registrada en los CSV. Guarda las rutas en rutas_representativas.json."""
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
import sys, os, csv, json
import numpy as np
T = ROOT + '/'
sys.path[:0] = [T + 'via_v8', T + 'via_v9_circulo']
import pruebas_v2 as P2
import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6
import path_planning_sim.algorithms_v8 as v8
sys.path.insert(0, T + 'revision_robotics'); sys.path.insert(1, T + 'via_v9_circulo')
import exacto, circulo
exacto.activar(circulo)

MAPS = ['Sydney_1_512.map', 'AR0704SR.map', 'den407d.map', 'lak519d.map']
OUT = T + 'paper_via/revision_r1/datos/rutas_representativas_r1.json'
import os; os.makedirs(os.path.dirname(OUT), exist_ok=True)

qs = json.load(open(P2.QUERIES_JSON))
P2.Q.update({(x['map'], x['q']): x for x in qs})
_cap = {}
_cc = v8.count_collisions
def _count(P):
    _cap['P'] = np.asarray(P, float); return _cc(P)
v8.count_collisions = _count

V8 = {(r['map'], r['query'], r['method'], r['rep']): float(r['length'])
      for r in csv.DictReader(open(T + 'revision_robotics/pruebas_v2_long_exacto_acoc.csv')) if r['query'] == '0'}
V9 = {(r['map'], r['query'], r['metodo'], r['rep']): float(r['L_podada'])
      for r in csv.DictReader(open(T + 'revision_robotics/circular_campana_exacto_acoc.csv')) if r['query'] == '0'}

res = {}
for m in MAPS:
    res[m] = {}
    for fam, opt, key in (('A*', None, 'A*'), ('A*+LOS', None, 'A*+LOS'), ('BIO@A*', 'DE/best/1', 'BIO@A*:DE/best/1')):
        row = P2.run_one((m, 0, fam, opt, 0))
        L_csv = V8[(m, '0', key, '0')]
        assert abs(row['length'] - L_csv) < 1e-6, (m, key, row['length'], L_csv)
        res[m][key] = dict(P=_cap['P'].tolist(), L=row['length'])
        print(m, key, round(row['length'], 4), 'CSV', round(L_csv, 4), flush=True)

os.chdir(T + 'via_v9_circulo')
import campana_v9 as C9
for m in MAPS:
    qi = [i for i, q in enumerate(C9.QS) if q['map'] == m and q['q'] == 0][0]
    q = C9.QS[qi]
    geo, s, g, cen = C9.prep(q)
    for met in ('DE/curr-to-best', 'descenso'):
        fila, P, _ = C9.V.correr(geo, s, g, cen, C9.R6, met, f'{q["map"]}|{q["q"]}|{met}|0')
        L_csv = V9[(m, '0', met, '0')]
        assert abs(fila['L_podada'] - L_csv) < 1e-3, (m, met, fila['L_podada'], L_csv)
        res[m]['CIR:' + met] = dict(P=np.asarray(P, float).tolist(), L=fila['L_podada'])
        print(m, 'CIR', met, fila['L_podada'], 'CSV', L_csv, flush=True)
json.dump(res, open(OUT, 'w'))
print('ok', OUT)
