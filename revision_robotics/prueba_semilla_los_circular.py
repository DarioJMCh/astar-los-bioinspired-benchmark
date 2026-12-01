#!/usr/bin/env python3
"""Prueba de circular_revision.py semilla_los (R1-1/R2-2, esquema circular), sin lanzar la campaña.
 1) En las 220 consultas: la élite (U = 0, centros sobre A*+LOS) reproduce L(A*+LOS) y es factible
    con el comprobador del círculo (original y, con --exacto, el exacto). Mismo k que la campaña V9.
 2) En una muestra: descenso y 3 bio (DE/best, DE/ctb, PSO) quedan factibles y con L_podada <= L_los."""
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
import argparse, os, sys, time
import multiprocessing as mp
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v9_circulo']
import circulo as C
import circular_revision as CR
EXACTO = False

def chk_elite(qi):
    if EXACTO:
        import exacto; exacto.activar(C)
    q = CR.QS[qi]
    geo, s, g, cen, L_los = CR.centros_los(q)
    _, _, _, cen_a = C.preparar(q)
    pb = C.Problema(geo, s, g, cen, CR.R6)
    P = pb.decode(np.zeros((1, 2 * pb.k)))
    L, v = geo.evalua(P)
    return qi, q['map'], q['q'], pb.k, len(cen_a), L_los, float(L[0]), float(v[0])

def main():
    global EXACTO
    ap = argparse.ArgumentParser(); ap.add_argument('--exacto', action='store_true'); a = ap.parse_args()
    EXACTO = a.exacto; CR.ARGS = argparse.Namespace(exacto=a.exacto)
    t0 = time.time()
    with mp.get_context('fork').Pool(os.cpu_count()) as pool:
        R = pool.map(chk_elite, range(len(CR.QS)))
    k_dif = [r for r in R if r[3] != r[4]]
    L_dif = [r for r in R if abs(r[6] - r[5]) > 1e-6 * r[5]]
    inf = [r for r in R if r[7] > 0]
    print(f'[1] élite en {len(R)} consultas ({time.time()-t0:.0f} s, exacto={EXACTO})')
    print(f'    k distinto del de la campaña: {len(k_dif)}')
    print(f'    L(élite) != L(A*+LOS): {len(L_dif)}  máx |dif| rel = {max(abs(r[6]-r[5])/r[5] for r in R):.2e}')
    print(f'    élite infactible: {len(inf)}', [(r[1], r[2], round(r[7], 4)) for r in inf][:10])
    # 2) muestra: 6 consultas variadas (incluye infactibles si hay), descenso + 3 bio, rep 0
    muestra = sorted({r[0] for r in inf[:2]} | set(range(0, len(CR.QS), 45)))[:6]
    tareas = [('semilla_los', qi, m, 0) for qi in muestra for m in ('descenso', 'DE/best/1', 'DE/curr-to-best', 'PSO')]
    t0 = time.time()
    with mp.get_context('fork').Pool(os.cpu_count()) as pool:
        out = [x for rows in pool.map(CR.tarea, tareas) for x in rows]
    print(f'[2] {len(out)} corridas de muestra ({time.time()-t0:.0f} s)')
    malo = 0
    for x in out:
        d = 100 * (x['L_podada'] / x['L_los'] - 1); bad = (not x['factible']) or d > 1e-4
        malo += bad
        print(f"    {x['map']:16s} q{x['query']} {x['metodo']:16s} k={x['k']:4d} L_los={x['L_los']:9.3f} "
              f"L={x['L_podada']:9.3f} ({d:+.3f} %) fact={x['factible']} cpu={x['cpu_paralelo']}s{'  <-- MAL' if bad else ''}")
    print('RESULTADO:', 'OK' if malo == 0 and not L_dif else f'{malo} corridas mal, {len(L_dif)} élites con L distinta')

if __name__ == '__main__':
    main()
