#!/usr/bin/env python3
"""Revisión Robotics, datos auxiliares para las tablas del paper con la comprobación EXACTA (no cronometrados):
por consulta, k y longitud de la semilla Douglas-Peucker, cota L(P0)+2kr, y el descenso circular (barridos y
longitud final, que debe coincidir con circular_campana_exacto.csv). Salida: complementos_exacto.csv"""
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
import csv, os, sys, time
import multiprocessing as mp
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v9_circulo']
import circulo as C, circular_revision as CR

def tarea(qi):
    import exacto; exacto.activar(C)
    q = CR.QS[qi]; geo, s, g, cen = C.preparar(q)
    P0 = np.vstack([s, cen, g]); L0, v0 = geo.evalua(P0[None])
    pb = C.Problema(geo, s, g, cen, 6.0); U, sw = C.descenso(pb)
    P2 = C.poda(geo, pb.decode(U[None])[0]); L2, v2 = geo.evalua(P2[None])
    return dict(map=q['map'], query=q['q'], k=len(cen), L_seed=round(float(L0[0]), 4), seed_viol=float(v0[0]),
                bound_r6=round(float(L0[0]) + 2 * len(cen) * 6.0, 2), bound_h3=round(float(L0[0]) + 2 * len(cen) * 3.0, 2),
                desc_sweeps=sw, desc_L=round(float(L2[0]), 4), desc_fact=int(v2[0] == 0), desc_nodos=len(P2) - 2)

if __name__ == '__main__':
    t0 = time.time()
    with mp.get_context('fork').Pool(12) as p: R = p.map(tarea, range(len(CR.QS)), chunksize=1)
    with open(f'{HERE}/complementos_exacto.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    B = {(r['map'], r['query']): float(r['L_podada']) for r in csv.DictReader(open(f'{HERE}/circular_campana_exacto.csv')) if r['metodo'] == 'descenso'}
    d = [abs(r['desc_L'] - B[(r['map'], str(r['query']))]) for r in R]
    print(f'{time.time()-t0:.0f} s; descenso reproduce la campaña B: {sum(x < 1e-3 for x in d)}/{len(d)}; '
          f'semillas infactibles {sum(r["seed_viol"] > 0 for r in R)}; k {min(r["k"] for r in R)}-{max(r["k"] for r in R)}; '
          f'cota r=6 máx {max(r["bound_r6"] for r in R)}')
