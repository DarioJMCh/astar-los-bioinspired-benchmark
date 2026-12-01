#!/usr/bin/env python3
"""Revisión Robotics: repite SOLO el standalone (BIO_SOLO, 9 x 220 x 3 = 5940 corridas) con la comprobación exacta
CORREGIDA (exacto.py tras el fix del 29-nov: planners.configure ya no repone el muestreo en algorithms_v5).
En la tanda del 28-nov, el standalone optimizó con el muestreo (coste de v5) y se evaluó con el exacto.
Mismas semillas. Escribe pruebas_v2_long_exacto.csv sustituyendo las filas BIO_SOLO (el anterior queda como
pruebas_v2_long_exacto_v1_solo_inconsistente.csv)."""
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
import csv, json, os, shutil, sys, time
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v8']
import pruebas_v2 as P2, movingai
import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6, path_planning_sim.algorithms_v8
import exacto; exacto.activar()
F = f'{HERE}/pruebas_v2_long_exacto.csv'; BAK = f'{HERE}/pruebas_v2_long_exacto_v1_solo_inconsistente.csv'
if __name__ == '__main__':
    qs = json.load(open(P2.QUERIES_JSON)); P2.Q.update({(x['map'], x['q']): x for x in qs})
    for m in {x['map'] for x in qs}: P2.DT_CACHE[m] = P2.chamfer_dt(~movingai.load_map(P2.Q[(m, 0)]['map_path']))
    tasks = [(m, qi, 'BIO_SOLO', opt, r) for (m, qi) in P2.Q for opt in P2.BIO_NAMES for r in range(3)]
    t0 = time.time(); res = {}
    with mp.get_context('fork').Pool(int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap_unordered(P2.run_one, tasks, chunksize=2), 1):
            res[(r['map'], str(r['query']), r['optimizer'], str(r['rep']))] = r
            if i % 500 == 0: print(f'{time.strftime("%H:%M")} {i}/{len(tasks)}', flush=True)
    if not os.path.exists(BAK): shutil.copy2(F, BAK)
    rows = list(csv.DictReader(open(BAK))); cols = list(rows[0])
    los = {(r['map'], r['query']): float(r['length']) for r in rows if r['method'] == 'A*+LOS'}
    la = {(r['map'], r['query']): float(r['length']) for r in rows if r['method'] == 'A*'}
    n = 0
    for r in rows:
        if r['family'] != 'BIO_SOLO': continue
        q = (r['map'], r['query'])
        x = res[(r['map'], r['query'], r['optimizer'], r['rep'])]; x['obstacle_queries'] = (x.get('collision_checks', 0) or 0) + (x.get('mask_points', 0) or 0)
        for c in cols:
            if c in x and c not in ('map', 'query', 'rep', 'optimizer', 'family'): r[c] = x[c]
        r['L_over_los'] = float(x['length']) / los[q] if x['length'] != '' else ''
        r['L_over_astar'] = float(x['length']) / la[q] if x['length'] != '' else ''
        r['L_over_straight'] = float(x['length']) / float(r['straight']) if x['length'] != '' else ''
        n += 1
    with open(F, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f'FIN {n} filas BIO_SOLO sustituidas en {(time.time()-t0)/60:.1f} min; factibles {sum(r["feasible"]=="1" for r in rows if r["family"]=="BIO_SOLO")}')
