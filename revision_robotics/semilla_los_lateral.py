#!/usr/bin/env python3
"""Revisión Robotics (R1-1, R2-2): ¿mejora el optimizador la ruta A*+LOS?
Esquema LATERAL con la vía construida sobre la ruta A*+LOS (no sobre A* crudo).
Misma dimensión n que la campaña original (k_for_via sobre la vía de A*), misma semianchura 3,
mismos parámetros y presupuesto (90 gen). La semilla exacta (d=0.5) reproduce A*+LOS y es el
individuo élite, así que ningún resultado puede ser peor que A*+LOS: se mide cuánto lo mejora.
Familias: LOS+descenso (determinista, 1 corrida) y BIO@LOS (9 métodos x 3 reps).
Se guardan las rutas finales para la comprobación exacta de colisiones (R2-5)."""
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
import argparse, csv, json, os, sys, time, zlib
import multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = ROOT + '/benchmark'
PKG = ROOT + '/ros2_ws/src/path_planning_sim'
sys.path[:0] = [BENCH, PKG]
import movingai
BIO_NAMES = ['PSO', 'DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'GWO', 'ACO', 'GA', 'WOA', 'SSA']
OUT = f'{HERE}/semilla_los_lateral.csv'
RUTAS = f'{HERE}/rutas_semilla_los_lateral'
Q = {}
EXACTO = False

def run_one(task):
    m, qi, fam, opt, rep = task
    import planners
    if EXACTO:
        import exacto; exacto.activar()
    qd = Q[(m, qi)]
    grid = movingai.load_map(qd['map_path'])
    planners.configure(grid, PKG, allow_reconfigure=True)
    import path_planning_sim.algorithms_v8 as v8
    v8.bind_map(); v8.VIA_K_MAX = 1024
    s = np.array([qd['start_col'] + .5, qd['start_row'] + .5])
    g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
    tc = time.process_time()
    pa = v8.run_astar(s, g)[0]
    n = v8.k_for_via(v8.Via(pa, half_width=3.0))          # dimensión de la campaña original
    plos = np.asarray(v8.run_astar_los(s, g)[0], float)
    L_los = float(v8.path_length(plos))
    via = v8.Via(plos, half_width=3.0)
    # Las estaciones de relleno (puntos colineales que _project_sd inserta entre esquinas LOS)
    # pueden caer EXACTAMENTE sobre un vértice de la rejilla donde LOS roza una esquina; floor()
    # lo asigna a la celda ocupada y la semilla parece infactible. Se desplazan solo las de relleno
    # una fracción mínima de celda a lo largo de la vía; las esquinas LOS no se tocan.
    if via.seed_violation(n) > 0:
        s_arr, d_arr = via.stations_and_seed(n)
        pts, _ = via.frame_at(s_arr)
        esquina = np.array([np.min(np.linalg.norm(plos[1:-1] - p, axis=1)) < 1e-6 for p in pts])
        for delta in (1e-3, 3e-3, 1e-2, 3e-2, 6e-2):
            s_new = np.where(esquina, s_arr, np.clip(s_arr + delta, 0, via.L))
            via._st_cache[n] = (s_new, d_arr)
            if via.seed_violation(n) <= 0:
                break
    curva = {}
    if fam == 'LOS+descenso':
        P, _d, _c, sw = v8.via_descent(via, s, g, n)
    else:
        np.random.seed(zlib.adler32(f'{m}|{qi}|BIO@LOS|{opt}|{rep}'.encode()) & 0xffffffff)
        cls, kw, _n, _c = v8.ALGO_CONFIG_V8[BIO_NAMES.index(opt)]
        o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
        for gen in range(1, v8.MAX_GEN + 1):
            o.step(gen)
            if gen in (10, 30, 60):
                curva[gen] = float(v8.path_length(np.asarray(o.get_path(), float)))
        P = o.get_path()
    cpu = time.process_time() - tc
    P = np.asarray(P, float)
    L = float(v8.path_length(P))
    rd = RUTAS + ('_exacto' if EXACTO else '')
    os.makedirs(rd, exist_ok=True)
    np.save(f'{rd}/{m}_q{qi}_{fam}_{opt.replace("/", "")}_{rep}.npy', P)
    return dict(map=m, query=qi, family=fam, optimizer=opt, rep=rep, k=n,
                seed_violation=round(float(via.seed_violation(n)), 6),
                L_los=L_los, length=L, L_over_los=L / L_los,
                n_vertices=len(P), feasible=int(v8.count_collisions(P) == 0),
                L_g10=curva.get(10, ''), L_g30=curva.get(30, ''), L_g60=curva.get(60, ''),
                cpu_s_paralelo=round(cpu, 3))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--procs', type=int, default=os.cpu_count())
    ap.add_argument('--prueba', action='store_true')
    ap.add_argument('--exacto', action='store_true')
    a = ap.parse_args()
    global Q, EXACTO, OUT
    EXACTO = a.exacto
    if EXACTO: OUT = OUT.replace('.csv', '_exacto.csv')
    qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
    Q = {(x['map'], x['q']): x for x in qs}
    tasks = [(m, qi, 'LOS+descenso', '-', 0) for (m, qi) in Q]
    tasks += [(m, qi, 'BIO@LOS', o, r) for (m, qi) in Q for o in BIO_NAMES for r in range(a.reps)]
    if a.prueba:
        lg = [t for t in tasks if t[0] == 'lgt101d.map' and t[1] == 0]
        for t in lg[:1] + lg[1::3]:
            t0 = time.time(); print(run_one(t), f'{time.time()-t0:.1f}s', flush=True)
        return
    hechos = set()
    if os.path.exists(OUT):
        hechos = {(r['map'], int(r['query']), r['family'], r['optimizer'], int(r['rep'])) for r in csv.DictReader(open(OUT))}
    tasks = [t for t in tasks if t not in hechos]
    print(f'{len(tasks)} corridas pendientes', flush=True)
    t0 = time.time(); nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh, mp.get_context('fork').Pool(a.procs) as pool:
        w = None
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if nuevo: w.writeheader()
            w.writerow(row); fh.flush()
            if i % 200 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f'{time.strftime("%H:%M")} [{i}/{len(tasks)}] ETA {el/i*(len(tasks)-i)/60:.0f} min', flush=True)
    print('FIN', flush=True)

if __name__ == '__main__':
    main()
