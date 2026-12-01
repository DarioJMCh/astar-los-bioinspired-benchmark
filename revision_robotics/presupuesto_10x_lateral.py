#!/usr/bin/env python3
"""Revisión Robotics (R2-1): barrido de presupuesto 1x-10x, esquema LATERAL.
DE/best/1, DE/curr-to-best y PSO; 220 consultas x 3 repeticiones; 900 generaciones (10x de 90).
PSO (w fijo) y DE no dependen del total de generaciones: el mejor hasta la gen g de una corrida
a 10x es exactamente lo que daría una corrida con presupuesto g. Semilla distinta a la campaña
('|pres10x'). Basado en via_v8/curva_presupuesto.py (no se modifica el original)."""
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
OPTS = ['DE/best/1', 'DE/curr-to-best', 'PSO']
GMAX = 900
GREG = sorted(set([1, 2, 3, 5, 10, 20, 30, 45, 60, 90, 135, 180, 270, 360, 450, 540, 630, 720, 810, 900]))
OUT = f'{HERE}/presupuesto_10x_lateral.csv'
Q = {}
EXACTO = False

def run_one(task):
    m, qi, opt, rep = task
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
    np.random.seed(zlib.adler32(f'{m}|{qi}|{opt}|{rep}|pres10x'.encode()) & 0xffffffff)
    t0 = time.process_time()
    base = v8.run_astar(s, g)[0]
    L_astar = float(v8.path_length(base))
    via = v8.Via(base, half_width=3.0)
    n = v8.k_for_via(via)
    cls, kw, _n, _c = v8.ALGO_CONFIG_V8[BIO_NAMES.index(opt)]
    o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
    out = []
    for gen in range(1, GMAX + 1):
        o.step(gen)
        if gen in GREG:
            P = np.asarray(o.get_path(), float)
            out.append(dict(map=m, query=qi, optimizer=opt, rep=rep, gen=gen, nfe=v8.NP * (gen + 1),
                            L_astar=L_astar, length=float(v8.path_length(P)),
                            feasible=int(v8.count_collisions(P) == 0),
                            cpu=round(time.process_time() - t0, 3)))
    return out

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
    tasks = [(m, qi, opt, r) for (m, qi) in Q for opt in OPTS for r in range(a.reps)]
    if a.prueba:
        t = time.time(); r = run_one(tasks[0]); print(r[-1], f'{time.time()-t:.1f} s'); return
    hechos = set()
    if os.path.exists(OUT):
        hechos = {(r['map'], int(r['query']), r['optimizer'], int(r['rep'])) for r in csv.DictReader(open(OUT))}
    tasks = [t for t in tasks if t not in hechos]
    print(f'{len(tasks)} corridas pendientes, {a.procs} procesos', flush=True)
    t0 = time.time(); nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh, mp.get_context('fork').Pool(a.procs) as pool:
        w = None
        for i, out in enumerate(pool.imap_unordered(run_one, tasks), 1):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(out[0]))
                if nuevo: w.writeheader()
            w.writerows(out); fh.flush()
            if i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f'{time.strftime("%H:%M")} [{i}/{len(tasks)}] {el/60:.1f} min  ETA {el/i*(len(tasks)-i)/60:.0f} min', flush=True)
    print('FIN', flush=True)

if __name__ == '__main__':
    main()
