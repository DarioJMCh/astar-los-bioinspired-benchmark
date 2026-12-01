#!/usr/bin/env python3
"""
Estudio principal v2 — 22 mapas x 10 consultas.

Cambios respecto de pruebas_22mapas.py:
  · 10 consultas por mapa (results/consultas_22mapas.json) en vez de 1.
    La unidad de analisis pasa de 22 a 220 pares en la estadistica pareada.
  · A*+QP ELIMINADO del estudio. La formulacion de energia cuadratica sin
    comprobacion de colision en la aceptacion del paso resultaba infactible en
    20 de 22 mapas; no es un competidor valido y no se reporta.
  · 3 semillas por (consulta, optimizador) en vez de 30. Con 220 consultas la
    varianza de consulta domina sobre la varianza de semilla (sigma ~ 0.015 en
    L/L(A*)), de modo que mas consultas compran mas potencia que mas semillas.
  · Escritura incremental y cola ordenada POR CONSULTA: si la corrida se corta,
    lo terminado es un subconjunto completo (menos consultas, todos los mapas).

Familias:
  A*             referencia cruda
  A*+LOS         techo geometrico determinista
  A*+descenso    descenso por coordenadas en la via de A* crudo (control)
  BIO_SOLO       9 bioinspirados sin semilla ni corredor (v5, k=8)
  BIO@A*         9 bioinspirados dentro de la via de A* crudo (V8)

Uso:  python3 pruebas_v2.py --reps 3
"""
from __future__ import annotations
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
import argparse, csv as csvmod, json, os, sys, time, zlib
import multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = ROOT + '/benchmark'
PKG = ROOT + '/ros2_ws/src/path_planning_sim'
sys.path[:0] = [BENCH, PKG]
import movingai

QUERIES_JSON = os.path.join(HERE, 'results', 'consultas_22mapas.json')
OUT_LONG = os.path.join(HERE, 'results', 'pruebas_v2_long.csv')

HALF_WIDTH = 3.0
VIA_K_MAX_OVERRIDE = 1024
RESAMPLE_STEP = 0.5
K_TURN_PENALTY = 2.0 / (np.pi / 2.0)

BIO_NAMES = ['PSO', 'DE/rand/1', 'DE/best/1', 'DE/curr-to-best',
             'GWO', 'ACO', 'GA', 'WOA', 'SSA']
DET_FAMS = ['A*', 'A*+LOS', 'A*+descenso']
BIO_FAMS = ['BIO_SOLO', 'BIO@A*']

DT_CACHE: dict[str, np.ndarray] = {}
Q: dict[tuple, dict] = {}


# ─────────────────────── geometria / energia (identico a v1) ────────────────
def chamfer_dt(free: np.ndarray) -> np.ndarray:
    INF = 1e9
    a, b = 1.0, float(np.sqrt(2.0))
    D = np.where(free, INF, 0.0).astype(np.float64)
    rows, cols = D.shape
    for r in range(rows):
        row = D[r]
        if r > 0:
            up = D[r - 1]
            row = np.minimum(row, up + a)
            row[1:] = np.minimum(row[1:], up[:-1] + b)
            row[:-1] = np.minimum(row[:-1], up[1:] + b)
        for c in range(1, cols):
            v = row[c - 1] + a
            if v < row[c]:
                row[c] = v
        D[r] = row
    for r in range(rows - 1, -1, -1):
        row = D[r]
        if r < rows - 1:
            dn = D[r + 1]
            row = np.minimum(row, dn + a)
            row[:-1] = np.minimum(row[:-1], dn[1:] + b)
            row[1:] = np.minimum(row[1:], dn[:-1] + b)
        for c in range(cols - 2, -1, -1):
            v = row[c + 1] + a
            if v < row[c]:
                row[c] = v
        D[r] = row
    return D


def resample(P, step):
    P = np.asarray(P, float)
    if len(P) < 2:
        return P
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return P
    n = max(2, int(np.ceil(s[-1] / step)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])])


def _wrap(a):
    return np.mod(a + np.pi, 2 * np.pi) - np.pi


def path_length_np(P):
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))


def geom_metrics(P, DT):
    out = dict(turn_total_deg=0.0, turn_max_deg=0.0, n_dir_changes=0,
               bending_energy=0.0, curv_rms=0.0, curv_abs_integral=0.0,
               jerk_sq=0.0, cost_turn_pen='', clear_min='', clear_mean='',
               clear_p05='')
    if P is None or len(P) < 2:
        return out
    out['cost_turn_pen'] = path_length_np(P)
    if len(P) >= 3:
        v = np.diff(P, axis=0)
        th = np.arctan2(v[:, 1], v[:, 0])
        dth = _wrap(np.diff(th)); adth = np.abs(dth)
        out['turn_total_deg'] = float(np.degrees(adth.sum()))
        out['turn_max_deg'] = float(np.degrees(adth.max()))
        sig = np.sign(dth); sig = sig[adth > np.radians(2.0)]
        out['n_dir_changes'] = int(np.sum(np.abs(np.diff(sig)) > 1)) if len(sig) > 1 else 0
        out['cost_turn_pen'] = path_length_np(P) + K_TURN_PENALTY * float(adth.sum())
    R = resample(P, RESAMPLE_STEP)
    if len(R) >= 3:
        v = np.diff(R, axis=0)
        ds = np.linalg.norm(v, axis=1)
        th = np.arctan2(v[:, 1], v[:, 0])
        dth = _wrap(np.diff(th))
        dsm = np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-9)
        kap = dth / dsm
        out['bending_energy'] = float(np.sum(kap ** 2 * dsm))
        out['curv_rms'] = float(np.sqrt(np.mean(kap ** 2)))
        out['curv_abs_integral'] = float(np.sum(np.abs(kap) * dsm))
        if len(kap) >= 2:
            out['jerk_sq'] = float(np.sum(np.diff(kap) ** 2))
    if DT is not None:
        rr = np.clip(np.floor(R[:, 1]).astype(int), 0, DT.shape[0] - 1)
        cc = np.clip(np.floor(R[:, 0]).astype(int), 0, DT.shape[1] - 1)
        cl = DT[rr, cc]
        out['clear_min'] = float(cl.min())
        out['clear_mean'] = float(cl.mean())
        out['clear_p05'] = float(np.percentile(cl, 5))
    return out


# ────────────────────────────── una corrida ─────────────────────────────────
def run_one(task):
    m, qi, family, opt_name, rep = task
    import planners
    qd = Q[(m, qi)]
    grid = movingai.load_map(qd['map_path'])
    planners.configure(grid, PKG, allow_reconfigure=True)
    import path_planning_sim.algorithms_v8 as v8
    import path_planning_sim.algorithms_v5 as v5
    v8.bind_map()
    v8.VIA_K_MAX = VIA_K_MAX_OVERRIDE

    _mask = {'calls': 0, 'points': 0}
    _raw = v8.free_mask

    def _fm(pts):
        out = _raw(pts)
        _mask['calls'] += 1
        _mask['points'] += int(out.size)
        return out
    v8.free_mask = _fm

    s = np.array([qd['start_col'] + .5, qd['start_row'] + .5])
    g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
    DT = DT_CACHE.get(m)

    row = dict(map=m, rank=qd['rank'], query=qi, source=qd['source'],
               detour_map=qd['detour_map'], family=family,
               optimizer=opt_name or '-', rep=rep, straight=qd['straight'],
               nfe='', conv_gen='', sweeps='', k_stations='', seed_violation='')
    seed_int = zlib.adler32(f'{m}|{qi}|{family}|{opt_name}|{rep}'.encode()) & 0xffffffff

    planners.reset_ops()
    tw = time.perf_counter(); tc = time.process_time()
    err = ''
    try:
        if family == 'A*':
            P = v8.run_astar(s, g)[0]; method = 'A*'
        elif family == 'A*+LOS':
            P = v8.run_astar_los(s, g)[0]; method = 'A*+LOS'
        elif family == 'A*+descenso':
            pa = v8.run_astar(s, g)[0]
            via = v8.Via(pa, half_width=HALF_WIDTH)
            n = v8.k_for_via(via)
            P, _d, _c, sw = v8.via_descent(via, s, g, n)
            row['sweeps'] = sw; row['k_stations'] = n
            method = 'A*+descenso'
        elif family == 'BIO@A*':
            np.random.seed(seed_int)
            base = v8.run_astar(s, g)[0]
            via = v8.Via(base, half_width=HALF_WIDTH)
            n = v8.k_for_via(via)
            row['seed_violation'] = float(via.seed_violation(n))
            cls, kw, _n, _c = v8.ALGO_CONFIG_V8[BIO_NAMES.index(opt_name)]
            o = cls(start=s, goal=g, color='k', via=via,
                    turning_points=via.encode_seed(n), **kw)
            for gen in range(1, v8.MAX_GEN + 1):
                o.step(gen)
            P = o.get_path()
            row['nfe'] = v8.NP * (v8.MAX_GEN + 1)
            row['conv_gen'] = o.converged_at if o.converged_at is not None else ''
            row['k_stations'] = n
            method = f'BIO@A*:{opt_name}'
        elif family == 'BIO_SOLO':
            np.random.seed(seed_int)
            cls, kw, _n, _c = v5.ALGO_CONFIG[BIO_NAMES.index(opt_name)]
            o = cls(**{**kw, 'start': s, 'goal': g, 'color': 'k',
                       'turning_points': None})
            for gen in range(1, v5.MAX_GEN + 1):
                o.step(gen)
            P = o.get_path()
            row['nfe'] = v5.NP * (v5.MAX_GEN + 1)
            row['conv_gen'] = o.converged_at if o.converged_at is not None else ''
            row['k_stations'] = o.k
            method = f'BIO_SOLO:{opt_name}'
        else:
            raise ValueError(family)
    except Exception as e:
        err = f'{type(e).__name__}: {e}'; P = None
        method = f'{family}:{opt_name}' if opt_name else family

    wall = time.perf_counter() - tw
    cpu = time.process_time() - tc
    ops = planners.read_ops()
    base = dict(method=method, error=err, wall_s=wall, cpu_s=cpu,
                collision_checks=ops['collision_checks'],
                node_expansions=ops['node_expansions'],
                mask_calls=_mask['calls'], mask_points=_mask['points'])
    if P is None:
        row.update(base, feasible=0, n_collisions='', length='',
                   n_vertices=0, n_interior=0, **geom_metrics(None, None))
        return row
    P = np.asarray(P, float)
    nc = int(v8.count_collisions(P))
    row.update(base, feasible=int(nc == 0), n_collisions=nc,
               length=float(v8.path_length(P)), n_vertices=len(P),
               n_interior=max(0, len(P) - 2), **geom_metrics(P, DT))
    return row


LONG_COLS = ['map', 'rank', 'query', 'source', 'detour_map', 'family', 'method',
             'optimizer', 'rep', 'feasible', 'n_collisions', 'error',
             'length', 'L_over_straight', 'L_over_astar', 'L_over_los',
             'n_vertices', 'n_interior', 'wall_s', 'cpu_s',
             'collision_checks', 'node_expansions', 'mask_calls', 'mask_points',
             'obstacle_queries', 'nfe', 'conv_gen', 'sweeps', 'k_stations',
             'seed_violation', 'turn_total_deg', 'turn_max_deg',
             'n_dir_changes', 'bending_energy', 'curv_rms',
             'curv_abs_integral', 'jerk_sq', 'cost_turn_pen', 'clear_min',
             'clear_mean', 'clear_p05', 'straight']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--procs', type=int, default=os.cpu_count())
    ap.add_argument('--max-queries', type=int, default=10)
    a = ap.parse_args()

    global Q
    qs = json.load(open(QUERIES_JSON))
    qs = [x for x in qs if x['q'] < a.max_queries]
    Q = {(x['map'], x['q']): x for x in qs}
    maps = sorted({x['map'] for x in qs}, key=lambda m: min(
        x['rank'] for x in qs if x['map'] == m))
    nq = max(x['q'] for x in qs) + 1

    t_start = time.time()
    print(f'{len(maps)} mapas x {nq} consultas x {a.reps} semillas · '
          f'{a.procs} procesos', flush=True)
    print('transformada de distancia por mapa...', flush=True)
    for m in maps:
        grid = movingai.load_map(Q[(m, 0)]['map_path'])
        DT_CACHE[m] = chamfer_dt(~grid)
    print(f'  {len(DT_CACHE)} mapas listos ({time.time()-t_start:.0f}s)', flush=True)

    # cola ordenada POR CONSULTA: si se corta, quedan consultas completas
    tasks = []
    for qi in range(nq):
        for m in maps:
            if (m, qi) not in Q:
                continue
            for fam in DET_FAMS:
                tasks.append((m, qi, fam, None, 0))
            for r in range(a.reps):
                for opt in BIO_NAMES:
                    for fam in BIO_FAMS:
                        tasks.append((m, qi, fam, opt, r))
    print(f'\n{len(tasks)} corridas', flush=True)

    fh = open(OUT_LONG, 'w', newline='')
    w = csvmod.DictWriter(fh, fieldnames=LONG_COLS, extrasaction='ignore')
    w.writeheader()
    rows = []
    t0 = time.time()
    with mp.get_context('fork').Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap(run_one, tasks, chunksize=1), 1):
            r['obstacle_queries'] = (r.get('collision_checks', 0) or 0) + \
                                    (r.get('mask_points', 0) or 0)
            rows.append(r); w.writerow(r)
            if i % 100 == 0:
                fh.flush()
            if i % 200 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f'  [{i}/{len(tasks)}] {el/60:.1f} min  '
                      f'ETA {el/i*(len(tasks)-i)/60:.0f} min', flush=True)
    fh.close()
    print(f'corridas terminadas en {(time.time()-t0)/60:.1f} min', flush=True)

    # normalizaciones y reescritura ordenada
    ref = {}
    for r in rows:
        k = (r['map'], r['query'])
        if r['family'] == 'A*' and r['length'] != '':
            ref.setdefault(k, {})['a'] = r['length']
        if r['family'] == 'A*+LOS' and r['length'] != '':
            ref.setdefault(k, {})['l'] = r['length']
    for r in rows:
        d = ref.get((r['map'], r['query']), {})
        L = r['length']
        r['L_over_straight'] = L / r['straight'] if L != '' and r['straight'] else ''
        r['L_over_astar'] = L / d['a'] if L != '' and d.get('a') else ''
        r['L_over_los'] = L / d['l'] if L != '' and d.get('l') else ''
    with open(OUT_LONG, 'w', newline='') as f2:
        w2 = csvmod.DictWriter(f2, fieldnames=LONG_COLS, extrasaction='ignore')
        w2.writeheader()
        for r in sorted(rows, key=lambda r: (maps.index(r['map']), r['query'],
                                             r['family'], str(r['optimizer']),
                                             r['rep'])):
            w2.writerow(r)
    print(f'\nCSV -> {OUT_LONG}  ({len(rows)} filas)')

    # resumen rapido
    def sel(fam, opt=None, feas=True):
        return [r for r in rows if r['family'] == fam
                and (opt is None or r['optimizer'] == opt)
                and (not feas or r['feasible'] == 1)]
    print(f"\n{'metodo':22}{'factible':>12}{'L/L(A*) medio':>16}")
    for fam in DET_FAMS:
        g = sel(fam); al = [r['L_over_astar'] for r in g if r['L_over_astar'] != '']
        print(f'{fam:22}{len(g):>6}/{len([r for r in rows if r["family"]==fam]):<5}'
              f'{np.mean(al):>16.4f}')
    for fam in BIO_FAMS:
        for opt in BIO_NAMES:
            g = sel(fam, opt); tot = len([r for r in rows if r['family'] == fam
                                          and r['optimizer'] == opt])
            al = [r['L_over_astar'] for r in g if r['L_over_astar'] != '']
            mu = np.mean(al) if al else float('nan')
            print(f'{fam+":"+opt:22}{len(g):>6}/{tot:<5}{mu:>16.4f}')
    print(f'\nTOTAL {(time.time()-t_start)/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
