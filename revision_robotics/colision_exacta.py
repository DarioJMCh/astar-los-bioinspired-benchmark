#!/usr/bin/env python3
"""Revisión Robotics (R2-5): comprobación EXACTA de colisiones de una polilínea en la rejilla.
Un tramo colisiona si atraviesa el interior de una celda ocupada (tocar un borde o un vértice de
celda se tolera: robot puntual). Se parte el tramo en los parámetros t donde cruza x o y enteros;
el punto medio de cada subtramo cae en el interior de una única celda. Se devuelve también la
longitud del tramo dentro de obstáculo (penetración).
Uso como módulo: exact_violation(P, MAZE) -> (longitud_dentro, n_tramos_malos).
Uso como script: recalcula A*+LOS y A*+descenso (lateral) en las 220 consultas y las comprueba."""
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
import os, sys, json, csv
import numpy as np
EPS = 1e-9

def seg_cells(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); d = b - a
    ts = [0.0, 1.0]
    for k in (0, 1):
        if abs(d[k]) > EPS:
            lo, hi = sorted((a[k], b[k]))
            for v in range(int(np.floor(lo)) + 1, int(np.ceil(hi))):
                ts.append((v - a[k]) / d[k])
    ts = np.unique(np.clip(ts, 0, 1))
    out = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        if t1 - t0 < 1e-12: continue
        m = a + 0.5 * (t0 + t1) * d
        out.append((int(np.floor(m[1])), int(np.floor(m[0])), (t1 - t0) * float(np.linalg.norm(d)), m))
    return out

def exact_violation(P, maze):
    P = np.asarray(P, float).reshape(-1, 2); R, C = maze.shape
    tot = 0.0; bad = 0
    for a, b in zip(P[:-1], P[1:]):
        L = 0.0
        for r, c, l, m in seg_cells(a, b):
            # tramo sobre una línea de rejilla: ocupa si AMBAS celdas vecinas están ocupadas
            onx = abs(m[0] - round(m[0])) < 1e-9; ony = abs(m[1] - round(m[1])) < 1e-9
            cand = [(r, c)]
            if onx: cand = [(r, int(round(m[0]))), (r, int(round(m[0])) - 1)]
            if ony: cand = [(int(round(m[1])), c), (int(round(m[1])) - 1, c)]
            occ = [not (0 <= rr < R and 0 <= cc < C) or bool(maze[rr, cc]) for rr, cc in cand]
            if all(occ): L += l
        if L > 1e-9: bad += 1; tot += L
    return tot, bad

def main():
    sys.path[:0] = [ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
    import movingai, planners
    qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
    rows = []
    for qd in qs:
        planners.configure(movingai.load_map(qd['map_path']), ROOT + '/ros2_ws/src/path_planning_sim', allow_reconfigure=True)
        import path_planning_sim.algorithms_v8 as v8
        v8.bind_map(); v8.VIA_K_MAX = 1024
        s = np.array([qd['start_col'] + .5, qd['start_row'] + .5]); g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
        pa = np.asarray(v8.run_astar(s, g)[0], float)
        plos = np.asarray(v8.run_astar_los(s, g)[0], float)
        via = v8.Via(pa, half_width=3.0); n = v8.k_for_via(via)
        pdes = np.asarray(v8.via_descent(via, s, g, n)[0], float)
        for nom, P in (('A*', pa), ('A*+LOS', plos), ('A*+descenso', pdes)):
            Lin, nb = exact_violation(P, v8.MAZE)
            rows.append(dict(map=qd['map'], query=qd['q'], method=nom, length=v8.path_length(P),
                             muestreo_colisiones=v8.count_collisions(P), exacto_tramos=nb, exacto_long_dentro=round(Lin, 6)))
    with open('colision_exacta_deterministas.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for nom in ('A*', 'A*+LOS', 'A*+descenso'):
        R_ = [r for r in rows if r['method'] == nom]; malas = [r for r in R_ if r['exacto_tramos'] > 0]
        pen = sorted(r['exacto_long_dentro'] for r in malas)
        print(f'{nom:12} consultas con corte de esquina: {len(malas)}/220', end='')
        if pen: print(f'  penetración total por ruta: mediana {np.median(pen):.4f}, máx {max(pen):.4f} celdas'
                      f'  ({100*np.median([r["exacto_long_dentro"]/r["length"] for r in malas]):.4f} % de la longitud)')
        else: print()

if __name__ == '__main__':
    main()
