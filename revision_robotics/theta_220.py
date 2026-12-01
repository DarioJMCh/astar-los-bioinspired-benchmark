#!/usr/bin/env python3
"""Revisión Robotics (R1-5): Theta* (Daniel et al., 2010; benchmark/planners.run_theta_star) en las 220 consultas.
Una corrida por consulta (determinista), secuencial, un proceso: longitud, factibilidad, vértices, suavidad y holgura
(mismas métricas que via_v8/pruebas_v2.geom_metrics) y CPU. Para comparar en las mismas condiciones se mide también
A*+LOS en la misma pasada. --exacto: comprobación exacta (exacto.py) en la línea de visión de Theta* y de LOS.
Uso: taskset -c 2 python3 theta_220.py [--exacto]   -> theta_220[_exacto].csv"""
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
import argparse, csv, json, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v8', ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
import movingai, planners, pruebas_v2 as P2
PKG = ROOT + '/ros2_ws/src/path_planning_sim'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exacto', action='store_true'); ap.add_argument('--prueba', action='store_true')
    a = ap.parse_args()
    import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6, path_planning_sim.algorithms_v8 as v8
    if a.exacto:
        import exacto; exacto.activar()
    qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
    if a.prueba: qs = [q for q in qs if q['map'] == 'lgt101d.map'][:3]
    OUT = f'{HERE}/theta_220{"_exacto" if a.exacto else ""}{"_prueba" if a.prueba else ""}.csv'
    cols = ['map', 'query', 'metodo', 'feasible', 'n_collisions', 'length', 'n_vertices', 'cpu_s', 'exacto',
            'turn_total_deg', 'turn_max_deg', 'n_dir_changes', 'curv_rms', 'clear_min', 'clear_mean', 'clear_p05']
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        DT = {}
        for i, q in enumerate(qs, 1):
            grid = movingai.load_map(q['map_path'])
            if q['map'] not in DT: DT = {q['map']: P2.chamfer_dt(~grid)}
            planners.configure(grid, PKG, allow_reconfigure=True); v8.bind_map()
            s = np.array([q['start_col'] + .5, q['start_row'] + .5]); g = np.array([q['goal_col'] + .5, q['goal_row'] + .5])
            for metodo, fn in (('Theta*', lambda: planners.run_theta_star(s, g)[0]), ('A*+LOS', lambda: v8.run_astar_los(s, g)[0])):
                tc = time.process_time(); P = np.asarray(fn(), float); cpu = time.process_time() - tc
                nc = int(v8.count_collisions(P))
                w.writerow(dict(map=q['map'], query=q['q'], metodo=metodo, feasible=int(nc == 0), n_collisions=nc,
                                length=float(v8.path_length(P)), n_vertices=len(P), cpu_s=round(cpu, 5), exacto=int(a.exacto),
                                **P2.geom_metrics(P, DT[q['map']])))
            fh.flush()
            if i % 22 == 0 or a.prueba: print(f'{time.strftime("%H:%M")} {i}/{len(qs)} {q["map"]} q{q["q"]}', flush=True)
    print('FIN ->', OUT)

if __name__ == '__main__':
    main()
