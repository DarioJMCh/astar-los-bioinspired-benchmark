"""Prueba de exacto.py: (1) coincide con colision_exacta.py en rutas al azar; (2) con el test exacto activo,
A*+LOS y A*+descenso no cortan esquinas en las 220 consultas; (3) cuánto cambia la longitud de A*+LOS; (4) coste."""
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
import sys, json, time
import numpy as np
sys.path[:0] = [ROOT + '/revision_robotics', ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
import movingai, planners, exacto
from colision_exacta import exact_violation
qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
rng = np.random.default_rng(1)
G = np.asarray(movingai.load_map(qs[0]['map_path']), bool)
for _ in range(300):
    P = rng.uniform(0, 512, (rng.integers(2, 8), 2))
    a = exact_violation(P, G)[0]; b = exacto.inside_len(P[:-1], P[1:], G).sum()
    assert abs(a - b) < 1e-6, (a, b)
print('(1) inside_len == colision_exacta en 300 polilíneas al azar: OK')
import path_planning_sim.algorithms_v8 as v8
orig_los = {}
for qd in qs:
    planners.configure(movingai.load_map(qd['map_path']), ROOT + '/ros2_ws/src/path_planning_sim', allow_reconfigure=True)
    v8.bind_map()
    s = np.array([qd['start_col'] + .5, qd['start_row'] + .5]); g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
    orig_los[(qd['map'], qd['q'])] = v8.path_length(np.asarray(v8.run_astar_los(s, g)[0], float))
exacto.activar()
malas = {'A*+LOS': 0, 'A*+descenso': 0}; dL = []; t_los = 0
for qd in qs:
    planners.configure(movingai.load_map(qd['map_path']), ROOT + '/ros2_ws/src/path_planning_sim', allow_reconfigure=True)
    v8.bind_map(); v8.VIA_K_MAX = 1024
    s = np.array([qd['start_col'] + .5, qd['start_row'] + .5]); g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
    t = time.process_time(); plos = np.asarray(v8.run_astar_los(s, g)[0], float); t_los += time.process_time() - t
    pa = np.asarray(v8.run_astar(s, g)[0], float); via = v8.Via(pa, half_width=3.0); n = v8.k_for_via(via)
    pdes = np.asarray(v8.via_descent(via, s, g, n)[0], float)
    malas['A*+LOS'] += exact_violation(plos, v8.MAZE)[1] > 0
    malas['A*+descenso'] += exact_violation(pdes, v8.MAZE)[1] > 0
    dL.append(100 * (v8.path_length(plos) / orig_los[(qd['map'], qd['q'])] - 1))
dL = np.array(dL)
print('(2) con test exacto, rutas que cortan esquina:', malas)
print(f'(3) A*+LOS exacto vs original: cambia en {np.sum(np.abs(dL) > 1e-9)}/220 consultas; '
      f'Δ mediana entre las que cambian {np.median(dL[np.abs(dL) > 1e-9]) if np.any(np.abs(dL) > 1e-9) else 0:.4f} %, máx {dL.max():.4f} %')
print(f'(4) CPU total A*+LOS exacto en 220 consultas (máquina cargada): {t_los:.1f} s')
