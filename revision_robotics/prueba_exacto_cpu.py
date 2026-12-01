"""Compara CPU de A*+LOS con muestreo original y con test exacto escalar, alternando en la misma máquina,
y verifica que el escalar coincide con inside_len."""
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
G = np.asarray(movingai.load_map(qs[0]['map_path']), bool); Gl = G.tolist(); rng = np.random.default_rng(2)
for _ in range(3000):
    a, b = rng.uniform(-3, 515, 2), rng.uniform(-3, 515, 2)
    if rng.random() < 0.3: b = a + rng.uniform(-3, 3, 2)
    assert exacto.seg_hit(*a, *b, Gl, 512, 512) == (exacto.inside_len(a[None], b[None], G)[0] > 1e-9)
print('escalar == vectorizado en 3000 tramos: OK')
import path_planning_sim.algorithms_v5 as v5, path_planning_sim.algorithms_v6 as v6, path_planning_sim.algorithms_v8 as v8
orig = v5.segment_collision
exacto.activar(); nuevo = v5.segment_collision
def poner(f): v5.segment_collision = f; v6.segment_collision = f; v8.segment_collision = f
t = {'orig': 0.0, 'exacto': 0.0}; malas = 0
for qd in qs[::10]:                                   # q0 de cada mapa
    planners.configure(movingai.load_map(qd['map_path']), ROOT + '/ros2_ws/src/path_planning_sim', allow_reconfigure=True)
    v8.bind_map()
    s = np.array([qd['start_col'] + .5, qd['start_row'] + .5]); g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
    for nom, f in (('orig', orig), ('exacto', nuevo)):
        poner(f); c = time.process_time(); P = v8.run_astar_los(s, g)[0]; t[nom] += time.process_time() - c
        if nom == 'exacto': malas += exact_violation(np.asarray(P, float), v8.MAZE)[1] > 0
print(f"CPU A*+LOS en las 22 q0 (máquina cargada): original {t['orig']:.2f} s, exacto {t['exacto']:.2f} s; cortes con exacto: {malas}")
