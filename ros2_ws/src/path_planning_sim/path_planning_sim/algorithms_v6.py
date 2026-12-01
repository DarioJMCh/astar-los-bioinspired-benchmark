"""
Algoritmos de planificación V6 — extiende V5 con Line-of-Sight (LOS) shortcutting.

Idea tomada de optimize_path_min_breakpoints:
  Dado el path A*, desde cada punto salta al más lejano visible en línea recta.
  Reduce significativamente la longitud en laberintos con corredores anchos.

Diferencias respecto a V5:
  - path_shortcut(): shortcutting greedy por línea de visión.
  - path_shortcut(): suavizado geométrico determinista por línea de visión.
  - run_astar_los / run_dijkstra_los: clásicos con LOS incorporado.
  - BIO_BASES: A* y Dijkstra sirven como base para bio-inspirados.
  - ALGO_CONFIG: 4 clásicos (A*, Dijkstra, A*+LOS, Dijkstra+LOS) + 9 bio.
"""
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

import numpy as np
import time
import path_planning_sim.algorithms_v5 as _v5

# ─── Re-exportar todo de V5 para compatibilidad ───────────────────────────────
from path_planning_sim.algorithms_v5 import (
    MAZE, MAZE_ROWS, MAZE_COLS, W, H,
    MARGIN, GRID_RES, K, MAX_GEN, NP, COLLISION_PENALTY,
    _world_to_cell, _cell_to_world, _in_bounds_cell, _is_free_cell,
    _in_obstacle, nearest_free_point,
    segment_collision, path_cost, clamp, repair_waypoints,
    extract_turning_points, turning_point_population, random_population, eval_pop,
    BaseOptimizer, PSO, DE, GWO, ACO, GA, WOA, SSA,
    _build_grid, _neighbors, _reconstruct, _safe_cell_from_point,
    run_astar, run_dijkstra, repair_path,
)


# ─── LOS Shortcutting ─────────────────────────────────────────────────────────

def path_shortcut(path: np.ndarray) -> np.ndarray:
    """
    Shortcutting greedy por línea de visión (LOS).

    Desde cada punto del path, salta al punto más lejano al que se pueda
    llegar en línea recta sin cruzar paredes. Siempre produce un camino
    sin colisiones (verifica con segment_collision antes de saltar).

    Basado en: MazeSolverNeonCost.optimize_path_min_breakpoints.
    """
    if path is None or len(path) < 3:
        return path if path is not None else np.empty((0, 2))
    result = [path[0]]
    i = 0
    while i < len(path) - 1:
        farthest = i + 1
        for j in range(len(path) - 1, i, -1):
            if not segment_collision(path[i], path[j]):
                farthest = j
                break
        result.append(path[farthest])
        i = farthest
    return np.array(result, dtype=float)


# IMPORTANTE:
# En esta versión NO se parchea BaseOptimizer.get_final_path().
# Los bioinspirados se evalúan con su ruta cruda opt.get_path().
# Si una ruta bioinspirada cruza paredes o no mejora la base, se rechaza.


# ─── Clásicos con LOS ─────────────────────────────────────────────────────────

def run_astar_los(start: np.ndarray, goal: np.ndarray):
    """A* seguido de shortcutting greedy por línea de visión."""
    path, cost, elapsed = run_astar(start, goal)
    if np.isinf(cost) or path is None or len(path) < 2:
        return path, cost, elapsed
    short = path_shortcut(path)
    new_cost = float(np.sum(np.linalg.norm(np.diff(short, axis=0), axis=1)))
    return short, new_cost, elapsed


def run_dijkstra_los(start: np.ndarray, goal: np.ndarray):
    """Dijkstra seguido de shortcutting greedy por línea de visión."""
    path, cost, elapsed = run_dijkstra(start, goal)
    if np.isinf(cost) or path is None or len(path) < 2:
        return path, cost, elapsed
    short = path_shortcut(path)
    new_cost = float(np.sum(np.linalg.norm(np.diff(short, axis=0), axis=1)))
    return short, new_cost, elapsed


# ─── Configuración V6 ─────────────────────────────────────────────────────────

# Bases para los optimizadores bio-inspirados.
# Se optimiza sobre las rutas clásicas originales A* y Dijkstra.
# A*+LOS y Dijkstra+LOS quedan como fase geométrica determinista independiente.
BIO_BASES = {'A*', 'Dijkstra'}

ALGO_CONFIG = [
    (PSO,   dict(),                           'PSO',             'dodgerblue'),
    (DE,    dict(strategy='rand/1'),          'DE/rand/1',       'royalblue'),
    (DE,    dict(strategy='best/1'),          'DE/best/1',       'deepskyblue'),
    (DE,    dict(strategy='curr-to-best/1'),  'DE/curr-to-best', 'steelblue'),
    (GWO,   dict(),                           'GWO',             'dimgray'),
    (ACO,   dict(),                           'ACO',             'saddlebrown'),
    (GA,    dict(),                           'GA',              'mediumseagreen'),
    (WOA,   dict(),                           'WOA',             'darkorchid'),
    (SSA,   dict(),                           'SSA',             'tomato'),
    (None,  dict(fn=run_astar),               'A*',              'gold'),
    (None,  dict(fn=run_dijkstra),            'Dijkstra',        'orange'),
    (None,  dict(fn=run_astar_los),           'A*+LOS',          'limegreen'),
    (None,  dict(fn=run_dijkstra_los),        'Dijkstra+LOS',    'cyan'),
]
