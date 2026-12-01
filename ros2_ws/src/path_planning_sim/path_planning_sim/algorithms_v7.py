"""
Algoritmos V7 — Bioinspirados con semillas LOS y comparación justa.

Tres innovaciones respecto a V6:
  1. BIO_BASES_V7 = {'A*+LOS', 'Dijkstra+LOS'}:
       Los bioinspirados compiten directamente contra las rutas LOS (≈661),
       no contra A* crudo (≈678). La comparación pasa a ser significativa.

  2. los_to_k_waypoints() + mixed_los_population():
       Inicialización mixta: ~45% de individuos parten cerca de los waypoints LOS
       (explotación, con ruido aumentado a 4.0) y ~55% son aleatorios en espacio
       libre (exploración global). Los seeds LOS son extraídos directamente del
       camino ya suavizado, no de los quiebres del grid A*.

  3. Clases *_V7 con _V7Mixin:
       Sobreescriben _init_population() en todos los algoritmos bio mediante
       herencia múltiple (MRO), sin modificar el código V5/V6 existente.
       El nodo aplica path_shortcut() a la ruta bio si no tiene colisiones
       antes de comparar, igualando el post-proceso con el de los clásicos.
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

from path_planning_sim.algorithms_v6 import (
    MAZE, MAZE_ROWS, MAZE_COLS, W, H, MARGIN, GRID_RES,
    K, NP, MAX_GEN, COLLISION_PENALTY,
    _world_to_cell, _cell_to_world, _in_bounds_cell, _is_free_cell,
    _in_obstacle, nearest_free_point,
    segment_collision, path_cost, clamp, repair_waypoints,
    extract_turning_points, turning_point_population, random_population, eval_pop,
    BaseOptimizer, PSO, DE, GWO, ACO, GA, WOA, SSA,
    _build_grid, _neighbors, _reconstruct, _safe_cell_from_point,
    run_astar, run_dijkstra, repair_path,
    path_shortcut, run_astar_los, run_dijkstra_los,
)

K_V7 = K
BIO_BASES_V7 = {'A*+LOS', 'Dijkstra+LOS'}


def los_to_k_waypoints(los_path: np.ndarray, k: int) -> np.ndarray:
    """
    Extrae k waypoints interiores equiespaciados (por longitud de arco) del camino LOS.
    Sirve para inicializar bioinspirados desde la ruta ya suavizada, no desde el grid.
    """
    if los_path is None or len(los_path) < 2:
        return np.zeros((k, 2), dtype=float)
    if len(los_path) == 2:
        ts = np.linspace(0, 1, k + 2)[1:-1]
        return (los_path[0] + np.outer(ts, los_path[-1] - los_path[0])).copy()

    diffs  = np.diff(los_path, axis=0)
    segs   = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(segs)])
    total  = cumlen[-1]
    if total < 1e-9:
        ts = np.linspace(0, 1, k + 2)[1:-1]
        return (los_path[0] + np.outer(ts, los_path[-1] - los_path[0])).copy()

    ts  = np.linspace(0.0, total, k + 2)[1:-1]
    wps = []
    for t in ts:
        idx = int(np.searchsorted(cumlen, t)) - 1
        idx = int(np.clip(idx, 0, len(los_path) - 2))
        seg_len = segs[idx]
        if seg_len < 1e-9:
            wps.append(los_path[idx].copy())
        else:
            frac = float(np.clip((t - cumlen[idx]) / seg_len, 0.0, 1.0))
            wps.append(los_path[idx] + frac * diffs[idx])
    return np.array(wps, dtype=float)


def mixed_los_population(n: int, los_waypoints: np.ndarray, k: int,
                          noise_scale: float = 4.0,
                          explore_ratio: float = 0.55) -> np.ndarray:
    """
    Población mixta V7:
      - (1-explore_ratio)*n : seeds cercanos a waypoints LOS con ruido aumentado
      - explore_ratio*n     : individuos aleatorios en espacio libre (exploración global)
    """
    n_exploit = max(2, int(n * (1.0 - explore_ratio)))
    n_explore = n - n_exploit
    exploit = turning_point_population(n_exploit, los_waypoints, noise_scale)
    explore = random_population(n_explore, k)
    return np.vstack([exploit, explore])


class _V7Mixin:
    """
    Mixin que sobreescribe _init_population con inicialización mixta LOS.
    Gracias al MRO de Python, este método se resuelve antes que el de BaseOptimizer
    cuando se usa herencia múltiple (ej: PSO_V7(_V7Mixin, PSO)).
    """
    _noise   = 4.0
    _explore = 0.55

    def _init_population(self) -> np.ndarray:
        if self.turning_pts is not None and len(self.turning_pts) > 0:
            return mixed_los_population(
                NP, self.turning_pts, self.k,
                noise_scale=self._noise,
                explore_ratio=self._explore,
            )
        ts   = np.linspace(0, 1, self.k + 2)[1:-1]
        base = self.start + np.outer(ts, self.goal - self.start)
        pop  = []
        for _ in range(NP):
            ind = base.reshape(-1) + np.random.randn(self.dim) * 6.0
            pop.append(repair_waypoints(clamp(ind, self.k), self.k))
        return np.array(pop)


class PSO_V7(_V7Mixin, PSO): pass
class DE_V7(_V7Mixin, DE):   pass
class GWO_V7(_V7Mixin, GWO): pass
class ACO_V7(_V7Mixin, ACO): pass
class GA_V7(_V7Mixin, GA):   pass
class WOA_V7(_V7Mixin, WOA): pass
class SSA_V7(_V7Mixin, SSA): pass


ALGO_CONFIG_V7 = [
    (PSO_V7, dict(),                           'PSO',             'dodgerblue'),
    (DE_V7,  dict(strategy='rand/1'),          'DE/rand/1',       'royalblue'),
    (DE_V7,  dict(strategy='best/1'),          'DE/best/1',       'deepskyblue'),
    (DE_V7,  dict(strategy='curr-to-best/1'),  'DE/curr-to-best', 'steelblue'),
    (GWO_V7, dict(),                           'GWO',             'dimgray'),
    (ACO_V7, dict(),                           'ACO',             'saddlebrown'),
    (GA_V7,  dict(),                           'GA',              'mediumseagreen'),
    (WOA_V7, dict(),                           'WOA',             'darkorchid'),
    (SSA_V7, dict(),                           'SSA',             'tomato'),
    (None,   dict(fn=run_astar),               'A*',              'gold'),
    (None,   dict(fn=run_dijkstra),            'Dijkstra',        'orange'),
    (None,   dict(fn=run_astar_los),           'A*+LOS',          'limegreen'),
    (None,   dict(fn=run_dijkstra_los),        'Dijkstra+LOS',    'cyan'),
]
