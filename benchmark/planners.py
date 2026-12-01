"""
Adaptador que expone los planificadores de la tesis sobre una grilla arbitraria.

No reimplementa los algoritmos: importa los módulos reales
(`algorithms_v5/v6/v7` del paquete ROS 2 `path_planning_sim`) y sustituye la
grilla global, la misma técnica que ya usa `algorithms_esc3.py`. Así los
resultados del banco de pruebas son directamente comparables con los de la
tesis, sin riesgo de que una reimplementación divergiera del original.

Tres modificaciones deliberadas respecto al código original, todas verificadas:

1. `segment_collision` vectorizado. Predicado idéntico (mismo muestreo cada 0.20
   unidades), 6.4x más rápido. Verificado: 0 discrepancias en 4000 pares
   aleatorios de puntos.
2. Coste diagonal exacto `sqrt(2)` en lugar de la constante 1.4142. Necesario
   para que A* reproduzca exactamente el óptimo publicado en los .scen; con
   1.4142 el error relativo era de 1.5e-5.
3. Contador de evaluaciones de la función objetivo, para reportar el coste
   computacional en una unidad independiente del hardware.

Los módulos usan variables globales de módulo, por lo que `configure()` debe
llamarse UNA vez por proceso y ANTES de cualquier planificación. Con
multiprocessing, úsese como `initializer` del Pool.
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

import sys
import numpy as np

_STATE: dict = {'configured': False}

# Registro UNICO. Antes esta lista estaba escrita a mano aqui e incluia ACO,
# mientras el protocolo principal usa ACO-R: dos partes del mismo codigo
# discrepaban sobre que se esta evaluando.
from optimizer_registry import (PRINCIPAL_OPTIMIZERS,        # noqa: E402
                                SUPPLEMENTARY_OPTIMIZERS)
from optimizer_registry import BASE_NAMES as _BASE_NAMES     # noqa: E402

OPTIMIZER_NAMES = list(PRINCIPAL_OPTIMIZERS)   # 9 metodos, con ACO-R, sin ACO
BASE_NAMES = list(_BASE_NAMES)


_PRISTINE: dict = {}


def configure(grid: np.ndarray, pkg_path: str, margin: float = 1.0,
              allow_reconfigure: bool = False) -> None:
    """
    Ata los módulos de planificación a `grid` (True = obstáculo).

    Reentrancia: esta función SUSTITUYE varias funciones de `algorithms_v5` por
    envoltorios (colisión vectorizada, coste diagonal exacto, contadores). Si se
    llamara dos veces sin precaución, envolvería envoltorios y el segundo mapa
    seguiría usando la grilla del primero — defecto detectado en el piloto v2,
    donde un caso sintético fallaba silenciosamente por esta causa.

    Solución: se guardan las funciones ORIGINALES la primera vez y cada
    reconfiguración parte siempre de ellas.
    """
    if _STATE.get('configured') and not allow_reconfigure:
        raise RuntimeError('configure() ya fue llamado en este proceso; '
                           'usa allow_reconfigure=True si es deliberado')

    if pkg_path not in sys.path:
        sys.path.insert(0, pkg_path)

    import path_planning_sim.algorithms_v5 as v5

    # Primera vez: memorizar los originales. Después: restaurarlos antes de
    # volver a envolver, para no anidar envoltorios.
    if not _PRISTINE:
        _PRISTINE.update(segment_collision=v5.segment_collision,
                         _neighbors=v5._neighbors,
                         path_cost=v5.path_cost,
                         eval_pop=v5.eval_pop,
                         K=v5.K, NP=v5.NP, MAX_GEN=v5.MAX_GEN)
    else:
        v5.segment_collision = _PRISTINE['segment_collision']
        v5._neighbors = _PRISTINE['_neighbors']
        v5.path_cost = _PRISTINE['path_cost']
        v5.eval_pop = _PRISTINE['eval_pop']
        for _n in ('nearest_free_point', 'repair_waypoints', 'random_population',
                   'turning_point_population'):
            if _n in _PRISTINE:
                setattr(v5, _n, _PRISTINE[_n])
        v5.K = _PRISTINE['K']
        v5.NP = _PRISTINE['NP']
        v5.MAX_GEN = _PRISTINE['MAX_GEN']
        _STATE.clear()

    rows, cols = grid.shape
    v5.MAZE = grid
    v5.MAZE_ROWS = rows
    v5.MAZE_COLS = cols
    v5.W = float(cols)
    v5.H = float(rows)
    v5.MARGIN = float(margin)

    # --- (1) colisión de segmento vectorizada, predicado idéntico -------------
    sample_step = 0.20

    def segment_collision(p0, p1):
        vec = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
        dist = float(np.linalg.norm(vec))
        if dist < 1e-6:
            r, c = int(np.floor(p0[1])), int(np.floor(p0[0]))
            return not (0 <= r < rows and 0 <= c < cols and not grid[r, c])
        n = max(int(dist / sample_step) + 2, 3)
        pts = np.asarray(p0, dtype=float) + np.outer(np.linspace(0.0, 1.0, n), vec)
        rr = np.floor(pts[:, 1]).astype(np.intp)
        cc = np.floor(pts[:, 0]).astype(np.intp)
        if (rr < 0).any() or (rr >= rows).any() or (cc < 0).any() or (cc >= cols).any():
            return True
        return bool(grid[rr, cc].any())

    v5.segment_collision = segment_collision

    # --- (2) coste diagonal exacto -------------------------------------------
    _SQRT2 = float(np.sqrt(2.0))

    def _neighbors(r, c, n_rows, n_cols, free):
        out = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n_rows and 0 <= nc < n_cols and free[nr, nc]):
                continue
            if dr != 0 and dc != 0:
                # prohíbe cortar esquinas entre dos obstáculos
                if not (free[r + dr, c] and free[r, c + dc]):
                    continue
            out.append((nr, nc, 1.0 if abs(dr) + abs(dc) == 1 else _SQRT2))
        return out

    v5._neighbors = _neighbors

    # --- (3) contador de evaluaciones ----------------------------------------
    # Se cuenta SOLO en path_cost, que es la operación atómica: `eval_pop`
    # delega en path_cost una vez por individuo, de modo que envolver ambos
    # contaría el doble para los optimizadores que usan eval_pop.
    counter = {'n': 0}
    raw_path_cost = v5.path_cost

    # ── PLAZO COMPARTIDO ─────────────────────────────────────────────────────
    # `dl['d']` es None en modo B-EVAL. Los ganchos comprueban `is not None`
    # ANTES de tocar el reloj, de modo que sin plazo el coste añadido es una
    # comparacion de identidad y el resultado es bit a bit identico.
    # Se engancha en las PRIMITIVAS, no en GA: los nueve optimizadores obtienen
    # la misma interfaz sin tocar el codigo de la tesis.
    dl = {'d': None}

    def path_cost(vec_flat, start, goal, k=None):
        d = dl['d']
        if d is not None:
            d.check('evaluation.before')          # antes de cada evaluacion
        counter['n'] += 1
        r = raw_path_cost(vec_flat, start, goal, v5.K if k is None else k)
        if d is not None:
            d.check('evaluation.after')           # despues de cada evaluacion
        return r

    v5.path_cost = path_cost

    # reparacion: un punto por waypoint reparado
    if hasattr(v5, 'nearest_free_point'):
        _PRISTINE.setdefault('nearest_free_point', v5.nearest_free_point)
        _raw_nfp = _PRISTINE['nearest_free_point']

        def nearest_free_point(p):
            d = dl['d']
            if d is not None:
                d.check('repair.waypoint')
            return _raw_nfp(p)

        v5.nearest_free_point = nearest_free_point

    if hasattr(v5, 'repair_waypoints'):
        _PRISTINE.setdefault('repair_waypoints', v5.repair_waypoints)
        _raw_rep = _PRISTINE['repair_waypoints']

        def repair_waypoints(vec_flat, k=None):
            d = dl['d']
            if d is not None:
                d.check('repair.before_individual')
            return _raw_rep(vec_flat, v5.K if k is None else k)

        v5.repair_waypoints = repair_waypoints

    # construccion de poblacion: es lo que dispara el pico de 1181 ms de GA en
    # bg512 (reinyeccion por estancamiento). Se comprueba por individuo.
    for _pname in ('random_population', 'turning_point_population'):
        if hasattr(v5, _pname):
            _PRISTINE.setdefault(_pname, getattr(v5, _pname))
            _raw_pop = _PRISTINE[_pname]

            def _mk(raw, tag):
                def wrapped(*a, **kw):
                    d = dl['d']
                    if d is not None:
                        d.check(f'population.{tag}')
                    return raw(*a, **kw)
                return wrapped

            setattr(v5, _pname, _mk(_raw_pop, _pname))

    # ── Contadores de coste comparables entre familias de planificadores ──────
    # Decir que A* usa "0 evaluaciones" es engañoso: no llama a path_cost, pero
    # sí expande nodos y comprueba colisiones, y Theta* además comprueba línea de
    # visión. Estos contadores permiten comparar coste en unidades que ambas
    # familias sí comparten.
    ops = {'collision_checks': 0, 'node_expansions': 0}

    _seg = v5.segment_collision

    def counting_seg(p0, p1):
        d = dl['d']
        if d is not None:
            d.check('collision_check')
        ops['collision_checks'] += 1
        return _seg(p0, p1)

    v5.segment_collision = counting_seg

    _nb = v5._neighbors

    def counting_neighbors(r, c, rows_, cols_, free_):
        d = dl['d']
        if d is not None:
            d.check('astar.node_expansion')       # A* auxiliar de reparacion
        ops['node_expansions'] += 1
        return _nb(r, c, rows_, cols_, free_)

    v5._neighbors = counting_neighbors

    # v6/v7 copian nombres de v5 al importarse: importar DESPUÉS del parcheo.
    import path_planning_sim.algorithms_v6 as v6
    import path_planning_sim.algorithms_v7 as v7

    # Si ya estaban importados de una configuración anterior, conservan por VALOR
    # los envoltorios de la grilla antigua (`from ... import segment_collision`).
    # Hay que repropagar los actuales o `path_shortcut` seguiría comprobando
    # colisiones contra el mapa anterior. Defecto detectado por el caso sintético
    # S4 del piloto v2.
    for _mod in (v6, v7):
        for _name in ('segment_collision', '_neighbors', 'path_cost', 'eval_pop',
                      'nearest_free_point', 'repair_waypoints',
                      'random_population', 'turning_point_population'):
            if hasattr(_mod, _name):
                setattr(_mod, _name, getattr(v5, _name))

    _STATE.update(
        deadline_slot=dl,
        configured=True, v5=v5, v6=v6, v7=v7,
        counter=counter, ops=ops, grid=grid, rows=rows, cols=cols,
    )


def reset_ops() -> None:
    _STATE['ops'].update(collision_checks=0, node_expansions=0)


def read_ops() -> dict:
    return dict(_STATE['ops'])


def params() -> dict:
    """Parámetros efectivos de los optimizadores (para el registro de metadatos)."""
    v5 = _STATE['v5']
    return {
        'K': int(v5.K), 'NP': int(v5.NP), 'MAX_GEN': int(v5.MAX_GEN),
        'COLLISION_PENALTY': float(v5.COLLISION_PENALTY),
        'MARGIN': float(v5.MARGIN), 'GRID_RES': float(v5.GRID_RES),
        'seed_explore_ratio': 0.55, 'seed_noise_scale': 4.0,
        'collision_sample_step': 0.20, 'diagonal_cost': 'sqrt(2)',
    }


def optimizer_hyperparameters(start: np.ndarray, goal: np.ndarray) -> dict:
    """
    Hiperparámetros internos efectivos de cada optimizador.

    Se obtienen instanciando cada uno y leyendo sus atributos, en lugar de
    transcribirlos a mano, para que lo declarado en el artículo no pueda
    divergir del código. Un revisor los pedirá: sin ellos, "usamos los mismos
    parámetros para todos" no es verificable.
    """
    v5, v7 = _STATE['v5'], _STATE['v7']
    interesting = ('w', 'c1', 'c2', 'F', 'Cr', 'strategy', 'q', 'xi',
                   'eta', 'pm_base', 'STAG_LIMIT', '_noise', '_explore')
    ctors = {
        'PSO': lambda: v7.PSO_V7(start, goal),
        'DE/rand/1': lambda: v7.DE_V7('rand/1', start, goal, 'k'),
        'DE/best/1': lambda: v7.DE_V7('best/1', start, goal, 'k'),
        'DE/curr-to-best': lambda: v7.DE_V7('curr-to-best/1', start, goal, 'k'),
        'GWO': lambda: v7.GWO_V7(start, goal),
        'ACO-R': lambda: make_aco_r()(start, goal),   # principal
        'ACO': lambda: v7.ACO_V7(start, goal),        # suplementario
        'GA': lambda: v7.GA_V7(start, goal),
        'WOA': lambda: v7.WOA_V7(start, goal),
        'SSA': lambda: v7.SSA_V7(start, goal),
    }
    out = {}
    for name, ctor in ctors.items():
        try:
            o = ctor()
            out[name] = {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                         for k in interesting
                         if (v := getattr(o, k, None)) is not None}
            out[name]['k_waypoints'] = int(o.k)
            out[name]['dim'] = int(o.dim)
        except Exception as exc:
            out[name] = {'error': f'{type(exc).__name__}: {exc}'}
    return out


def path_length(path: np.ndarray) -> float:
    if path is None or len(path) < 2:
        return float('inf')
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def count_collisions(path: np.ndarray) -> int:
    sc = _STATE['v5'].segment_collision
    return int(sum(1 for i in range(len(path) - 1) if sc(path[i], path[i + 1])))


def baselines(start: np.ndarray, goal: np.ndarray) -> dict:
    """
    Los 4 planificadores deterministas. Se calculan una sola vez: no tienen
    componente estocástica.

    Devuelve, por nombre: camino, longitud, y el coste en grilla de A*/Dijkstra
    (comparable con el óptimo publicado en el .scen).
    """
    v5, v6 = _STATE['v5'], _STATE['v6']
    out = {}

    for name, fn in (('A*', v5.run_astar), ('Dijkstra', v5.run_dijkstra)):
        path, grid_cost, _ = fn(start, goal)
        out[name] = {'path': path, 'length': path_length(path), 'grid_cost': float(grid_cost)}

    for name, src in (('A*+LOS', 'A*'), ('Dijkstra+LOS', 'Dijkstra')):
        path = v6.path_shortcut(out[src]['path'])
        out[name] = {'path': path, 'length': path_length(path), 'grid_cost': float('nan')}

    # Línea base fuerte de ángulo libre.
    tpath, tcost, _ = run_theta_star(start, goal)
    out['Theta*'] = {'path': tpath, 'length': path_length(tpath),
                     'grid_cost': float(tcost)}

    return out


def run_theta_star(start: np.ndarray, goal: np.ndarray):
    """
    Theta* (Daniel et al., 2010): búsqueda de ángulo libre sobre la grilla.

    Es la línea base FUERTE del artículo. A diferencia de A*+LOS, que suaviza
    a posteriori un camino restringido a la grilla, Theta* propaga el padre por
    línea de visión DURANTE la búsqueda, de modo que explora directamente el
    espacio de caminos de ángulo libre. Sin este planificador, un revisor puede
    objetar con razón que la comparación se hizo contra una referencia débil.

    La comprobación de visibilidad usa el mismo predicado `segment_collision`
    que el resto del banco, para que la comparación sea homogénea.

    Devuelve (camino_en_mundo, coste, segundos).
    """
    import heapq
    import time

    v5 = _STATE['v5']
    grid = _STATE['grid']
    rows, cols = _STATE['rows'], _STATE['cols']
    free = ~grid

    s = v5._safe_cell_from_point(start)
    g = v5._safe_cell_from_point(goal)
    c2w = v5._cell_to_world
    seg_coll = v5.segment_collision

    def euclid(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    def line_of_sight(a, b):
        return not seg_coll(c2w(a), c2w(b))

    t0 = time.perf_counter()
    g_score = {s: 0.0}
    parent = {s: s}
    open_heap = [(euclid(s, g), s)]
    closed = set()

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur == g:
            chain = [cur]
            while parent[chain[-1]] != chain[-1]:
                chain.append(parent[chain[-1]])
            chain.reverse()
            path = np.array([c2w(c) for c in chain], dtype=float)
            return path, g_score[g], time.perf_counter() - t0
        if cur in closed:
            continue
        closed.add(cur)

        for nr, nc, _w in v5._neighbors(cur[0], cur[1], rows, cols, free):
            nb = (nr, nc)
            if nb in closed:
                continue
            p = parent[cur]
            # Camino 2: enlazar con el abuelo si hay línea de visión.
            if line_of_sight(p, nb):
                cand_g = g_score[p] + euclid(p, nb)
                cand_parent = p
            else:
                cand_g = g_score[cur] + euclid(cur, nb)
                cand_parent = cur
            if cand_g < g_score.get(nb, np.inf):
                g_score[nb] = cand_g
                parent[nb] = cand_parent
                heapq.heappush(open_heap, (cand_g + euclid(nb, g), nb))

    fallback = np.vstack([v5.nearest_free_point(start), v5.nearest_free_point(goal)])
    return fallback, float('inf'), time.perf_counter() - t0


def path_complexity(path: np.ndarray, turn_deg: float = 15.0) -> dict:
    """
    Estadisticos de complejidad geometrica de una polilinea de REFERENCIA.

    Definicion de `reference_vertex_count` (antes `V`)
    -------------------------------------------------
    Numero de vertices interiores de la ruta determinista de referencia DESPUES
    del simplificador especificado. Es una propiedad de ESA ruta y de ESE
    simplificador, no del escenario.

    Lo que este numero NO es
    ------------------------
    NO es la capacidad minima que necesita cualquier codificacion. La version
    anterior de este docstring afirmaba justamente eso, y era falso por dos
    razones:

      1. el simplificador es un acortamiento voraz por linea de vision, que NO
         garantiza el numero minimo de tramos;
      2. aunque lo garantizara, seria el minimo para reproducir ESTA ruta. Otra
         ruta factible, con otra estructura, puede ser mas corta y necesitar
         menos vertices.

    Por tanto `K < reference_vertex_count` significa UNICAMENTE que la
    codificacion no reproduce directamente la ruta de referencia con su
    estructura actual. NO demuestra que ninguna ruta factible sea expresable con
    K puntos, ni que la comparacion deje de ser interpretable: solo que la
    referencia concreta queda fuera del alcance directo de la codificacion.

    Se documenta como `capacity_gap_to_reference`, nunca como insuficiencia.
    """
    P = np.asarray(path, dtype=float)
    if P is None or len(P) < 2:
        return {'V': 0, 'reference_vertex_count': 0, 'T': 0, 'L': 0.0,
                'angle_total': 0.0}
    L = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
    V = max(0, len(P) - 2)
    turns, ang = 0, 0.0
    for i in range(1, len(P) - 1):
        v1, v2 = P[i] - P[i - 1], P[i + 1] - P[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        d = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))
        ang += d
        if d > turn_deg:
            turns += 1
    return {'V': int(V),                       # nombre historico, se conserva
            'reference_vertex_count': int(V),  # nombre correcto
            'T': int(turns), 'L': L, 'angle_total': float(ang)}


# Parámetros de la regla de K adaptativo. Deben ajustarse en mapas de
# ENTRENAMIENTO y congelarse antes de tocar los mapas de prueba; los valores de
# aquí son los de partida y así hay que declararlos.
ADAPTIVE_K_DEFAULTS = dict(kappa=1.0, lam=0.5, mu=1.0,
                           d_target=25.0, k_min=4, k_max=64)


def adaptive_k(ref_path: np.ndarray, params: dict | None = None) -> dict:
    """
    K adaptativo por complejidad geometrica, con el tope `k_max` RESPETADO.

        K_requested = clip(ceil(kappa*V + lam*T + mu*L/d_target), k_min, k_max)
        K_requested = max(K_requested, reference_vertex_count)
        K_effective = min(K_requested, k_max)          <- el tope manda

    Defecto que esto corrige
    ------------------------
    La version anterior hacia `K = max(K, V)` DESPUES de recortar a `k_max`, de
    modo que con `k_max = 64` podia devolver K = 71 si la referencia tenia 71
    vertices. Es decir: declaraba un tope y lo incumplia en silencio, y el
    presupuesto por dimension B-DIM se calculaba entonces sobre una dimension
    mayor que la declarada.

    Ademas llamaba `sufficient` a `K >= V`, lo que presupone que V es un minimo
    global necesario. No lo es (ver `path_complexity`). Ese campo se sustituye
    por `reproduces_reference_structure`, que es lo unico que la comparacion
    autoriza a afirmar.

    Cuando la referencia excede el tope NO se sube K en silencio: se devuelve
    `reference_exceeds_cap = 1` y `capacity_gap = V - K_effective > 0`, y esa
    limitacion se registra por escenario.
    """
    p = dict(ADAPTIVE_K_DEFAULTS)
    if params:
        p.update(params)
    c = path_complexity(ref_path)
    V_ref = int(c['reference_vertex_count'])

    raw = np.ceil(p['kappa'] * V_ref + p['lam'] * c['T']
                  + p['mu'] * c['L'] / p['d_target'])
    K_formula = int(np.clip(raw, p['k_min'], p['k_max']))

    # se pide capacidad suficiente para la referencia, pero el tope decide
    K_requested = max(K_formula, V_ref)
    K_effective = int(min(K_requested, int(p['k_max'])))
    K_effective = int(max(K_effective, int(p['k_min'])))

    capacity_gap = max(0, V_ref - K_effective)
    return {
        'K': int(K_effective),                 # nombre historico = K_effective
        'K_effective': int(K_effective),
        'K_requested': int(K_requested),
        'K_formula': int(K_formula),
        'reference_vertex_count': V_ref,
        'reference_within_cap': int(V_ref <= int(p['k_max'])),
        'reference_exceeds_cap': int(V_ref > int(p['k_max'])),
        'reproduces_reference_structure': int(K_effective >= V_ref),
        'capacity_gap_to_reference': int(capacity_gap),
        'capacity_gap': int(capacity_gap),     # alias pedido en la revision
        'cap_respected': int(K_effective <= int(p['k_max'])),
        'V': V_ref, 'T': c['T'], 'L': c['L'],
        'params': p,
    }


def reachable_occupancy(start: np.ndarray) -> dict:
    """
    Ocupación medida sobre la región ALCANZABLE desde `start`, no sobre el mapa
    completo.

    En los mapas de MovingAI el relleno fuera de límites ('@') rodea la zona
    jugable y domina el conteo: informar "95 % de ocupación" sería engañoso.
    Esta función acota la componente conexa alcanzable y mide la ocupación
    dentro de su recuadro, que es la cifra con significado físico.
    """
    from collections import deque

    v5 = _STATE['v5']
    grid = _STATE['grid']
    rows, cols = _STATE['rows'], _STATE['cols']

    s = v5._safe_cell_from_point(start)
    seen = np.zeros_like(grid, dtype=bool)
    q = deque([s])
    seen[s] = True
    n = 0
    while q:
        r, c = q.popleft()
        n += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (-1, 1), (1, -1), (1, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < rows and 0 <= cc < cols and not seen[rr, cc] and not grid[rr, cc]:
                seen[rr, cc] = True
                q.append((rr, cc))

    idx = np.argwhere(seen)
    r0, c0 = idx.min(axis=0)
    r1, c1 = idx.max(axis=0)
    box = grid[r0:r1 + 1, c0:c1 + 1]
    return {
        'reachable_cells': int(n),
        'bbox_rows': int(r1 - r0 + 1), 'bbox_cols': int(c1 - c0 + 1),
        'occupancy_bbox': float(box.mean()),
        'occupancy_whole_map': float(grid.mean()),
    }


def time_baselines(start: np.ndarray, goal: np.ndarray, reps: int) -> dict:
    """
    Cronometra cada planificador determinista por separado, `reps` veces.

    A*+LOS se cronometra como (búsqueda + suavizado), que es el coste real de
    obtener ese camino. Así la comparación con los metaheurísticos es en la
    misma unidad: tiempo para producir el camino que se compara.
    """
    import time

    v5, v6 = _STATE['v5'], _STATE['v6']
    out = {}

    for name, fn in (('A*', v5.run_astar), ('Dijkstra', v5.run_dijkstra)):
        search, total = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            path, _, _ = fn(start, goal)
            t1 = time.perf_counter()
            v6.path_shortcut(path)
            t2 = time.perf_counter()
            search.append(t1 - t0)
            total.append(t2 - t0)
        out[name] = _stats(search)
        out[f'{name}+LOS'] = _stats(total)

    theta = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run_theta_star(start, goal)
        theta.append(time.perf_counter() - t0)
    out['Theta*'] = _stats(theta)
    return out


def _stats(samples) -> dict:
    arr = np.asarray(samples, dtype=float)
    return {
        'median': float(np.median(arr)),
        'mean': float(arr.mean()),
        'std': float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        'min': float(arr.min()), 'max': float(arr.max()), 'n': int(len(arr)),
    }


def make_aco_r():
    """
    ACO continuo (ACO_R) con la desviación calculada POR DIMENSIÓN, como en
    Socha y Dorigo (2008).

    Por qué existe
    --------------
    El control de sanidad sobre funciones de prueba estándar
    (`validate_optimizers.py`) mostró que la implementación de ACO del trabajo
    previo NO supera a la búsqueda aleatoria en ninguna de las cuatro funciones.
    La causa es que calcula la desviación como la norma euclidiana del vector
    completo de diferencias:

        sigma = xi * mean_j( || x_l - x_j || )                 <- una sola sigma

    en lugar de la media de desviaciones absolutas por coordenada:

        sigma_i = xi * mean_j( | x_l[i] - x_j[i] | )           <- una por dimensión

    Con dim = 2K = 16 eso infla el paso en un factor cercano a sqrt(16) = 4 y lo
    vuelve isótropo, de modo que el muestreo degenera en un paseo aleatorio de
    paso grande.

    Esta clase NO modifica el código de la tesis: se define aquí para poder
    reportar el original y el corregido por separado. Si el corregido tampoco
    supera a la línea base determinista, la conclusión del artículo es robusta
    frente a este defecto.
    """
    v5, v7 = _STATE['v5'], _STATE['v7']

    # Hereda de ACO_V7, NO de v5.ACO.
    #
    # Defecto corregido (encontrado por tests/test_path_reproducibility.py, C4):
    # `class ACO_R(v5.ACO)` no incluye `_V7Mixin`, asi que su
    # `_init_population()` resolvia a la version de BaseOptimizer y ACO-R
    # arrancaba de una poblacion DISTINTA de la de los otros ocho metodos, que
    # usan la poblacion mixta LOS. Dos consecuencias:
    #   1. la comparacion ACO vs ACO-R confundia DOS cambios (la sigma por
    #      dimension y la poblacion inicial), cuando el proposito de ACO-R es
    #      aislar el efecto de la sigma;
    #   2. ACO-R no compartia la poblacion inicial del resto, de modo que su
    #      resultado no era comparable en igualdad de condiciones.
    # Heredando de ACO_V7, ACO-R difiere de ACO EXACTAMENTE en `step`.
    class ACO_R(v7.ACO_V7):
        def step(self, gen):
            NP_ = v5.NP
            weights = self._weights()
            A = self.archive
            new_sols = []
            for _ in range(NP_):
                l = np.random.choice(NP_, p=weights)
                mean = A[l]
                # desviación por coordenada sobre el resto del archivo
                dev = np.abs(A - mean)                    # (NP, dim)
                sigma = self.xi * (dev.sum(axis=0) / max(1, NP_ - 1)) + 1e-9
                sol = v5.clamp(mean + sigma * np.random.randn(self.dim), self.k)
                new_sols.append(sol)
            costs = np.array([v5.path_cost(s, self.start, self.goal, self.k)
                              for s in new_sols])
            combined = np.vstack([A, new_sols])
            cc = np.concatenate([self.ac, costs])
            idx = np.argsort(cc)[:NP_]
            self.archive = combined[idx]
            self.ac = cc[idx]
            self._update_best(self.archive[0], self.ac[0], gen)
            self.history.append(self.best_cost)

    return ACO_R


INIT_REGIMES = ('free', 'grid', 'los')

REGIME_DOC = {
    'free': 'población en el espacio libre, sin información del planificador clásico',
    'grid': 'sembrado desde los quiebres del camino de grilla, sin suavizar',
    'los':  'sembrado desde el camino ya suavizado por línea de visión',
}


def run_optimizer(*a, **kw):
    """
    RETIRADO del pipeline vigente. Movido a legacy/legacy_run_optimizer.py.

    Motivo: mezclaba la evaluacion con la busqueda. `verify_feasibility` decidia
    si la candidata se suavizaba (`if raw_collisions == 0 or not
    verify_feasibility: final_path = path_shortcut(raw_path)`), de modo que un
    factor de la ablacion cambiaba el post-procesamiento en lugar de solo medir.
    Esa es la interpretacion factorial que el protocolo v4 sustituyo por la
    descomposicion de sesgo de `scoring_v4_1`.

    El pipeline vigente es `production.search_candidate()` -> ruta cruda unica,
    y `scoring_v4_1.score_candidate()` -> toda la puntuacion.
    """
    raise RuntimeError(
        'planners.run_optimizer() esta RETIRADO del pipeline vigente. '
        'Usa production.search_candidate() + scoring_v4_1.score_candidate(). '
        'El codigo historico esta en legacy/legacy_run_optimizer.py y NO debe '
        'importarse desde la calibracion, el timing, PA1 ni produccion.')




def set_deadline(d) -> None:
    """
    Instala (o retira, con None) el plazo compartido. Lo consultan todas las
    primitivas envueltas. Con None el pipeline es bit a bit identico al modo
    B-EVAL: los ganchos solo hacen una comparacion de identidad.
    """
    _STATE['deadline_slot']['d'] = d


def get_deadline():
    return _STATE['deadline_slot']['d']


def make_ga_budgeted():
    """
    GA que respeta E_max de forma ESTRICTA. Politica B (ver
    GA_REINJECTION_BUDGET_POLICY.md).

    Defecto corregido
    -----------------
    El GA original, al detectar estancamiento, evaluaba `int(NP*0.4) = 14`
    individuos reinyectados ADEMAS de los NP descendientes de la generacion:
    35 + 90x35 = 3185 planificadas, mas 14 = 3199. Superaba B-EVAL.

    Politica B: los 14 reinyectados SUSTITUYEN a 14 descendientes dentro de la
    misma generacion. Se mantienen exactamente NP evaluaciones por generacion y
    el operador de diversidad SIGUE ACTUANDO. No se elimina en silencio.

    Solo cambia GA. Los otros ocho metodos no se tocan.
    """
    v5, v7 = _STATE['v5'], _STATE['v7']

    class GA_Budgeted(v7.GA_V7):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.reinjection_log = []

        def step(self, gen):
            NP_ = v5.NP
            if self.best_cost < self._prev_best - 1e-3:
                self._stag = 0
            else:
                self._stag += 1
            self._prev_best = self.best_cost

            requested = 0
            attempted = self._stag >= self.STAG_LIMIT
            if attempted:
                requested = int(NP_ * 0.4)
                self._stag = 0

            elite_n = 5
            elite_idx = np.argsort(self.costs)[:elite_n]
            elite_X = self.X[elite_idx].copy()
            elite_c = self.costs[elite_idx].copy()

            new_pop = []
            evaluated = 0
            if requested:
                # ocupan las primeras plazas de la descendencia, no plazas extra
                inj = self._init_population()[:requested]
                new_pop.extend(list(inj))
                evaluated = len(inj)
            while len(new_pop) < NP_:
                p1 = self.X[self._tournament()]
                p2 = self.X[self._tournament()]
                c1, c2 = self._sbx(p1, p2)
                for c in (c1, c2):
                    new_pop.append(self._mutate_ind(c, gen))

            new_pop = np.array(new_pop[:NP_])
            # EXACTAMENTE NP evaluaciones por generacion, con o sin reinyeccion
            new_costs = v5.eval_pop(new_pop, self.start, self.goal, self.k)

            n_inj = int(min(evaluated, NP_))
            n_norm = int(NP_) - n_inj
            finite = bool(np.all(np.isfinite(new_costs)))
            self.reinjection_log.append({
                'generation': int(gen),
                'reinjection_attempted': int(attempted),
                'reinjection_requested': int(requested),
                'reinjection_evaluated': n_inj,
                'reinjection_skipped_budget': 0,
                'normal_offspring_evaluated': n_norm,
                'total_generation_evaluated': int(len(new_costs)),
                'all_selected_candidates_have_finite_cost': finite,
                'unevaluated_candidate_selected': (not finite)
                or (len(new_costs) != int(NP_)),
            })

            combined = np.vstack([elite_X, new_pop])
            cc = np.concatenate([elite_c, new_costs])
            idx = np.argsort(cc)[:NP_]
            self.X, self.costs = combined[idx], cc[idx]
            self._update_best(self.X[0], self.costs[0], gen)
            self.history.append(self.best_cost)

    return GA_Budgeted
