"""
Algoritmos V8 — "Vía A*": corredor libre alrededor de A* crudo.

Encargo del tutor (2026-09-07): NO trabajar sobre A*+LOS. La ruta de A* crudo
se convierte en una VÍA (un tubo de espacio libre) y los bioinspirados solo
pueden buscar DENTRO de esa vía, para ver si logran optimizar lo que A* dejó.

Diferencia esencial con V6 y V7
-------------------------------
  V6: bio siembran de los quiebres de A* pero buscan en TODO el mapa libre.
  V7: bio siembran de A*+LOS y compiten contra A*+LOS (línea del paper EAAI).
  V8: bio buscan ÚNICAMENTE dentro del corredor de A*. El espacio de búsqueda
      deja de ser el mapa y pasa a ser el tubo. A*+LOS ya no es la base: se
      conserva solo como techo determinista de referencia.

Codificación (s, d)
-------------------
Cada individuo es un vector u ∈ [0,1]^(2k). El gen i aporta:

    s_i = avance a lo largo de la vía        (se ordena → la ruta no retrocede)
    d_i = desplazamiento lateral normalizado (0 = pared izq, 1 = pared der)

El decodificador convierte (s_i, d_i) en un punto del plano usando el marco
de Frenet discreto de la polilínea A* y el PERFIL DE HOLGURA precalculado:
para cada s se conoce cuánto espacio libre real hay a cada lado, de modo que
todo genotipo de la caja unidad decodifica a un punto en espacio libre.
Solo los segmentos entre waypoints pueden cruzar pared, y eso lo penaliza
path_cost() igual que en V5.

Consecuencias del encierro en la vía:
  - misma clase homotópica que A* (no se cambia de pasillo),
  - caja de búsqueda unitaria: el clip trivial [0,1] sustituye al clamp del mapa,
  - factibilidad de los waypoints garantizada por construcción.

Reutilización de los optimizadores
----------------------------------
Los 7 optimizadores NO se reescriben. Se carga una COPIA PRIVADA del módulo
algorithms_v5 (importlib) y se sustituyen en el espacio de nombres de esa copia
las funciones que definen el espacio de búsqueda: clamp, path_cost, eval_pop,
repair_waypoints, random_population y turning_point_population. Las clases
definidas dentro de la copia resuelven esos nombres contra el diccionario de la
copia, así que quedan operando en el tubo sin tocar una sola línea de V5.
El módulo real algorithms_v5 que usan V5/V6/V7 queda intacto.

Uso:
  ros2 launch path_planning_sim sim_v8.launch.py num_points:=2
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

import contextlib
import importlib.util
import threading

import numpy as np

from path_planning_sim.algorithms_v6 import (
    MAZE, MAZE_ROWS, MAZE_COLS, W, H, MARGIN, GRID_RES,
    K, NP, MAX_GEN, COLLISION_PENALTY,
    _world_to_cell, _cell_to_world, _in_bounds_cell, _is_free_cell,
    _in_obstacle, nearest_free_point,
    segment_collision, extract_turning_points,
    run_astar, run_dijkstra, repair_path,
    path_shortcut, run_astar_los, run_dijkstra_los,
)

# ─── Parámetros de la vía ─────────────────────────────────────────────────────

VIA_HALF_WIDTH = 3.0   # semianchura máxima del tubo, en unidades de celda
VIA_DS         = 0.5   # paso de muestreo del perfil de holgura a lo largo de s
VIA_PROBE      = 0.25  # paso del sondeo lateral al medir holgura
VIA_MARGIN     = 0.15  # retranqueo respecto a la pared, para no rozarla
K_VIA          = K     # k por defecto en modo fijo (= R-FIX-8 del paper)
EXPLORE_RATIO  = 0.55  # misma proporción que V7, para que la comparación sea pareja
SEED_NOISE_D   = 0.10  # ruido lateral del genotipo semilla (normalizado)
SEED_NOISE_S_F = 0.10  # ruido en s, en fracciones del espaciado entre waypoints

# Dimensión de la representación.
# Una vía de laberinto con 500 unidades de longitud y decenas de esquinas no se
# puede representar con 8 waypoints: los tramos rectos entre ellos atraviesan
# pared y el optimizador nunca encuentra nada factible. k se escala con la
# longitud de la vía; VIA_K_MODE permite fijarlo o barrerlo.
VIA_K_MODE       = 'auto'   # 'auto' | 'fixed' | 'los' | 'len'
VIA_K_LEN_PER_WP = 15.0     # en modo 'len': un waypoint cada ~15 unidades de vía
VIA_K_MIN        = 8
VIA_K_MAX        = 96

# Penalización de infactibilidad.
#   'length' (V8): mide la LONGITUD de ruta que queda dentro de obstáculo.
#   'count'  (V5): cuenta cuántos segmentos colisionan, sin mirar cuánto.
# El modo 'count' heredado de V5 era razonable con k=8 (nueve tramos), pero en
# la vía k es grande y el conteo invierte el orden: una recta que cruza medio
# laberinto tiene UN tramo malo y puntúa mejor que una ruta casi idéntica a A*
# que roza seis esquinas. El optimizador entonces colapsa a la recta. Con
# 'length' la violación es monótona y el gradiente apunta a reparar, no a huir.
# Codificación del genotipo.
#   'd'  : las ESTACIONES quedan clavadas en las esquinas de A* y el gen es solo
#          el desplazamiento lateral dentro del corredor. d = 0.5 en todas las
#          estaciones reproduce exactamente la ruta de A*.
#   'sd' : dos genes por waypoint, avance por la vía y lateral.
# Por defecto 'd'. Con 'sd' cualquier ruido en s desplaza el waypoint a lo largo
# de la vía, redondea la esquina y el tramo recto siguiente atraviesa la pared:
# medido en el laberinto, ni un solo individuo de la población inicial salía
# factible salvo el élite. Con 'd' la estructura de esquinas es invariante y el
# optimizador decide lo único que la vía deja decidir: cuánto se pega a cada lado.
VIA_ENCODING     = 'd'

VIA_PENALTY_MODE = 'length'
VIA_VIOL_STEP    = 0.2    # paso de muestreo al medir la violación
VIA_VIOL_WEIGHT  = 100.0  # peso por unidad de longitud dentro de obstáculo
VIA_FEASIBLE_MAX = COLLISION_PENALTY  # toda ruta factible queda por debajo


# ─── Utilidades vectorizadas sobre la grilla ──────────────────────────────────

def free_mask(pts: np.ndarray) -> np.ndarray:
    """Máscara booleana: True donde el punto cae en celda libre. Vectorizado."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    c = np.floor(pts[:, 0] / GRID_RES).astype(int)
    r = np.floor(pts[:, 1] / GRID_RES).astype(int)
    inside = (r >= 0) & (r < MAZE_ROWS) & (c >= 0) & (c < MAZE_COLS)
    out = np.zeros(len(pts), dtype=bool)
    if inside.any():
        out[inside] = ~MAZE[r[inside], c[inside]]
    return out


# ─── Simplificación de polilíneas ─────────────────────────────────────────────

def douglas_peucker(path: np.ndarray, epsilon: float) -> np.ndarray:
    """Simplificación clásica de Douglas–Peucker (1973). Conserva las esquinas."""
    P = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(P) < 3:
        return P
    keep = np.zeros(len(P), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = P[i], P[j]
        ab = b - a
        nab = float(np.linalg.norm(ab))
        seg = P[i + 1:j]
        if nab < 1e-12:
            dist = np.linalg.norm(seg - a, axis=1)
        else:
            dist = np.abs(np.cross(np.broadcast_to(ab, seg.shape), seg - a)) / nab
        m = int(np.argmax(dist))
        if dist[m] > epsilon:
            idx = i + 1 + m
            keep[idx] = True
            stack.append((i, idx))
            stack.append((idx, j))
    return P[keep]


def simplify_to_k(path: np.ndarray, k: int, tol: float = 1e-3) -> np.ndarray:
    """
    Simplifica una polilínea hasta dejar k puntos interiores, buscando el
    epsilon de Douglas–Peucker por bisección.

    A diferencia de un submuestreo equiespaciado, esto conserva los vértices
    donde la ruta gira, que son justo los que no se pueden perder: un waypoint
    desplazado de una esquina hace que el tramo recto atraviese la pared.
    """
    P = np.asarray(path, dtype=float).reshape(-1, 2)
    k = int(k)
    if len(P) - 2 <= k:
        return P

    lo, hi = 0.0, float(np.max(np.linalg.norm(P - P[0], axis=1)) + 1.0)
    best = douglas_peucker(P, hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cand = douglas_peucker(P, mid)
        n = len(cand) - 2
        if n > k:
            lo = mid
        else:
            best = cand
            hi = mid
        if hi - lo < tol:
            break
    if len(best) - 2 > k:                      # red de seguridad
        interior = best[1:-1]
        idx = np.round(np.linspace(0, len(interior) - 1, k)).astype(int)
        best = np.vstack([best[:1], interior[idx], best[-1:]])
    return best


def violation(path: np.ndarray, step: float = VIA_VIOL_STEP):
    """
    Longitud de la polilínea que discurre dentro de obstáculo, y número de
    tramos que colisionan.

    El muestreo replica EXACTAMENTE el de segment_collision() de V5: mismo
    número de muestras y mismas posiciones. Si difiriera, el optimizador
    consideraría factible una ruta que luego el test de aceptación rechaza por
    rozar una pared en un punto intermedio que él no llegó a mirar.
    """
    P = np.asarray(path, dtype=float).reshape(-1, 2)
    if len(P) < 2:
        return 0.0, 0
    total_len = 0.0
    n_bad = 0
    for a, b in zip(P[:-1], P[1:]):
        d = float(np.linalg.norm(b - a))
        if d < 1e-9:
            if not free_mask(a[None, :])[0]:
                n_bad += 1
            continue
        m = max(int(d / step) + 2, 3)
        ts = np.linspace(0.0, 1.0, m)
        blocked = ~free_mask(a + np.outer(ts, b - a))
        nb = int(np.count_nonzero(blocked))
        if nb:
            n_bad += 1
            total_len += d * nb / m
    return total_len, n_bad


# ─── La vía ───────────────────────────────────────────────────────────────────

class Via:
    """
    Corredor de espacio libre alrededor de una polilínea (la ruta A* cruda).

    Guarda la parametrización por longitud de arco, el marco normal de cada
    tramo y, para una rejilla de valores de s, cuánto espacio libre hay a cada
    lado (perfil de holgura, acotado por half_width).
    """

    def __init__(self, path: np.ndarray,
                 half_width: float = VIA_HALF_WIDTH,
                 ds: float = VIA_DS):
        P = np.asarray(path, dtype=float).reshape(-1, 2)
        if len(P) < 2:
            raise ValueError('Via necesita al menos dos puntos')

        # Elimina puntos repetidos: rompen el cálculo de tangentes.
        keep = [0]
        for i in range(1, len(P)):
            if np.linalg.norm(P[i] - P[keep[-1]]) > 1e-9:
                keep.append(i)
        P = P[keep]
        if len(P) < 2:
            raise ValueError('Via degenerada: todos los puntos coinciden')

        self.P          = P
        self.half_width = float(half_width)

        diffs      = np.diff(P, axis=0)
        self.segs  = np.linalg.norm(diffs, axis=1)
        self.tang  = diffs / self.segs[:, None]
        self.normal = np.stack([-self.tang[:, 1], self.tang[:, 0]], axis=1)
        self.cum   = np.concatenate([[0.0], np.cumsum(self.segs)])
        self.L     = float(self.cum[-1])

        self.s_grid = np.arange(0.0, self.L + ds, ds)
        self.s_grid[-1] = min(self.s_grid[-1], self.L)
        self._build_clearance_profile()

    # ── geometría ────────────────────────────────────────────────────────────

    def _locate(self, s: np.ndarray):
        """Devuelve (índice de tramo, fracción dentro del tramo) para cada s."""
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.L)
        idx = np.searchsorted(self.cum, s, side='right') - 1
        idx = np.clip(idx, 0, len(self.segs) - 1)
        frac = (s - self.cum[idx]) / self.segs[idx]
        return idx, np.clip(frac, 0.0, 1.0)

    def frame_at(self, s: np.ndarray):
        """Punto sobre la vía y normal unitaria del tramo, para cada s."""
        idx, frac = self._locate(s)
        pts = self.P[idx] + frac[:, None] * (self.P[idx + 1] - self.P[idx])
        return pts, self.normal[idx]

    def _build_clearance_profile(self):
        """
        Para cada s de la rejilla, mide cuánto se puede avanzar en +n y en -n
        antes de topar con pared, acotado por half_width. Sondeo vectorizado.
        """
        base, nrm = self.frame_at(self.s_grid)
        probes = np.arange(VIA_PROBE, self.half_width + VIA_PROBE, VIA_PROBE)

        self.d_pos = np.zeros(len(self.s_grid))
        self.d_neg = np.zeros(len(self.s_grid))
        for sign, store in ((+1.0, 'd_pos'), (-1.0, 'd_neg')):
            reach = np.zeros(len(self.s_grid))
            alive = np.ones(len(self.s_grid), dtype=bool)
            for t in probes:
                if not alive.any():
                    break
                cand = base + sign * t * nrm
                ok = free_mask(cand) & alive
                reach[ok] = t
                alive &= ok          # en cuanto topa pared, ese s deja de crecer
            setattr(self, store, np.maximum(reach - VIA_MARGIN, 0.0))

    def project(self, path: np.ndarray, n: int) -> np.ndarray:
        """
        Genotipo que mejor reproduce una polilínea dada, en la codificación
        activa. Solo DIAGNÓSTICO ("¿cabe A*+LOS en este tubo con esta n?").
        Nunca se usa para sembrar: regalar la solución LOS invalidaría el estudio.
        """
        n = int(n)
        if VIA_ENCODING != 'd':
            return self._project_sd(path, n // 2)
        s_st, _ = self.stations_and_seed(n)
        pts, nrm = self.frame_at(s_st)
        dp, dn = self.half_widths_at(s_st)
        Q = np.asarray(path, dtype=float).reshape(-1, 2)
        out = np.empty(n)
        for i in range(n):                       # lateral que acerca la estación
            A, AB = Q[:-1], Q[1:] - Q[:-1]       # a la polilínea objetivo
            L2 = np.maximum(np.einsum('ij,ij->i', AB, AB), 1e-18)
            t = np.clip(np.einsum('ij,ij->i', pts[i] - A, AB) / L2, 0.0, 1.0)
            proj = A + t[:, None] * AB
            j = int(np.argmin(np.sum((proj - pts[i]) ** 2, axis=1)))
            lat = float(np.dot(proj[j] - pts[i], nrm[i]))
            if lat >= 0:
                out[i] = 0.5 + 0.5 * (lat / dp[i] if dp[i] > 1e-9 else 0.0)
            else:
                out[i] = 0.5 - 0.5 * (-lat / dn[i] if dn[i] > 1e-9 else 0.0)
        return np.clip(out, 0.0, 1.0).reshape(-1, 2)

    def project_point(self, q: np.ndarray):
        """
        Proyección exacta de un punto sobre la polilínea: devuelve (s, lateral).

        Usa los tramos reales, no la rejilla s_grid. Cuantizar s a la rejilla
        desplazaba las esquinas hasta medio paso y eso basta para que el tramo
        recto entre dos waypoints se coma la esquina y cruce la pared.
        """
        q = np.asarray(q, dtype=float).reshape(2)
        A = self.P[:-1]
        AB = self.P[1:] - A
        t = np.einsum('ij,ij->i', q - A, AB) / np.maximum(self.segs ** 2, 1e-18)
        t = np.clip(t, 0.0, 1.0)
        proj = A + t[:, None] * AB
        i = int(np.argmin(np.sum((proj - q) ** 2, axis=1)))
        s = float(self.cum[i] + t[i] * self.segs[i])
        lat = float(np.dot(q - proj[i], self.normal[i]))
        return s, lat

    def half_widths_at(self, s: np.ndarray):
        """
        Holgura disponible a cada lado en s. Toma el mínimo de las dos muestras
        que rodean a s: conservador, nunca sobreestima el espacio libre.
        """
        s = np.clip(np.asarray(s, dtype=float), 0.0, self.L)
        j = np.clip(np.searchsorted(self.s_grid, s, side='left'), 0, len(self.s_grid) - 1)
        j0 = np.maximum(j - 1, 0)
        return (np.minimum(self.d_pos[j0], self.d_pos[j]),
                np.minimum(self.d_neg[j0], self.d_neg[j]))

    # ── codificación ─────────────────────────────────────────────────────────

    def stations_and_seed(self, n: int):
        """
        n estaciones sobre la vía y el genotipo lateral que reproduce A*.

        Las estaciones son los vértices que Douglas–Peucker conserva al reducir
        la ruta A* a n puntos, con su abscisa curvilínea exacta. Como esos
        vértices están sobre la propia polilínea, su desplazamiento lateral es
        nulo y el genotipo semilla vale 0.5 en todas las componentes.
        """
        n = int(n)
        cache = self.__dict__.setdefault('_st_cache', {})
        if n not in cache:
            g = self._project_sd(self.P, n)
            cache[n] = (g[:, 0] * self.L, g[:, 1].copy())
        s_arr, d_arr = cache[n]
        return s_arr.copy(), d_arr.copy()

    def decode(self, u: np.ndarray, k: int = None) -> np.ndarray:
        """
        Genotipo → waypoints del plano, siempre dentro del tubo.

        'd'  : u son n desplazamientos laterales; s sale de las estaciones fijas.
        'sd' : u son n/2 pares (s, d); s se ordena para que la ruta no retroceda.

        En ambos casos d se mapea al espacio libre REAL medido a esa altura, así
        que todo genotipo de la caja unidad decodifica a puntos en celda libre.
        """
        u = np.clip(np.asarray(u, dtype=float).reshape(-1), 0.0, 1.0)
        if VIA_ENCODING == 'd':
            s, _ = self.stations_and_seed(len(u))
            d = u
        else:
            kk = len(u) // 2
            g = u.reshape(kk, 2)
            s = np.sort(g[:, 0]) * self.L
            d = g[:, 1]

        pts, nrm = self.frame_at(s)
        dp, dn   = self.half_widths_at(s)
        lat      = np.where(d >= 0.5,
                            (d - 0.5) * 2.0 * dp,
                            (0.5 - d) * 2.0 * -dn)
        return pts + lat[:, None] * nrm

    def encode_seed(self, n: int = K_VIA) -> np.ndarray:
        """
        Genotipo semilla: literalmente "lo que dejó A*", en coordenadas de la vía.

        Con 'd' es 0.5 en las n estaciones. Con 'sd' es la ruta A* simplificada.
        Factible por construcción cuando n basta para representar las esquinas.
        LOS no interviene en ningún punto de este cálculo.
        """
        n = int(n)
        if VIA_ENCODING == 'd':
            _, d = self.stations_and_seed(n)
            return d.reshape(-1, 2) if n % 2 == 0 else d.reshape(-1, 1)
        return self._project_sd(self.P, n // 2)

    def encode_centerline(self, n: int = K_VIA) -> np.ndarray:
        """Ablación: estaciones equiespaciadas por longitud de arco en vez de
        en las esquinas. Corta las esquinas y arranca en colisión."""
        n = int(n)
        if VIA_ENCODING == 'd':
            return np.full((n // 2, 2), 0.5)
        k = n // 2
        g = np.zeros((k, 2))
        g[:, 0] = np.linspace(0.0, 1.0, k + 2)[1:-1]
        g[:, 1] = 0.5
        return g

    def seed_violation(self, n: int) -> float:
        """Longitud en obstáculo de la semilla con n estaciones."""
        wp = self.decode(self.encode_seed(n))
        return violation(np.vstack([self.P[0], wp, self.P[-1]]))[0]

    def k_seed_feasible(self, k_min: int = None, k_max: int = None) -> int:
        """
        Número de ESTACIONES (longitud del genotipo, siempre par) mínimo con el
        que la representación contiene a la propia ruta A*
        sin cruzar pared. Es la dimensión que exige la vía, no un número
        elegido a mano, y se deduce solo de A*: ni LOS ni ningún otro
        suavizado intervienen.
        """
        lo = 2 * (VIA_K_MIN if k_min is None else int(k_min))
        hi = 2 * (VIA_K_MAX if k_max is None else int(k_max))
        if self.seed_violation(lo) <= 0.0:
            return lo
        k = lo
        while k < hi:                                   # duplica hasta que valga
            k = min(k * 2, hi)
            if self.seed_violation(k) <= 0.0:
                break
        if self.seed_violation(k) > 0.0:
            return hi
        lo_b, hi_b = max(lo, k // 2), k
        while hi_b - lo_b > 2:                          # y afina por bisección
            mid = 2 * (((lo_b + hi_b) // 2) // 2)
            if mid <= lo_b:
                break
            if self.seed_violation(mid) <= 0.0:
                hi_b = mid
            else:
                lo_b = mid
        return hi_b

    def encode_centerline(self, k: int = K_VIA) -> np.ndarray:
        """Semilla alternativa: k waypoints equiespaciados por longitud de arco.
        Sirve de ablación: corta las esquinas y arranca con tramos en colisión."""
        s = np.linspace(0.0, 1.0, k + 2)[1:-1]
        g = np.zeros((k, 2))
        g[:, 0] = s
        g[:, 1] = 0.5
        return g

    def _project_sd(self, path: np.ndarray, k: int = None) -> np.ndarray:
        """
        Proyecta una polilínea cualquiera (p.ej. A*+LOS) al genotipo de la vía.

        Solo es DIAGNÓSTICO: responde a "¿este tubo y esta k son capaces de
        representar la ruta LOS?". Nunca se usa para sembrar a los bioinspirados,
        porque regalarles la solución LOS invalidaría la comparación.
        """
        P = np.asarray(path, dtype=float).reshape(-1, 2)
        k = K_VIA if k is None else int(k)
        if len(P) < 3:
            return self.encode_centerline(k)

        interior = simplify_to_k(P, k)[1:-1]

        sel = [self.project_point(q) for q in interior]
        sel.sort(key=lambda t: t[0])

        while len(sel) < k:                    # menos esquinas: rellena colineal
            gaps = [(sel[i + 1][0] - sel[i][0], i) for i in range(len(sel) - 1)]
            if not gaps:
                sel.append((min(self.L, sel[-1][0] + 1e-3), sel[-1][1]))
                continue
            _, i = max(gaps)
            s_mid = 0.5 * (sel[i][0] + sel[i + 1][0])
            d_mid = 0.5 * (sel[i][1] + sel[i + 1][1])
            sel.insert(i + 1, (s_mid, d_mid))

        g = np.zeros((k, 2))
        for i, (s_i, lat) in enumerate(sel):
            dp, dn = self.half_widths_at(np.array([s_i]))
            g[i, 0] = s_i / self.L if self.L > 1e-9 else 0.0
            if lat >= 0:
                g[i, 1] = 0.5 + 0.5 * (lat / dp[0] if dp[0] > 1e-9 else 0.0)
            else:
                g[i, 1] = 0.5 - 0.5 * (-lat / dn[0] if dn[0] > 1e-9 else 0.0)
        return np.clip(g, 0.0, 1.0)


def build_via(start: np.ndarray, goal: np.ndarray,
              half_width: float = VIA_HALF_WIDTH):
    """
    Corre A* crudo entre start y goal y construye la vía sobre esa ruta.
    Devuelve (via, path_astar, coste, tiempo). via es None si A* no encuentra ruta.
    """
    path, cost, elapsed = run_astar(start, goal)
    if path is None or len(path) < 2 or not np.isfinite(cost):
        return None, path, cost, elapsed
    return Via(path, half_width=half_width), path, cost, elapsed


def k_for_via(via: Via, mode: str = None, k: int = None) -> int:
    """
    Longitud del genotipo (número de estaciones) para una vía dada.

      'fixed' → k tal cual (por defecto K_VIA = 8, el R-FIX-8 del paper).
      'auto'  → proporcional a la longitud de la vía, acotado a [MIN, MAX].
      'los'   → tantos como quiebres necesita el atajo LOS de esa misma vía.
                Es solo la DIMENSIÓN, no la solución: a los bioinspirados se
                les sigue sembrando el eje de A*, nunca la ruta LOS.
    """
    mode = VIA_K_MODE if mode is None else mode
    if mode == 'fixed':
        n = int(k if k else K_VIA)
    elif mode == 'los':
        n = len(path_shortcut(via.P)) - 2
    elif mode == 'len':
        n = int(round(via.L / VIA_K_LEN_PER_WP))
    else:
        return via.k_seed_feasible()
    n = int(np.clip(n, 2 * VIA_K_MIN, 2 * VIA_K_MAX))
    return n + (n % 2)


# ─── Vía activa (contexto para las funciones de coste parcheadas) ─────────────
#
# path_cost() tiene firma fija (vec, start, goal, k) heredada de V5, así que el
# decodificador necesita saber sobre qué vía trabajar. Se resuelve con una vía
# activa por hilo: cada optimizador la fija mientras construye, avanza o entrega
# su ruta. Es local al hilo para que un futuro banco en paralelo no se mezcle.

_local = threading.local()


def current_via() -> Via:
    via = getattr(_local, 'via', None)
    if via is None:
        raise RuntimeError('No hay vía activa: usa "with active_via(via):"')
    return via


@contextlib.contextmanager
def active_via(via: Via):
    previous = getattr(_local, 'via', None)
    _local.via = via
    try:
        yield via
    finally:
        _local.via = previous


# ─── Funciones que redefinen el espacio de búsqueda ───────────────────────────

def via_clamp(vec_flat: np.ndarray, k: int = K_VIA) -> np.ndarray:
    """El tubo es la caja unidad: el clamp del mapa se vuelve un clip trivial."""
    return np.clip(np.asarray(vec_flat, dtype=float).reshape(-1), 0.0, 1.0)


def via_repair_waypoints(vec_flat: np.ndarray, k: int = K_VIA) -> np.ndarray:
    """No hace falta reparar: el decodificador ya entrega puntos en zona libre."""
    return via_clamp(vec_flat, k)


def via_decode(vec_flat: np.ndarray, k: int = K_VIA) -> np.ndarray:
    return current_via().decode(vec_flat)


def via_path_cost(vec_flat: np.ndarray, start: np.ndarray, goal: np.ndarray,
                  k: int = K_VIA) -> float:
    """
    Coste de un genotipo de la vía.

    Toda ruta factible queda por debajo de COLLISION_PENALTY y toda infactible
    por encima, así que la factibilidad manda siempre. Dentro de las
    infactibles, el modo 'length' ordena por cuánta ruta queda dentro de la
    pared, no por cuántos tramos la tocan.
    """
    wp   = via_decode(vec_flat, k)
    path = np.vstack([start, wp, goal])
    dist = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))

    if VIA_PENALTY_MODE == 'count':
        colls = sum(1 for i in range(len(path) - 1)
                    if segment_collision(path[i], path[i + 1]))
        pt_penalty = float(np.count_nonzero(~free_mask(wp))) * (COLLISION_PENALTY * 0.5)
        return dist + COLLISION_PENALTY * colls + pt_penalty

    viol_len, _ = violation(path)
    if viol_len <= 0.0:
        return dist
    # Regla de factibilidad de Deb (2000): entre infactibles no interviene la
    # longitud, solo la violación. Si se sumara la distancia, una ruta corta que
    # atraviesa pared podría puntuar mejor que una casi factible y más larga,
    # que es justo lo que hundía la búsqueda.
    return COLLISION_PENALTY + VIA_VIOL_WEIGHT * viol_len


def via_eval_pop(pop: np.ndarray, start: np.ndarray, goal: np.ndarray,
                 k: int = K_VIA) -> np.ndarray:
    return np.array([via_path_cost(ind, start, goal, k) for ind in pop])


def via_random_population(n: int, k: int = K_VIA) -> np.ndarray:
    """Individuos uniformes dentro del tubo."""
    return np.random.rand(n, k * 2)


def via_seed_population(n: int, seed_genotype: np.ndarray,
                        noise_scale: float = None) -> np.ndarray:
    """
    Individuos alrededor del genotipo semilla (el eje de la vía).

    s y d se perturban por separado: el ruido en s se mide en fracciones del
    espaciado entre waypoints, porque un mismo sigma absoluto desordenaría por
    completo el avance cuando k es grande.
    """
    base = np.asarray(seed_genotype, dtype=float).reshape(-1, 2)
    k = len(base)
    ns = (SEED_NOISE_S_F / (k + 1)) if noise_scale is None else float(noise_scale)
    pop = np.repeat(base[None, :, :], n, axis=0).astype(float)
    pop[:, :, 0] += np.random.randn(n, k) * ns
    pop[:, :, 1] += np.random.randn(n, k) * SEED_NOISE_D
    return np.clip(pop.reshape(n, k * 2), 0.0, 1.0)


def via_mixed_population(n: int, seed_genotype: np.ndarray,
                         noise_scale: float = None) -> np.ndarray:
    """
    Población inicial dentro del tubo:
      individuo 0 : la semilla EXACTA, sin ruido — la ruta que dejó A*.
      explotación : semilla perturbada.
      exploración : uniforme en el corredor.

    El individuo élite es imprescindible. Sin él ningún miembro de la población
    arranca factible (cualquier ruido desplaza las esquinas y el tramo recto se
    come la pared), el optimizador nunca ve una ruta válida y acaba entregando
    algo peor que A*. Con él, el resultado nunca puede ser peor que A*: la
    pregunta pasa a ser si consigue mejorarlo, que es justo lo que se quiere medir.
    """
    seed = np.asarray(seed_genotype, dtype=float).reshape(-1, 2)
    k = len(seed)
    n_exploit = max(2, int(n * (1.0 - EXPLORE_RATIO)))
    n_explore = max(0, n - n_exploit)
    parts = [seed.reshape(1, k * 2),
             via_seed_population(n_exploit - 1, seed, noise_scale)]
    if n_explore:
        parts.append(via_random_population(n_explore, k))
    return np.vstack(parts)[:n]


# ─── Copia privada de V5 con el espacio de búsqueda sustituido ────────────────

def _private_v5_copy():
    """
    Carga una instancia independiente de algorithms_v5. Tiene su propio
    __dict__, así que reasignar sus globals no afecta al módulo real que usan
    V5, V6 y V7.
    """
    spec = importlib.util.find_spec('path_planning_sim.algorithms_v5')
    if spec is None:                                   # pragma: no cover
        raise ImportError('No se encuentra path_planning_sim.algorithms_v5')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_V5_VIA = _private_v5_copy()

_V5_VIA.clamp                    = via_clamp
_V5_VIA.repair_waypoints         = via_repair_waypoints
_V5_VIA.path_cost                = via_path_cost
_V5_VIA.eval_pop                 = via_eval_pop
_V5_VIA.random_population        = via_random_population
_V5_VIA.turning_point_population = (
    lambda n, seed, noise_scale=None: via_mixed_population(n, seed, noise_scale)
)


def _via_get_path(self) -> np.ndarray:
    """get_path en coordenadas del mundo: decodifica el mejor genotipo."""
    if self.best_vec is None:
        return np.vstack([self.start, self.goal])
    via = getattr(self, 'via', None) or current_via()
    return np.vstack([self.start, via.decode(self.best_vec), self.goal])


_V5_VIA.BaseOptimizer.get_path       = _via_get_path
_V5_VIA.BaseOptimizer.get_final_path = _via_get_path   # la vía no necesita reparación


def via_bound(cls):
    """
    Envuelve un optimizador para que fije su propia vía activa al construirse,
    al avanzar y al entregar la ruta. Necesario porque un SegmentedOptimizer
    alterna entre segmentos, y cada segmento tiene su propia vía.
    """
    class _Bound(cls):
        def __init__(self, *args, via: Via = None, **kwargs):
            if via is None:
                raise ValueError(f'{cls.__name__} en V8 requiere una vía')
            self.via = via
            with active_via(via):
                super().__init__(*args, **kwargs)

        def step(self, gen):
            with active_via(self.via):
                return super().step(gen)

        def get_path(self):
            with active_via(self.via):
                return _via_get_path(self)

    _Bound.__name__      = f'{cls.__name__}_VIA'
    _Bound.__qualname__  = _Bound.__name__
    return _Bound


PSO_VIA = via_bound(_V5_VIA.PSO)
DE_VIA  = via_bound(_V5_VIA.DE)
GWO_VIA = via_bound(_V5_VIA.GWO)
ACO_VIA = via_bound(_V5_VIA.ACO)
GA_VIA  = via_bound(_V5_VIA.GA)
WOA_VIA = via_bound(_V5_VIA.WOA)
SSA_VIA = via_bound(_V5_VIA.SSA)


# ─── Configuración V8 ─────────────────────────────────────────────────────────

# Los bioinspirados solo trabajan sobre la vía de A* crudo.
# A*+LOS se conserva en la tabla como techo determinista de referencia, pero
# ya NO es base de nadie: la pregunta del trabajo es si los bio, encerrados en
# la vía, alcanzan o superan lo que LOS consigue por geometría.
BIO_BASES_V8 = {'A*'}

ALGO_CONFIG_V8 = [
    (PSO_VIA, dict(),                          'PSO',             'dodgerblue'),
    (DE_VIA,  dict(strategy='rand/1'),         'DE/rand/1',       'royalblue'),
    (DE_VIA,  dict(strategy='best/1'),         'DE/best/1',       'deepskyblue'),
    (DE_VIA,  dict(strategy='curr-to-best/1'), 'DE/curr-to-best', 'steelblue'),
    (GWO_VIA, dict(),                          'GWO',             'dimgray'),
    (ACO_VIA, dict(),                          'ACO',             'saddlebrown'),
    (GA_VIA,  dict(),                          'GA',              'mediumseagreen'),
    (WOA_VIA, dict(),                          'WOA',             'darkorchid'),
    (SSA_VIA, dict(),                          'SSA',             'tomato'),
    (None,    dict(fn=run_astar),              'A*',              'gold'),
    (None,    dict(fn=run_dijkstra),           'Dijkstra',        'orange'),
    (None,    dict(fn=run_astar_los),          'A*+LOS',          'limegreen'),
]


# ─── Descenso determinista dentro de la vía ──────────────────────────────────

def via_descent(via: Via, start: np.ndarray, goal: np.ndarray, n_st: int,
                sweeps: int = 20, grid: int = 25, tol: float = 1e-9):
    """
    Descenso por coordenadas sobre el desplazamiento lateral. DETERMINISTA.

    Es el competidor que le faltaba al estudio. La codificación de la vía deja
    la estructura de esquinas fija, así que mover la estación i solo afecta a
    los dos tramos que la tocan: evaluar un candidato cuesta O(1) en vez de
    O(n). Eso permite barrer todas las estaciones muchas veces por una fracción
    del coste de una sola generación de un poblacional.

    Si esto iguala a los nueve bioinspirados, la contribución del trabajo es EL
    CORREDOR, no la metaheurística — y hay que decirlo así.

    Devuelve (ruta, genotipo, nº de comprobaciones de colisión, nº de barridos).
    """
    s_st, d_seed = via.stations_and_seed(n_st)
    base, nrm = via.frame_at(s_st)
    dp, dn = via.half_widths_at(s_st)

    def to_lat(d_i, i):
        return ((d_i - 0.5) * 2.0 * dp[i] if d_i >= 0.5
                else (0.5 - d_i) * 2.0 * -dn[i])

    def point(i, d_i):
        return base[i] + to_lat(d_i, i) * nrm[i]

    d = np.clip(np.asarray(d_seed, float).reshape(-1)[:n_st], 0.0, 1.0)
    pts = np.array([point(i, d[i]) for i in range(n_st)])
    full = np.vstack([start, pts, goal])
    cands = np.linspace(0.0, 1.0, grid)

    checks = 0
    used_sweeps = 0
    for sweep in range(sweeps):
        used_sweeps = sweep + 1
        improved = False
        for i in range(n_st):
            prev, nxt = full[i], full[i + 2]
            cur = full[i + 1]
            best_c = (float(np.linalg.norm(cur - prev))
                      + float(np.linalg.norm(nxt - cur)))
            best_d, best_p = d[i], cur
            for cd in cands:
                p = point(i, cd)
                c = (float(np.linalg.norm(p - prev))
                     + float(np.linalg.norm(nxt - p)))
                if c >= best_c - tol:
                    continue                      # ni miramos colisión si no mejora
                checks += 2
                if segment_collision(prev, p) or segment_collision(p, nxt):
                    continue
                best_c, best_d, best_p = c, cd, p
            if best_d != d[i]:
                d[i] = best_d
                full[i + 1] = best_p
                improved = True
        if not improved:
            break

    return full, d, checks, used_sweeps


# ─── Optimización CONJUNTA dentro de la vía (QP convexo) ──────────────────────

def _qp_grad_and_val(e, base, nrm, start, goal):
    """
    Valor y gradiente de la energía de tensión de la banda:
        f(e) = suma de ||P_{i+1} - P_i||^2 a lo largo de todo el camino,
    con P_i = base_i + e_i * normal_i para las estaciones interiores y los
    extremos fijos en start/goal. Es la misma energía cuadrática que usan
    Elastic Bands (Quinlan & Khatib, 1993) y, en su forma con cotas laterales
    por estación, el suavizador QP de Apollo (piecewise-jerk path optimizer,
    Fan et al. 2018): minimizar tensión bajo un corredor lateral acotado.

    A diferencia de path_cost() (V5, longitud real: suma de normas, NO al
    cuadrado), esto es una ENERGÍA cuadrática — un sustituto habitual en la
    literatura, no la métrica final. Se resuelve por eso mismo: es convexa y
    el gradiente es lineal en e, así que un paso de gradiente ve el problema
    ENTERO de una vez, no estación por estación como via_descent(). La
    longitud real se mide aparte, después de optimizar, para comparar con el
    resto del trabajo en la misma unidad que todo lo demás.
    """
    P = np.vstack([start, base + e[:, None] * nrm, goal])
    diffs = np.diff(P, axis=0)
    f = float(np.sum(diffs ** 2))
    grad_interior = 2.0 * (P[1:-1] - P[:-2]) + 2.0 * (P[1:-1] - P[2:])
    grad_e = np.einsum('ij,ij->i', grad_interior, nrm)
    return f, grad_e


def via_qp(via: Via, start: np.ndarray, goal: np.ndarray, n_st: int,
          max_iters: int = 400, tol: float = 1e-7):
    """
    Optimización CONJUNTA del desplazamiento lateral de TODAS las estaciones
    a la vez, dentro de las mismas cotas [-d_neg, +d_pos] que usa via_descent.

    Resuelto por FISTA (Beck & Teboulle, 2009): gradiente proyectado con
    aceleración de Nesterov. La energía es un cuadrático convexo tridiagonal
    (cada estación solo se acopla con sus dos vecinas, igual que via_descent),
    así que por el teorema del disco de Gershgorin la constante de Lipschitz
    del gradiente está acotada por 8 (diagonal 4 + acoplamiento ±2 a cada
    lado, con normales unitarias) — cota EXACTA, no estimada, así que el paso
    1/8 garantiza convergencia al óptimo global de este cuadrático.

    Nota de infraestructura: la formulación estándar de la literatura
    (Apollo) resuelve esto con un solver QP dedicado (OSQP). Aquí el scipy
    del sistema está compilado contra NumPy 1.x y este entorno usa NumPy 2.2,
    así que OSQP no carga sin arriesgar romper otras dependencias del banco.
    FISTA resuelve exactamente el mismo problema (mismo óptimo, misma
    garantía de convexidad) sin esa dependencia.

    Devuelve (ruta, e, iteraciones_usadas, iteraciones_totales).
    """
    n_st = int(n_st)
    s_st, _seed = via.stations_and_seed(n_st)
    base, nrm = via.frame_at(s_st)
    dp, dn = via.half_widths_at(s_st)
    lb, ub = -dn, dp

    e = np.zeros(n_st)          # arranca en la ruta de A*, igual que via_descent
    y = e.copy()
    t = 1.0
    L = 8.0                     # cota de Gershgorin, exacta para este problema
    used = max_iters
    for it in range(max_iters):
        _f, g = _qp_grad_and_val(y, base, nrm, start, goal)
        e_new = np.clip(y - g / L, lb, ub)
        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = e_new + ((t - 1.0) / t_new) * (e_new - e)
        if np.max(np.abs(e_new - e)) < tol:
            used = it + 1
            e = e_new
            break
        e, t = e_new, t_new

    path = np.vstack([start, base + e[:, None] * nrm, goal])
    return path, e, used, max_iters


# ─── Enlace a una grilla arbitraria (banco multi-mapa) ────────────────────────

def bind_map():
    """
    Re-lee de algorithms_v5/v6 todo lo que depende del mapa.

    `benchmark/planners.configure(grid, ...)` ata los módulos de la tesis a una
    grilla cualquiera, pero V8 copió por VALOR varios nombres al importarse
    (`from algorithms_v6 import segment_collision, MAZE, W, H, ...`), así que
    esas copias se quedarían apuntando al laberinto original. Esta función
    repropaga los actuales, igual que planners.py ya hace con v6 y v7.

    Se llama en el proceso trabajador DESPUÉS de configure() y ANTES de
    planificar. No se toca planners.py: la línea del paper EAAI queda intacta.
    """
    import path_planning_sim.algorithms_v5 as v5
    import path_planning_sim.algorithms_v6 as v6

    g = globals()
    for name in ('MAZE', 'MAZE_ROWS', 'MAZE_COLS', 'W', 'H', 'MARGIN'):
        g[name] = getattr(v5, name)
    for name in ('segment_collision', 'nearest_free_point', '_in_obstacle',
                 'run_astar', 'run_dijkstra', 'repair_path',
                 'extract_turning_points'):
        g[name] = getattr(v5, name)
    for name in ('path_shortcut', 'run_astar_los', 'run_dijkstra_los'):
        g[name] = getattr(v6, name)

    # La copia privada nunca consulta el mapa (los optimizadores solo usan las
    # funciones parcheadas y constantes independientes del mapa), pero se
    # sincroniza igual para que un `assert` futuro no mienta.
    for name in ('MAZE', 'MAZE_ROWS', 'MAZE_COLS', 'W', 'H', 'MARGIN'):
        setattr(_V5_VIA, name, getattr(v5, name))

    return dict(rows=g['MAZE_ROWS'], cols=g['MAZE_COLS'])


# ─── Métricas ─────────────────────────────────────────────────────────────────

def path_length(path: np.ndarray) -> float:
    if path is None or len(path) < 2:
        return float('inf')
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def count_collisions(path: np.ndarray) -> int:
    if path is None or len(path) < 2:
        return 0
    return sum(1 for i in range(len(path) - 1)
               if segment_collision(path[i], path[i + 1]))
