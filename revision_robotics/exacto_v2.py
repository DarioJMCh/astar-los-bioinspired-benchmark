"""Revisión Robotics (R2-5): comprobación EXACTA de colisiones, vectorizada, como reemplazo del muestreo
cada 0,2 celdas. No modifica los archivos originales: activar() sustituye en memoria
  v5.segment_collision, v6.segment_collision (LOS), v8.violation y v8.segment_collision (descenso y coste
  lateral) y, si se pasa el módulo circulo, Geo.evalua (coste circular).
Criterio: un tramo colisiona si recorre longitud > 0 dentro del interior de una celda ocupada (o fuera
del mapa). Tocar un borde o un vértice de celda se tolera (robot puntual). Se parte cada tramo en los t
donde cruza x o y enteros; el punto medio de cada subtramo cae dentro de una única celda.

v2 (30-nov-2026, auditoría externa): (1) un subtramo que corre SOBRE una línea de la rejilla solo colisiona si
las DOS celdas que comparten ese borde están ocupadas (o fuera del mapa): en v1 se tomaba floor() del punto
medio, que asignaba el borde izquierdo/inferior a la celda ocupada y el derecho/superior a la libre;
(2) una sola tolerancia geométrica TOL = 1e-9 celdas (longitudes de subtramo, tramos degenerados y violación);
(3) activar() es idempotente. exacto.py (v1) queda intacto: es el que usaron las campañas."""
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
EPS = 1e-12      # solo para pendientes nulas
TOL = 1e-9       # tolerancia geométrica única (celdas)
_ESTADO = {}


def _ocupada(G, r, c):
    R, C = G.shape; fuera = (r < 0) | (r >= R) | (c < 0) | (c >= C)
    occ = fuera.copy(); d = ~fuera; occ[d] = G[r[d], c[d]]; return occ

def inside_len(A, B, G):
    """A, B (n,2) extremos de n tramos; G (R,C) bool ocupado. Devuelve (n,) longitud dentro de obstáculo."""
    A = np.asarray(A, float).reshape(-1, 2); B = np.asarray(B, float).reshape(-1, 2)
    n = len(A); D = B - A; L = np.hypot(D[:, 0], D[:, 1]); R, C = G.shape
    I = [np.arange(n), np.arange(n)]; T = [np.zeros(n), np.ones(n)]
    for k in (0, 1):
        lo = np.minimum(A[:, k], B[:, k]); hi = np.maximum(A[:, k], B[:, k])
        first = np.floor(lo) + 1; cnt = (np.ceil(hi) - 1 - first + 1).astype(np.int64)
        cnt[np.abs(D[:, k]) < 1e-12] = 0; cnt = np.maximum(cnt, 0)
        tot = int(cnt.sum())
        if tot:
            idx = np.repeat(np.arange(n), cnt); off = np.repeat(np.cumsum(cnt) - cnt, cnt)
            v = first[idx] + (np.arange(tot) - off)
            I.append(idx); T.append((v - A[idx, k]) / D[idx, k])
    I = np.concatenate(I); T = np.clip(np.concatenate(T), 0, 1)
    o = np.lexsort((T, I)); I = I[o]; T = T[o]
    same = I[:-1] == I[1:]; t0 = T[:-1][same]; t1 = T[1:][same]; ii = I[:-1][same]
    keep = (t1 - t0) * L[ii] > TOL; t0, t1, ii = t0[keep], t1[keep], ii[keep]
    M = A[ii] + (0.5 * (t0 + t1))[:, None] * D[ii]
    c = np.floor(M[:, 0]).astype(np.intp); r = np.floor(M[:, 1]).astype(np.intp)
    occ = _ocupada(G, r, c)
    # subtramo sobre una línea vertical x = entero: colisiona solo si las celdas a ambos lados están ocupadas
    ox = np.abs(M[:, 0] - np.round(M[:, 0])) < TOL; cx = np.round(M[:, 0]).astype(np.intp)
    occ[ox] = _ocupada(G, r[ox], cx[ox] - 1) & _ocupada(G, r[ox], cx[ox])
    oy = np.abs(M[:, 1] - np.round(M[:, 1])) < TOL; ry = np.round(M[:, 1]).astype(np.intp)
    occ[oy] = _ocupada(G, ry[oy] - 1, c[oy]) & _ocupada(G, ry[oy], c[oy])
    return np.bincount(ii, weights=occ * (t1 - t0) * L[ii], minlength=n)

def seg_hit(x0, y0, x1, y1, G, R, C):
    """Versión escalar para UN tramo: recorrido incremental de celdas (Amanatides-Woo) con salida
    temprana. La celda de cada subtramo se toma del punto medio, igual que inside_len."""
    import math
    dx = x1 - x0; dy = y1 - y0; INF = float('inf'); Lseg = math.hypot(dx, dy)
    def occ(r, c): return r < 0 or r >= R or c < 0 or c >= C or bool(G[r][c])
    if abs(dx) > 1e-12:
        sx = 1 if dx > 0 else -1; nx = (math.floor(x0) + 1) if dx > 0 else (math.ceil(x0) - 1)
        tX = (nx - x0) / dx; dX = 1.0 / abs(dx)
    else:
        sx = 0; tX = INF; dX = INF
    if abs(dy) > 1e-12:
        ny = (math.floor(y0) + 1) if dy > 0 else (math.ceil(y0) - 1)
        tY = (ny - y0) / dy; dY = 1.0 / abs(dy)
    else:
        tY = INF; dY = INF
    t = 0.0
    while t < 1.0:
        tn = min(tX, tY, 1.0)
        if (tn - t) * Lseg > TOL:
            m = 0.5 * (t + tn); mx = x0 + m * dx; my = y0 + m * dy
            c = math.floor(mx); r = math.floor(my)
            if abs(mx - round(mx)) < TOL:          # sobre línea vertical: ambas celdas
                cx = round(mx)
                if occ(r, cx - 1) and occ(r, cx): return True
            elif abs(my - round(my)) < TOL:        # sobre línea horizontal: ambas celdas
                ry = round(my)
                if occ(ry - 1, c) and occ(ry, c): return True
            elif occ(r, c):
                return True
        if tX <= tn: tX += dX
        if tY <= tn: tY += dY
        t = tn
    return False

def activar(circulo=None):
    """Idempotente: la primera llamada sustituye las funciones; las siguientes solo parchean circulo si no lo estaba."""
    if _ESTADO.get('activo'):
        if circulo is not None and not getattr(circulo.Geo.evalua, '_exacto', False):
            _parchear_circulo(circulo)
        return
    _ESTADO['activo'] = True
    import path_planning_sim.algorithms_v5 as v5
    import path_planning_sim.algorithms_v6 as v6
    import path_planning_sim.algorithms_v8 as v8

    _lst = {}
    def segment_collision(p0, p1):
        p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
        if np.hypot(*(p1 - p0)) < TOL:
            return v5._in_obstacle(p0)
        M = v5.MAZE
        if _lst.get('M') is not M:          # se guarda la referencia: el id no se puede reutilizar
            _lst['M'] = M; _lst['G'] = M.tolist()
        return seg_hit(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), _lst['G'], M.shape[0], M.shape[1])

    def violation(path, step=None):
        P = np.asarray(path, float).reshape(-1, 2)
        if len(P) < 2: return 0.0, 0
        x = inside_len(P[:-1], P[1:], v8.MAZE)
        # tramo degenerado: punto dentro de obstáculo cuenta como tramo malo (como el original)
        deg = np.hypot(*(P[1:] - P[:-1]).T) < TOL
        bad = (x > TOL) | (deg & ~v8.free_mask(P[:-1]))
        return float(x.sum()), int(bad.sum())

    v5.segment_collision = segment_collision
    v6.segment_collision = segment_collision
    v8.segment_collision = segment_collision
    v8.violation = violation
    _bind = v8.bind_map
    def bind_map():
        out = _bind(); v8.segment_collision = segment_collision; v6.segment_collision = segment_collision
        return out
    v8.bind_map = bind_map
    # benchmark/planners.configure() repone en v5 su segment_collision por muestreo en CADA llamada (una por consulta);
    # sin esto, Theta* y el standalone (coste de algorithms_v5) volvían al muestreo. Corrección del 29-nov-2026.
    try:
        import planners as _pl
        if not getattr(_pl.configure, '_exacto', False):
            _cfg = _pl.configure
            def configure(*a, **k):
                out = _cfg(*a, **k); v5.segment_collision = segment_collision
                return out
            configure._exacto = True
            _pl.configure = configure
    except ImportError:
        pass
    if circulo is not None:
        _parchear_circulo(circulo)


def _parchear_circulo(circulo):
    def evalua(self, P):
        P = np.asarray(P, float); N = P.shape[0]
        A = P[:, :-1].reshape(-1, 2); B = P[:, 1:].reshape(-1, 2)
        L = np.hypot(*(B - A).T); viol = inside_len(A, B, self.g)
        return L.reshape(N, -1).sum(1), viol.reshape(N, -1).sum(1)
    evalua._exacto = True
    circulo.Geo.evalua = evalua
