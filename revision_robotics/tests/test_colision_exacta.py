"""Pruebas sintéticas del criterio exacto de colisión (exacto_v2): bordes, vértices, tramos degenerados y
límites del mapa. Las versiones escalar (seg_hit) y vectorizada (inside_len) deben coincidir.
Uso: python3 tests/test_colision_exacta.py"""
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
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exacto_v2 import seg_hit, inside_len

M = np.zeros((6, 6), bool); M[2, 2] = True            # celda ocupada [2,3]x[2,3] (fila = y, columna = x)
M[4, 1] = M[4, 2] = True                              # dos celdas ocupadas contiguas: [1,3]x[4,5]
CASOS = [  # (descripción, x0, y0, x1, y1, colisión esperada)
    ('borde izquierdo de una celda ocupada', 2, 0.5, 2, 3.5, False),
    ('borde derecho de una celda ocupada', 3, 0.5, 3, 3.5, False),
    ('borde inferior de una celda ocupada', 0.5, 2, 3.5, 2, False),
    ('borde superior de una celda ocupada', 0.5, 3, 3.5, 3, False),
    ('costura entre dos celdas ocupadas', 2, 4.2, 2, 4.8, True),
    ('borde exterior de dos celdas ocupadas', 1.2, 4, 2.8, 4, False),
    ('vértice tocado en diagonal', 1, 1, 2, 2, False),
    ('diagonal esquina a esquina sin entrar', 1, 3, 3, 1, False),
    ('diagonal que atraviesa el interior', 1.5, 3.5, 3.5, 1.5, True),
    ('cruce horizontal por el interior', 1, 2.5, 4, 2.5, True),
    ('tramo degenerado en celda libre', 0.5, 0.5, 0.5, 0.5, False),
    ('tramo degenerado en celda ocupada', 2.5, 2.5, 2.5, 2.5, None),   # longitud 0: inside_len = 0; seg_hit no aplica
    ('borde del mapa x = 0 (se toca, no se cruza)', 0, 0.5, 0, 5.5, False),
    ('tramo que sale del mapa', 5.5, 0.5, 6.5, 0.5, True),
    ('tramo libre', 0.5, 0.5, 5.5, 0.5, False),
]
G = M.tolist(); fallos = 0
for d, x0, y0, x1, y1, esp in CASOS:
    v = float(inside_len(np.array([[x0, y0]]), np.array([[x1, y1]]), M)[0]) > 1e-9
    h = seg_hit(x0, y0, x1, y1, G, 6, 6) if (x0, y0) != (x1, y1) else v
    ok = (esp is None or (v == esp and h == esp)) and v == h
    fallos += not ok
    print(f"{'OK ' if ok else 'FALLA'} {d:42s} inside_len={v!s:5} seg_hit={h!s:5} esperado={esp}")
# aleatorio: ambas versiones coinciden en 20 000 tramos, incluidos extremos sobre la rejilla
rng = np.random.default_rng(0); R = rng.random((40, 40)) < 0.3; GR = R.tolist(); dif = 0
for _ in range(20000):
    p = rng.random(4) * 40
    if rng.random() < 0.5: p = np.round(p * 2) / 2              # extremos en bordes, vértices o centros
    a = float(inside_len(p[None, :2], p[None, 2:], R)[0]) > 1e-9
    if np.hypot(p[2] - p[0], p[3] - p[1]) > 1e-9: dif += a != seg_hit(*p, GR, 40, 40)
print('desacuerdos seg_hit vs inside_len en 20 000 tramos:', dif)
# nivel de ruta: un tramo degenerado dentro de una celda ocupada (inside_len = 0, criterio de Geo.evalua) no puede ocultar
# una colisión, porque inicio y meta están libres y el punto interior recibe al menos un tramo de longitud positiva, que
# penetra la celda. segment_collision/violation (lateral) ya lo marcan por el punto; aquí se comprueba el criterio circular.
for d, P in (('punto interior duplicado', [[0.5, 0.5], [2.5, 2.5], [2.5, 2.5], [5.5, 5.5]]),
             ('punto interior triplicado al final', [[0.5, 2.5], [2.5, 2.6], [2.5, 2.6], [2.5, 2.6], [5.5, 2.6]])):
    P = np.asarray(P, float); pen = float(inside_len(P[:-1], P[1:], M).sum())
    ok = pen > 1e-9; fallos += not ok
    print(f"{'OK ' if ok else 'FALLA'} ruta con {d:34s} penetración total={pen:.3f} (debe ser > 0)")
sys.exit(1 if fallos or dif else 0)
