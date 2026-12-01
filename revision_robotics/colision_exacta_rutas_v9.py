"""R2-5: comprobación exacta de las rutas finales guardadas del esquema circular (via_v9_circulo/rutas)."""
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
import sys, os, glob, json, re, collections
import numpy as np
sys.path[:0] = [ROOT + '/revision_robotics', ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
import movingai
from colision_exacta import exact_violation
qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
path_of = {x['map']: x['map_path'] for x in qs}
F = sorted(glob.glob(ROOT + '/via_v9_circulo/rutas/*.npy'))
cache = {}; res = collections.defaultdict(lambda: [0, 0, []])
for f in F:
    b = os.path.basename(f); mapa = b.split('_r')[0] + '.map' if '_r' in b else None
    m = re.match(r'(.+?)_r(\d+)_(.+)_(\d+)\.npy', b); mapa, metodo = m.group(1) + '.map', m.group(3)
    if mapa not in cache: cache[mapa] = np.asarray(movingai.load_map(path_of[mapa]))
    G = cache[mapa]; P = np.load(f)
    Lin, nb = exact_violation(P, G if G.dtype == bool else (G != 0))
    r = res[metodo]; r[0] += 1; r[1] += nb > 0; r[2].append(Lin)
for k, (n, malas, L) in sorted(res.items()):
    print(f'{k:16} rutas={n:3}  con corte de esquina={malas:3}  penetración máx={max(L):.4f} celdas')
print()
res2 = collections.defaultdict(list)
for f in F:
    b = os.path.basename(f); m = re.match(r'(.+?)_r(\d+)_(.+)_(\d+)\.npy', b); mapa = m.group(1) + '.map'
    P = np.load(f); Lin, nb = exact_violation(P, cache[mapa]); L = np.sum(np.hypot(*np.diff(P, axis=0).T))
    segs = len(P) - 1
    res2[m.group(3)].append((100 * Lin / L, nb, segs))
for k, v in sorted(res2.items()):
    v = np.array(v); print(f'{k:10} penetración/longitud: mediana {np.median(v[:,0]):.4f} %, máx {v[:,0].max():.4f} %;  tramos con corte: mediana {np.median(v[:,1]):.0f} de {np.median(v[:,2]):.0f}')
