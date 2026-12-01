"""
Prueba previa V9 (pedida por el tutor el 24-sep-2026): en vez de mover cada punto de Douglas–Peucker solo sobre un
segmento lateral (V8), cada punto puede moverse a cualquier sitio de un CÍRCULO centrado en él. Los círculos pueden
solaparse; al final se PODAN los puntos que queden a menos de 1 celda de su vecino (si la ruta sigue libre).

Todo lo demás igual que V8: A* crudo, k mínimo de DP (k_for_via, VIA_K_MAX=1024), coste = longitud; si hay colisión,
PEN + longitud dentro de obstáculo (regla de Deb), comprobador de colisiones por muestreo cada 0,2 celdas.
Genes por punto: (rho, phi) en [0,1]^2 -> p = c + r*sqrt(rho)*(cos 2*pi*phi, sin 2*pi*phi)  (uniforme en el disco).
Población NP = 5*D = 10k (Storn y Price 1997, D = 2k); G = 150 generaciones para todos.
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
import sys, os, json, time, csv, zlib, numpy as np, multiprocessing as mp
sys.path[:0] = [ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
import movingai, planners
PKG = ROOT + '/ros2_ws/src/path_planning_sim'
STEP, PEN, G, PODA = 0.20, 1.0e6, 150, 1.0
RADIOS = [3.0, 6.0]; OPTS = ['DE/best/1', 'PSO', 'GWO']; REPS = 3
QS = [q for q in json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json')) if q['q'] == 0]


class Geo:
    def __init__(self, grid):
        self.g = np.asarray(grid, bool); self.R, self.C = self.g.shape
    def malos(self, pts):
        c = np.floor(pts[..., 0]).astype(np.intp); r = np.floor(pts[..., 1]).astype(np.intp)
        fuera = (r < 0) | (r >= self.R) | (c < 0) | (c >= self.C)
        out = fuera.copy(); d = ~fuera; out[d] = self.g[r[d], c[d]]; return out
    def evalua(self, P):
        """P (N, M, 2). Devuelve longitud (N,) y longitud dentro de obstáculo (N,)."""
        A = P[:, :-1].reshape(-1, 2); B = P[:, 1:].reshape(-1, 2); L = np.hypot(*(B - A).T)
        n = np.maximum((L / STEP).astype(np.intp) + 2, 3)
        idx = np.repeat(np.arange(len(A)), n); st = np.repeat(np.cumsum(n) - n, n)
        t = (np.arange(n.sum()) - st) / np.repeat(n - 1, n)
        mal = self.malos(A[idx] + (B - A)[idx] * t[:, None]).astype(float)
        viol = np.bincount(idx, weights=mal, minlength=len(A)) / (n - 1) * L
        N = P.shape[0]
        return L.reshape(N, -1).sum(1), viol.reshape(N, -1).sum(1)
    def libre(self, p, q):
        _, v = self.evalua(np.array([[p, q]])); return v[0] == 0


class Problema:
    def __init__(self, geo, s, g, centros, r):
        self.geo, self.s, self.g, self.c, self.r, self.k = geo, s, g, centros, r, len(centros)
    def decode(self, U):
        U = np.clip(U, 0, 1).reshape(len(U), self.k, 2)
        rad = self.r * np.sqrt(U[..., 0]); ang = 2 * np.pi * U[..., 1]
        pts = self.c[None] + np.stack([rad * np.cos(ang), rad * np.sin(ang)], -1)
        N = len(U)
        return np.concatenate([np.repeat(self.s[None, None], N, 0), pts, np.repeat(self.g[None, None], N, 0)], 1)
    def coste(self, U):
        L, v = self.geo.evalua(self.decode(U))
        return np.where(v > 0, PEN + v, L)


def poblacion(pb, NP, rng):
    D = 2 * pb.k; n_exp = max(2, int(NP * 0.45))
    U = rng.random((NP, D))
    U[0, 0::2] = 0.0                                   # élite: los puntos DP exactos (rho = 0)
    U[1:n_exp, 0::2] = np.clip(np.abs(rng.normal(0, 0.1, (n_exp - 1, pb.k))), 0, 1)   # perturbados cerca del centro
    return U


def de_best1(pb, NP, rng, F=0.5, CR=0.9):
    X = poblacion(pb, NP, rng); f = pb.coste(X); D = X.shape[1]
    for _ in range(G):
        b = X[np.argmin(f)]
        r1, r2 = (rng.integers(NP, size=NP) for _ in range(2))
        V = b + F * (X[r1] - X[r2])
        m = rng.random((NP, D)) < CR; m[np.arange(NP), rng.integers(D, size=NP)] = True
        Tt = np.clip(np.where(m, V, X), 0, 1); ft = pb.coste(Tt)
        w = ft <= f; X[w], f[w] = Tt[w], ft[w]
    return X[np.argmin(f)]


def pso(pb, NP, rng, c1=1.5, c2=1.5):
    X = poblacion(pb, NP, rng); f = pb.coste(X); V = np.zeros_like(X); Pb, fp = X.copy(), f.copy()
    for t in range(G):
        w = 0.9 - 0.5 * t / G; gb = Pb[np.argmin(fp)]
        V = w * V + c1 * rng.random(X.shape) * (Pb - X) + c2 * rng.random(X.shape) * (gb - X)
        X = np.clip(X + V, 0, 1); f = pb.coste(X)
        m = f < fp; Pb[m], fp[m] = X[m], f[m]
    return Pb[np.argmin(fp)]


def gwo(pb, NP, rng):
    X = poblacion(pb, NP, rng); f = pb.coste(X); bx, bf = X[np.argmin(f)].copy(), f.min()
    for t in range(G):
        o = np.argsort(f); a = 2 - 2 * t / G
        Xn = np.zeros_like(X)
        for L_ in (X[o[0]], X[o[1]], X[o[2]]):
            A = 2 * a * rng.random(X.shape) - a; C = 2 * rng.random(X.shape)
            Xn += L_ - A * np.abs(C * L_ - X)
        X = np.clip(Xn / 3, 0, 1); f = pb.coste(X)
        if f.min() < bf: bx, bf = X[np.argmin(f)].copy(), f.min()
    return bx


def descenso(pb, n_ang=16, n_rad=4, sweeps=30):
    """Control determinista: cada punto prueba posiciones en su disco y acepta la que más acorta sin colisionar."""
    U = np.zeros(2 * pb.k); cand = np.array([(rr, aa) for rr in np.linspace(0, 1, n_rad + 1) for aa in np.linspace(0, 1, n_ang, endpoint=False)])
    fbest = pb.coste(U[None])[0]; it = 0
    for it in range(sweeps):
        mejora = False
        for i in range(pb.k):
            T = np.repeat(U[None], len(cand), 0); T[:, 2 * i:2 * i + 2] = cand
            f = pb.coste(T); j = int(np.argmin(f))
            if f[j] < fbest - 1e-9: U, fbest, mejora = T[j].copy(), f[j], True
        if not mejora: break
    return U, it + 1


def poda(geo, P, umbral=PODA):
    P = [p for p in P]; cambio = True
    while cambio:
        cambio = False
        for i in range(1, len(P) - 1):
            if min(np.hypot(*(P[i] - P[i - 1])), np.hypot(*(P[i + 1] - P[i]))) < umbral and geo.libre(P[i - 1], P[i + 1]):
                del P[i]; cambio = True; break
    return np.array(P)


def preparar(q):
    grid = movingai.load_map(q['map_path'])
    planners.configure(grid, PKG, allow_reconfigure=True)
    import path_planning_sim.algorithms_v8 as v8
    v8.bind_map(); v8.VIA_K_MAX = 1024
    s = np.array([q['start_col'] + .5, q['start_row'] + .5]); g = np.array([q['goal_col'] + .5, q['goal_row'] + .5])
    base = v8.run_astar(s, g)[0]; via = v8.Via(base, half_width=3.0); n = v8.k_for_via(via)
    centros = via.decode(via.encode_seed(n).ravel())
    return Geo(grid), s, g, np.asarray(centros)


def tarea(t):
    q, r, metodo, rep = t
    geo, s, g, centros = preparar(q); pb = Problema(geo, s, g, centros, r)
    k = pb.k; NP = 10 * k
    t0 = time.time()
    if metodo == 'descenso':
        U, sw = descenso(pb); extra = dict(sweeps=sw)
    else:
        rng = np.random.default_rng(zlib.adler32(f'{q["map"]}|{r}|{metodo}|{rep}'.encode()))
        U = {'DE/best/1': de_best1, 'PSO': pso, 'GWO': gwo}[metodo](pb, NP, rng); extra = {}
    P = pb.decode(U[None])[0]; L, v = geo.evalua(P[None]); P2 = poda(geo, P); L2, v2 = geo.evalua(P2[None])
    seed_L = geo.evalua(np.vstack([s, centros, g])[None])[0][0]
    os.makedirs('rutas', exist_ok=True); np.save(f'rutas/{q["map"][:-4]}_r{int(r)}_{metodo.replace("/", "")}_{rep}.npy', P2)
    return dict(map=q['map'], radio=r, metodo=metodo, rep=rep, k=k, NP=NP if metodo != 'descenso' else '', G=G if metodo != 'descenso' else '',
                L_semilla_DP=round(float(seed_L), 4), L_opt=round(float(L[0]), 4), factible=int(v2[0] == 0), L_podada=round(float(L2[0]), 4),
                nodos_antes=len(P) - 2, nodos_despues=len(P2) - 2, seg=round(time.time() - t0, 1), **extra)


if __name__ == '__main__':
    OUT = 'resultados_v9.csv'
    tareas = [(q, r, m, rep) for q in QS for r in RADIOS for m in OPTS for rep in range(REPS)] + [(q, r, 'descenso', 0) for q in QS for r in RADIOS]
    if len(sys.argv) > 1 and sys.argv[1] == 'piloto':
        q = [q for q in QS if q['map'] == 'Sydney_0_512.map'][0]
        for t in [(q, 6.0, 'DE/best/1', 0), (q, 6.0, 'descenso', 0)]: print(tarea(t), flush=True)
        sys.exit()
    hechos = set()
    if os.path.exists(OUT): hechos = {(r['map'], float(r['radio']), r['metodo'], int(r['rep'])) for r in csv.DictReader(open(OUT))}
    tareas = [t for t in tareas if (t[0]['map'], t[1], t[2], t[3]) not in hechos]
    cols = ['map', 'radio', 'metodo', 'rep', 'k', 'NP', 'G', 'L_semilla_DP', 'L_opt', 'factible', 'L_podada', 'nodos_antes', 'nodos_despues', 'seg', 'sweeps']
    nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f, mp.Pool(os.cpu_count(), maxtasksperchild=20) as p:
        w = csv.DictWriter(f, fieldnames=cols)
        if nuevo: w.writeheader()
        for row in p.imap_unordered(tarea, tareas):
            w.writerow(row); f.flush()
    print('FIN', flush=True)
