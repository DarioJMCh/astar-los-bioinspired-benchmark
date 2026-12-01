#!/usr/bin/env python3
"""Revisión Robotics, controles de implementación (auditoría externa, 30-nov-2026), con la comprobación EXACTA.
No modifica opt9.py ni algorithms_v5/v8: las variantes canónicas se definen aquí y se comparan, con las MISMAS
semillas de la campaña principal (rep 0-2, 220 consultas), contra los resultados publicados.
  DEc  : DE circular (rand/1, best/1, current-to-best/1) con índices donantes distintos entre sí y del individuo
         objetivo (formulación clásica de Storn y Price). En opt9.de se eligen con reemplazo.
  ACOc : ACO-R con desviación por componente, sigma_l^i = xi * sum_e |x_e^i - x_l^i| / (NP-1) (Socha y Dorigo, 2008),
         en los esquemas circular y lateral. En la implementación evaluada sigma es escalar (media de distancias euclídeas).
  ACOc también en el standalone (solo), y en el refinamiento de A*+LOS lateral (lat_los) y circular (cir_los), con las
         semillas de esos experimentos (pruebas_v2.py BIO_SOLO, semilla_los_lateral.py, circular_revision.py semilla_los).
Uso: python3 controles_r1.py [--procs 14] [--prueba]  -> controles_r1.csv (retoma)"""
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
import argparse, csv, json, os, sys, time, zlib
import multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = ROOT + '/benchmark'; PKG = ROOT + '/ros2_ws/src/path_planning_sim'
sys.path[:0] = [HERE, ROOT + '/via_v8', ROOT + '/via_v9_circulo', BENCH, PKG]
import movingai
import circulo as C, opt9
OUT = f'{HERE}/controles_r1.csv'
QS = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
LAT_NAMES = ['PSO', 'DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'GWO', 'ACO', 'GA', 'WOA', 'SSA']
_ACT = {}


def make_step(mod):
    """Paso de ACO-R con sigma por componente, sigma_l^i = xi * sum_e |x_e^i - x_l^i| / (NP-1), para la clase ACO del
    módulo mod (algorithms_v5 o la copia privada de algorithms_v8), con los globales NP, clamp y path_cost de ese módulo."""
    def step(self, gen):
        NP = mod.NP; w = self._weights(); A = self.archive
        new = []
        for _ in range(NP):
            l = np.random.choice(NP, p=w)
            sig = self.xi * np.abs(A - A[l]).sum(0) / (NP - 1) + 1e-6
            new.append(mod.clamp(A[l] + sig * np.random.randn(self.dim), self.k))
        cost = np.array([mod.path_cost(s, self.start, self.goal, self.k) for s in new])
        comb = np.vstack([A, new]); cc = np.concatenate([self.ac, cost]); idx = np.argsort(cc)[:NP]
        self.archive = comb[idx]; self.ac = cc[idx]
        self._update_best(self.archive[0], self.ac[0], gen); self.history.append(self.best_cost)
    return step


def activar():
    if not _ACT:
        import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6, path_planning_sim.algorithms_v8 as v8
        import exacto; exacto.activar(C)
        mod = v8._V5_VIA

        mod.ACO.step = make_step(mod)
        import path_planning_sim.algorithms_v5 as v5            # standalone: la clase de v5 con sus propios globales
        v5.ACO.step = make_step(v5)
        opt9.OPT9['ACO'] = aco_canon                             # circular_revision.tarea usa opt9.OPT9
        import pruebas_v2 as P2, semilla_los_lateral as SL, circular_revision as CR, argparse as _ap
        # la comprobación exacta ya está activada arriba (una vez): los scripts no deben reactivarla
        SL.EXACTO = False; SL.RUTAS = f'{HERE}/rutas_controles_aco_los'   # no sobrescribir las rutas guardadas
        CR.ARGS = _ap.Namespace(exacto=False)
        P2.Q = {(x['map'], x['q']): x for x in QS}; SL.Q = P2.Q
        _ACT['SL'] = SL; _ACT['CR'] = CR; _ACT['P2'] = P2
        _ACT['ok'] = True


def donantes(rng, NP, n):
    """n filas de índices (NP,), distintos entre sí y del índice objetivo de cada columna."""
    i = np.arange(NP); r = np.empty((n, NP), np.int64)
    for k in range(n):
        r[k] = rng.integers(NP, size=NP)
        while True:
            bad = r[k] == i
            for j in range(k): bad |= r[k] == r[j]
            if not bad.any(): break
            r[k, bad] = rng.integers(NP, size=int(bad.sum()))
    return r


def de_canon(pb, NP, rng, estrategia, F=0.6, CR=0.9):
    X = opt9.poblacion(pb, NP, rng); f = pb.coste(X); D = X.shape[1]
    for _ in range(opt9.G):
        b = X[np.argmin(f)]; r = donantes(rng, NP, 3 if estrategia == 'rand/1' else 2)
        if estrategia == 'rand/1': V = X[r[0]] + F * (X[r[1]] - X[r[2]])
        elif estrategia == 'best/1': V = b + F * (X[r[0]] - X[r[1]])
        else: V = X + F * (b - X) + F * (X[r[0]] - X[r[1]])
        m = rng.random((NP, D)) < CR; m[np.arange(NP), rng.integers(D, size=NP)] = True
        T = np.clip(np.where(m, V, X), 0, 1); ft = pb.coste(T); w = ft <= f; X[w], f[w] = T[w], ft[w]
    return opt9._fin(X, f)


def sum_abs_dif(X):
    """S[l, d] = sum_e |X[e, d] - X[l, d]| sin matrices NP x NP x D (orden por columna)."""
    NP = X.shape[0]; o = np.argsort(X, 0); Xs = np.take_along_axis(X, o, 0); cs = np.cumsum(Xs, 0)
    rk = np.arange(NP)[:, None]; tot = cs[-1]
    Ss = Xs * rk - (cs - Xs) + (tot - cs) - Xs * (NP - 1 - rk)
    S = np.empty_like(X); np.put_along_axis(S, o, Ss, 0); return S


def aco_canon(pb, NP, rng, q=0.1, xi=0.85):
    X = opt9.poblacion(pb, NP, rng); f = pb.coste(X); o = np.argsort(f); X, f = X[o], f[o]
    r = np.arange(1, NP + 1); w = np.exp(-((r - 1) ** 2) / (2 * (q * NP) ** 2)); w /= w.sum()
    for _ in range(opt9.G):
        l = rng.choice(NP, size=NP, p=w)
        sig = (xi * sum_abs_dif(X) / (NP - 1) + 1e-6)[l]
        S = np.clip(X[l] + sig * rng.normal(size=X.shape), 0, 1); fs = pb.coste(S)
        U = np.vstack([X, S]); fu = np.concatenate([f, fs]); k = np.argsort(fu)[:NP]; X, f = U[k], fu[k]
    return X[0]


def tarea(t):
    esq, met, qi, rep = t
    activar(); q = QS[qi]
    if esq == 'solo':       # ACO-R canónico standalone; mismo flujo y semilla que pruebas_v2.py (BIO_SOLO)
        r = _ACT['P2'].run_one((q['map'], q['q'], 'BIO_SOLO', 'ACO', rep))
        return dict(esquema=esq, metodo=met, map=q['map'], query=q['q'], rep=rep, k=r['k_stations'],
                    length=r['length'], feasible=r['feasible'])
    if esq == 'lat_los':
        r = _ACT['SL'].run_one((q['map'], q['q'], 'BIO@LOS', 'ACO', rep))
        return dict(esquema=esq, metodo=met, map=q['map'], query=q['q'], rep=rep, k=r['k'], length=r['length'], feasible=r['feasible'])
    if esq == 'cir_los':
        r = _ACT['CR'].tarea(('semilla_los', qi, 'ACO', rep))[0]
        return dict(esquema=esq, metodo=met, map=q['map'], query=q['q'], rep=rep, k=r['k'], length=r['L_podada'], feasible=r['factible'])
    if esq == 'lat':        # ACO-R canónico, lateral; semilla y flujo idénticos a pruebas_v2.py (BIO@A*)
        import planners, path_planning_sim.algorithms_v8 as v8
        planners.configure(movingai.load_map(q['map_path']), PKG, allow_reconfigure=True)
        v8.bind_map(); v8.VIA_K_MAX = 1024
        s = np.array([q['start_col'] + .5, q['start_row'] + .5]); g = np.array([q['goal_col'] + .5, q['goal_row'] + .5])
        np.random.seed(zlib.adler32(f"{q['map']}|{q['q']}|BIO@A*|ACO|{rep}".encode()) & 0xffffffff)
        via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0); n = v8.k_for_via(via)
        cls, kw, _n, _c = v8.ALGO_CONFIG_V8[LAT_NAMES.index('ACO')]
        o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
        for gen in range(1, v8.MAX_GEN + 1): o.step(gen)
        P = np.asarray(o.get_path(), float)
        return dict(esquema=esq, metodo=met, map=q['map'], query=q['q'], rep=rep, k=n,
                    length=float(v8.path_length(P)), feasible=int(v8.count_collisions(P) == 0))
    geo, s, g, cen = C.preparar(q); pb = C.Problema(geo, s, g, cen, 6.0); k = pb.k
    opt9.G = 150; base = 'ACO' if met == 'ACOc' else met[:-1]       # 'DE/best/1c' -> 'DE/best/1'
    rng = np.random.default_rng(zlib.adler32(f'{q["map"]}|{q["q"]}|{base}|{rep}'.encode()))
    if met == 'ACOc': U = aco_canon(pb, 10 * k, rng)
    else: U = de_canon(pb, 10 * k, rng, {'DE/rand/1': 'rand/1', 'DE/best/1': 'best/1', 'DE/curr-to-best': 'ctb'}[base])
    P2 = C.poda(geo, pb.decode(U[None])[0]); L2, v2 = geo.evalua(P2[None])
    return dict(esquema=esq, metodo=met, map=q['map'], query=q['q'], rep=rep, k=k, length=round(float(L2[0]), 4), feasible=int(v2[0] == 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=os.cpu_count()); ap.add_argument('--prueba', action='store_true')
    a = ap.parse_args()
    T = [(e, m, qi, r) for (e, m) in [('cir', 'DE/rand/1c'), ('cir', 'DE/best/1c'), ('cir', 'DE/curr-to-bestc'), ('cir', 'ACOc'), ('lat', 'ACOc'),
                                   ('solo', 'ACOc'), ('lat_los', 'ACOc'), ('cir_los', 'ACOc')]
         for qi in range(len(QS)) for r in range(3)]
    if a.prueba:
        qi = [i for i, q in enumerate(QS) if q['map'] == 'lgt101d.map' and q['q'] == 0][0]
        for t in [t for t in T if t[2] == qi and t[3] == 0]:
            c = time.time(); print(tarea(t), f'{time.time()-c:.1f}s', flush=True)
        print(len(T), 'tareas'); return
    hechos = set()
    if os.path.exists(OUT):
        hechos = {(r['esquema'], r['metodo'], r['map'], r['query'], r['rep']) for r in csv.DictReader(open(OUT))}
    T = [t for t in T if (t[0], t[1], QS[t[2]]['map'], str(QS[t[2]]['q']), str(t[3])) not in hechos]
    T.sort(key=lambda t: (t[0] not in ('cir', 'cir_los'), -QS[t[2]]['rows'] * QS[t[2]]['cols']))
    print(f'{len(T)} corridas pendientes -> {OUT}', flush=True)
    t0 = time.time(); nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh, mp.get_context('fork').Pool(a.procs, maxtasksperchild=100) as pool:
        w = None
        for i, row in enumerate(pool.imap_unordered(tarea, T, chunksize=1), 1):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if nuevo: w.writeheader()
            w.writerow(row); fh.flush()
            if i % 200 == 0 or i == len(T):
                el = time.time() - t0; print(f'{time.strftime("%H:%M")} [{i}/{len(T)}] ETA {el/i*(len(T)-i)/60:.0f} min', flush=True)
    print('FIN', flush=True)


if __name__ == '__main__':
    main()
