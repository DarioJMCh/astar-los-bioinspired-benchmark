"""Los 9 optimizadores de paper_via sobre la codificación del círculo (genes en [0,1]).
Parámetros tomados de algorithms_v5 (DE F=0.6 Cr=0.9; PSO w=0.7 c1=c2=1.5; ACO q=0.1 xi=0.85; GA SBX eta=5 pm=0.15 con 5 élites;
SSA PD=20 % SD=10 %; WOA estándar). Diferencias documentadas respecto a v5: los ruidos que v5 da en unidades de mapa se
reescalan al genotipo [0,1] (GA: sigma 0.10->0.02; SSA: ruido normal x0.1) y el GA no reinyecta población por estancamiento,
para que todos gasten exactamente NP*(G+1) evaluaciones."""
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
from circulo import poblacion, G


def _fin(X, f):
    return X[int(np.argmin(f))]

def de(pb, NP, rng, estrategia, F=0.6, CR=0.9):
    X = poblacion(pb, NP, rng); f = pb.coste(X); D = X.shape[1]
    for _ in range(G):
        b = X[np.argmin(f)]; r = rng.integers(NP, size=(3, NP))
        if estrategia == 'rand/1': V = X[r[0]] + F * (X[r[1]] - X[r[2]])
        elif estrategia == 'best/1': V = b + F * (X[r[0]] - X[r[1]])
        else: V = X + F * (b - X) + F * (X[r[0]] - X[r[1]])
        m = rng.random((NP, D)) < CR; m[np.arange(NP), rng.integers(D, size=NP)] = True
        T = np.clip(np.where(m, V, X), 0, 1); ft = pb.coste(T); w = ft <= f; X[w], f[w] = T[w], ft[w]
    return _fin(X, f)

def pso(pb, NP, rng, w=0.7, c1=1.5, c2=1.5):
    X = poblacion(pb, NP, rng); f = pb.coste(X); V = rng.normal(0, 0.05, X.shape); P, fp = X.copy(), f.copy()
    for _ in range(G):
        gb = P[np.argmin(fp)]
        V = w * V + c1 * rng.random(X.shape) * (P - X) + c2 * rng.random(X.shape) * (gb - X)
        X = np.clip(X + V, 0, 1); f = pb.coste(X); m = f < fp; P[m], fp[m] = X[m], f[m]
    return _fin(P, fp)

def gwo(pb, NP, rng):
    X = poblacion(pb, NP, rng); f = pb.coste(X); bx, bf = X[np.argmin(f)].copy(), f.min()
    for t in range(G):
        o = np.argsort(f); a = 2 - 2 * t / G; Xn = np.zeros_like(X)
        for L_ in (X[o[0]], X[o[1]], X[o[2]]):
            A = 2 * a * rng.random(X.shape) - a; C = 2 * rng.random(X.shape); Xn += L_ - A * np.abs(C * L_ - X)
        X = np.clip(Xn / 3, 0, 1); f = pb.coste(X)
        if f.min() < bf: bx, bf = X[np.argmin(f)].copy(), f.min()
    return bx

def woa(pb, NP, rng, b=1.0):
    X = poblacion(pb, NP, rng); f = pb.coste(X); bx, bf = X[np.argmin(f)].copy(), f.min(); D = X.shape[1]
    for t in range(G):
        a = 2 - 2 * t / G; a2 = -1 - t / G
        A = 2 * a * rng.random((NP, D)) - a; C = 2 * rng.random((NP, D)); p = rng.random((NP, 1))
        explota = (np.linalg.norm(A, axis=1, keepdims=True) < 1)
        Xr = X[rng.integers(NP, size=NP)]
        cerco = np.where(explota, bx - A * np.abs(C * bx - X), Xr - A * np.abs(C * Xr - X))
        l = (a2 - 1) * rng.random((NP, 1)) + 1
        espiral = np.abs(bx - X) * np.exp(b * l) * np.cos(2 * np.pi * l) + bx
        X = np.clip(np.where(p < 0.5, cerco, espiral), 0, 1); f = pb.coste(X)
        if f.min() < bf: bx, bf = X[np.argmin(f)].copy(), f.min()
    return bx

def ssa(pb, NP, rng):
    X = poblacion(pb, NP, rng); f = pb.coste(X); D = X.shape[1]; PD, SD = int(NP * .2), int(NP * .1)
    bx, bf = X[np.argmin(f)].copy(), f.min()
    for _ in range(G):
        o = np.argsort(f); X, f = X[o], f[o]; xb, xw = X[0].copy(), X[-1].copy(); R2 = rng.random()
        i = np.arange(PD)[:, None]
        X[:PD] = X[:PD] * np.exp(-i / (rng.random((PD, 1)) * G + 1e-9)) if R2 < 0.8 else X[:PD] + 0.1 * rng.normal(size=(PD, D))
        ii = np.arange(PD, NP)
        lej = ii > NP // 2
        Q = rng.normal(size=(lej.sum(), 1))
        X[ii[lej]] = Q * np.exp((xw - X[ii[lej]]) / (ii[lej, None] ** 2 + 1e-9))
        A = rng.choice([-1, 1], size=((~lej).sum(), D)); A1 = A / np.linalg.norm(A, axis=1, keepdims=True)
        X[ii[~lej]] = xb + np.abs(X[ii[~lej]] - xb) * A1
        s = rng.choice(NP, SD, replace=False); peor = f[s] > f[0]
        X[s[peor]] = xb + 0.1 * rng.normal(size=(peor.sum(), D)) * np.abs(X[s[peor]] - xb)
        X[s[~peor]] = X[s[~peor]] + rng.normal(size=((~peor).sum(), 1)) * np.abs(X[s[~peor]] - xw) / (f[s[~peor], None] - f[-1] + 1e-9)
        X = np.clip(np.nan_to_num(X, nan=0.5), 0, 1); f = pb.coste(X)
        if f.min() < bf: bx, bf = X[np.argmin(f)].copy(), f.min()
    return bx

def ga(pb, NP, rng, eta=5, pm=0.15, elite=5):
    X = poblacion(pb, NP, rng); f = pb.coste(X); D = X.shape[1]
    for t in range(G):
        def torneo(n): c = rng.integers(NP, size=(n, 3)); return c[np.arange(n), np.argmin(f[c], 1)]
        n = (NP + 1) // 2; p1, p2 = X[torneo(n)], X[torneo(n)]
        u = rng.random((n, D)); bc = np.where(u <= .5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
        H = np.vstack([.5 * ((1 + bc) * p1 + (1 - bc) * p2), .5 * ((1 - bc) * p1 + (1 + bc) * p2)])[:NP]
        sig = 0.10 - 0.08 * t / G; m = rng.random(H.shape) < pm; H = np.clip(H + m * rng.normal(0, sig, H.shape), 0, 1)
        fh = pb.coste(H); e = np.argsort(f)[:elite]
        U = np.vstack([X[e], H]); fu = np.concatenate([f[e], fh]); k = np.argsort(fu)[:NP]; X, f = U[k], fu[k]
    return _fin(X, f)

def aco(pb, NP, rng, q=0.1, xi=0.85):
    X = poblacion(pb, NP, rng); f = pb.coste(X); o = np.argsort(f); X, f = X[o], f[o]
    r = np.arange(1, NP + 1); w = np.exp(-((r - 1) ** 2) / (2 * (q * NP) ** 2)); w /= w.sum()
    for _ in range(G):
        l = rng.choice(NP, size=NP, p=w)
        sq = (X * X).sum(1); Dm = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0))   # distancias del archivo
        sig = (xi * Dm.sum(1) / (NP - 1) + 1e-6)[l][:, None]          # como v5: media de ||x_l - x_j||, escalar por muestra
        S = np.clip(X[l] + sig * rng.normal(size=X.shape), 0, 1); fs = pb.coste(S)
        U = np.vstack([X, S]); fu = np.concatenate([f, fs]); k = np.argsort(fu)[:NP]; X, f = U[k], fu[k]
    return X[0]

OPT9 = {'DE/rand/1': lambda pb, NP, r: de(pb, NP, r, 'rand/1'), 'DE/best/1': lambda pb, NP, r: de(pb, NP, r, 'best/1'),
        'DE/curr-to-best': lambda pb, NP, r: de(pb, NP, r, 'curr-to-best'), 'PSO': pso, 'GWO': gwo, 'WOA': woa, 'SSA': ssa, 'GA': ga, 'ACO': aco}
