#!/usr/bin/env python3
"""Revisión Robotics: campaña complementaria con SEMILLAS NUEVAS (auditoría externa, punto 4.3).
Las campañas derivan la semilla de Adler-32, que repite semillas entre consultas distintas. Aquí se repiten, con la
comprobación EXACTA (exacto v1, la de las campañas) y la misma configuración, DE/best/1, DE/current-to-best/1, PSO y
ACO-R (canónico) en los esquemas lateral y circular, 220 consultas x 3 repeticiones = 5280 corridas, con semillas de
numpy.random.SeedSequence alimentada por SHA-256 de 'mapa|consulta|esquema|método|rep|semillas_r1'.
  lateral : mismo flujo que pruebas_v2.py (BIO@A*), generador legado (MT19937) sembrado con 4 palabras de 32 bits.
  circular: mismo flujo que circular_revision.py (campana), default_rng(SeedSequence) (PCG64), con poda final.
Se comprueba que las 5280 semillas son distintas. Uso: python3 semillas_r1.py [--procs 15] -> semillas_r1.csv (retoma)"""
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
import argparse, csv, hashlib, os, sys, time
import multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import controles_r1 as CT
QS = CT.QS; C = CT.C; opt9 = CT.opt9
OUT = f'{HERE}/semillas_r1.csv'
ALGS = ['DE/best/1', 'DE/curr-to-best', 'PSO', 'ACO']


def semilla(q, esq, alg, rep):
    txt = f"{q['map']}|{q['q']}|{esq}|{alg}|{rep}|semillas_r1"
    return np.random.SeedSequence(int.from_bytes(hashlib.sha256(txt.encode()).digest(), 'big'))


def tarea(t):
    esq, alg, qi, rep = t
    CT.activar(); q = QS[qi]; ss = semilla(q, esq, alg, rep)
    if esq == 'lat':
        import planners, movingai, path_planning_sim.algorithms_v8 as v8
        planners.configure(movingai.load_map(q['map_path']), CT.PKG, allow_reconfigure=True)
        v8.bind_map(); v8.VIA_K_MAX = 1024
        s = np.array([q['start_col'] + .5, q['start_row'] + .5]); g = np.array([q['goal_col'] + .5, q['goal_row'] + .5])
        np.random.seed(ss.generate_state(4))
        via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0); n = v8.k_for_via(via)
        cls, kw, _n, _c = v8.ALGO_CONFIG_V8[CT.LAT_NAMES.index(alg)]
        o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
        for gen in range(1, v8.MAX_GEN + 1): o.step(gen)
        P = np.asarray(o.get_path(), float); L, fe = float(v8.path_length(P)), int(v8.count_collisions(P) == 0)
    else:
        geo, s, g, cen = C.preparar(q); pb = C.Problema(geo, s, g, cen, 6.0); n = pb.k
        opt9.G = 150; U = opt9.OPT9[alg](pb, 10 * n, np.random.default_rng(ss))      # ACO -> ACO-R canónico (activar)
        P2 = C.poda(geo, pb.decode(U[None])[0]); L2, v2 = geo.evalua(P2[None])
        L, fe = round(float(L2[0]), 4), int(v2[0] == 0)
    return dict(esquema=esq, metodo=alg, map=q['map'], query=q['q'], rep=rep, k=n, length=L, feasible=fe,
                semilla=hex(ss.entropy)[2:18])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=os.cpu_count() - 1); a = ap.parse_args()
    T = [(e, m, qi, r) for e in ('lat', 'cir') for m in ALGS for qi in range(len(QS)) for r in range(3)]
    st = {tuple(semilla(QS[qi], e, m, r).generate_state(4)) for e, m, qi, r in T}
    assert len(st) == len(T) == 5280, (len(st), len(T))
    print('5280 semillas distintas', flush=True)
    hechos = set()
    if os.path.exists(OUT):
        hechos = {(r['esquema'], r['metodo'], r['map'], r['query'], r['rep']) for r in csv.DictReader(open(OUT))}
    T = [t for t in T if (t[0], t[1], QS[t[2]]['map'], str(QS[t[2]]['q']), str(t[3])) not in hechos]
    T.sort(key=lambda t: (t[0] != 'cir', -QS[t[2]]['rows'] * QS[t[2]]['cols']))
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
