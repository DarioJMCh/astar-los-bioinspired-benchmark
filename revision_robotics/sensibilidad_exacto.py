#!/usr/bin/env python3
"""Revisión Robotics (R1-2): sensibilidad a los parámetros, con la comprobación EXACTA, en las 220 consultas.
Esquemas lateral (algorithms_v8) y circular (opt9), sin modificar sus archivos. Barridos:
  base  : configuración de la campaña (DE F=0.6 CR=0.9; PSO w=0.7; N y G de la campaña; h=3 / r=6), con las
          mismas semillas que el resto del barrido -> referencia pareada.
  param : DE/best/1 y DE/curr-to-best/1 con F en {0.4,0.6,0.8} x CR en {0.5,0.9} (sin la base); PSO con w en {0.4,0.9}.
  pop   : N distinto con el MISMO presupuesto N(G+1): lateral N=70 (G=45) y N=140 (G=22); circular N=5k (G=301) y
          N=20k (G=74). DE/best/1, DE/curr-to-best/1 y PSO.
  dom   : tamaño del dominio: lateral h en {1.5, 6}; circular r en {3, 12}; DE/best/1 y descenso.
Semilla: adler32('map|q|esquema|barrido|config|metodo|rep|sens'). Una repetición (rep 0) por consulta y configuración.
Uso: python3 sensibilidad_exacto.py [--procs 14] [--prueba]   -> sensibilidad_exacto.csv (retoma)"""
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
sys.path[:0] = [HERE, ROOT + '/via_v9_circulo', BENCH, PKG]
import movingai
import circulo as C, opt9
OUT = f'{HERE}/sensibilidad_exacto.csv'
QS = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
LAT_NAMES = ['PSO', 'DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'GWO', 'ACO', 'GA', 'WOA', 'SSA']
_ACT = {}


def activar():
    if not _ACT:
        import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6, path_planning_sim.algorithms_v8
        import exacto; exacto.activar(C); _ACT['ok'] = True


def configs():
    T = []
    for esq in ('lat', 'cir'):
        for m in ('DE/best/1', 'DE/curr-to-best', 'PSO'):
            T.append((esq, 'base', 'base', m, {}))
        for m in ('DE/best/1', 'DE/curr-to-best'):
            for F in (0.4, 0.6, 0.8):
                for CR in (0.5, 0.9):
                    if (F, CR) != (0.6, 0.9): T.append((esq, 'param', f'F={F},CR={CR}', m, dict(F=F, CR=CR)))
        for w in (0.4, 0.9): T.append((esq, 'param', f'w={w}', 'PSO', dict(w=w)))
        pops = [(70, 45), (140, 22)] if esq == 'lat' else [('5k', 301), ('20k', 74)]
        for N, G in pops:
            for m in ('DE/best/1', 'DE/curr-to-best', 'PSO'):
                T.append((esq, 'pop', f'N={N},G={G}', m, dict(N=N, G=G)))
        for dom in ((1.5, 6.0) if esq == 'lat' else (3.0, 12.0)):
            for m in ('DE/best/1', 'descenso'):
                T.append((esq, 'dom', f'{"h" if esq == "lat" else "r"}={dom}', m, dict(dom=dom)))
    return T


def tarea(t):
    esq, barr, cfg, met, par, qi, rep = t
    activar()
    q = QS[qi]
    semilla = zlib.adler32((par.get('semilla_txt') or f"{q['map']}|{q['q']}|{esq}|{barr}|{cfg}|{met}|{rep}|sens").encode()) & 0xffffffff
    if esq == 'lat':
        import planners, path_planning_sim.algorithms_v8 as v8
        planners.configure(movingai.load_map(q['map_path']), PKG, allow_reconfigure=True)
        v8.bind_map(); v8.VIA_K_MAX = 1024
        s = np.array([q['start_col'] + .5, q['start_row'] + .5]); g = np.array([q['goal_col'] + .5, q['goal_row'] + .5])
        pa = v8.run_astar(s, g)[0]
        via = v8.Via(pa, half_width=par.get('dom', 3.0)); n = v8.k_for_via(via)
        if met == 'descenso':
            P = v8.via_descent(via, s, g, n)[0]
        else:
            N, G = par.get('N', 35), par.get('G', 90)
            v8._V5_VIA.NP = N; v8._V5_VIA.MAX_GEN = G
            np.random.seed(semilla)
            cls, kw, _n, _c = v8.ALGO_CONFIG_V8[LAT_NAMES.index(met)]
            kw = dict(kw)
            if 'F' in par: kw.update(F=par['F'], Cr=par['CR'])
            o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
            if 'w' in par: o.w = par['w']
            for gen in range(1, G + 1): o.step(gen)
            P = o.get_path()
            v8._V5_VIA.NP = 35; v8._V5_VIA.MAX_GEN = 90
        P = np.asarray(P, float)
        return dict(esquema=esq, barrido=barr, config=cfg, metodo=met, map=q['map'], query=q['q'], rep=rep, k=n,
                    length=float(v8.path_length(P)), feasible=int(v8.count_collisions(P) == 0))
    geo, s, g, cen = C.preparar(q)
    pb = C.Problema(geo, s, g, cen, par.get('dom', 6.0)); k = pb.k
    if met == 'descenso':
        U = C.descenso(pb)[0]
    else:
        Nm = {'5k': 5, '20k': 20}.get(par.get('N'), 10); G = par.get('G', 150)
        opt9.G = G; rng = np.random.default_rng(semilla)
        if met == 'PSO': U = opt9.pso(pb, Nm * k, rng, w=par.get('w', 0.7))
        else: U = opt9.de(pb, Nm * k, rng, 'best/1' if met == 'DE/best/1' else 'curr-to-best', F=par.get('F', 0.6), CR=par.get('CR', 0.9))
        opt9.G = 150
    P2 = C.poda(geo, pb.decode(U[None])[0]); L2, v2 = geo.evalua(P2[None])
    return dict(esquema=esq, barrido=barr, config=cfg, metodo=met, map=q['map'], query=q['q'], rep=rep, k=k,
                length=round(float(L2[0]), 4), feasible=int(v2[0] == 0))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=os.cpu_count()); ap.add_argument('--prueba', action='store_true')
    a = ap.parse_args()
    tareas = [(e, b, c, m, p, qi, r) for (e, b, c, m, p) in configs() for qi in range(len(QS))
              for r in range(1)]   # 1 repetición (rep 0) por consulta: comparación pareada con la base
    if a.prueba:
        qi = [i for i, q in enumerate(QS) if q['map'] == 'lgt101d.map' and q['q'] == 0][0]
        sel = [t for t in tareas if t[5] == qi and t[6] == 0]
        for t in sel[::4]:
            c = time.time(); print(tarea(t), f'{time.time()-c:.1f}s', flush=True)
        print(len(tareas), 'tareas en total'); return
    hechos = set()
    if os.path.exists(OUT):
        hechos = {(r['esquema'], r['barrido'], r['config'], r['metodo'], r['map'], r['query'], r['rep']) for r in csv.DictReader(open(OUT))}
    tareas = [t for t in tareas if (t[0], t[1], t[2], t[3], QS[t[5]]['map'], str(QS[t[5]]['q']), str(t[6])) not in hechos]
    # primero las tareas caras (circular, consultas grandes) para equilibrar la carga
    tareas.sort(key=lambda t: (t[0] != 'cir', -QS[t[5]]['rows'] * QS[t[5]]['cols']))
    print(f'{len(tareas)} corridas pendientes -> {OUT}', flush=True)
    t0 = time.time(); nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh, mp.get_context('fork').Pool(a.procs, maxtasksperchild=200) as pool:
        w = None
        for i, row in enumerate(pool.imap_unordered(tarea, tareas, chunksize=2), 1):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(row))
                if nuevo: w.writeheader()
            w.writerow(row); fh.flush()
            if i % 1000 == 0 or i == len(tareas):
                el = time.time() - t0
                print(f'{time.strftime("%H:%M")} [{i}/{len(tareas)}] ETA {el/i*(len(tareas)-i)/60:.0f} min', flush=True)
    print('FIN', flush=True)


if __name__ == '__main__':
    main()
