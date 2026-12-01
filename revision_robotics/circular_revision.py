#!/usr/bin/env python3
"""Revisión Robotics, esquema CIRCULAR (r = 6, NP = 10k), dos experimentos:
  presupuesto : R2-1, DE/best/1, DE/curr-to-best y PSO hasta G = 1500 (10x de 150). En opt9 ni DE ni PSO
                dependen de G, así que el mejor individuo tras g generaciones de una corrida larga es el de una
                corrida con presupuesto g. Se guarda el mejor U en 1x, 2x, 5x y 10x y a cada uno se le aplica la
                misma poda final que en la campaña.
  semilla_los : R1-1/R2-2, los 9 métodos + descenso con los centros tomados de la ruta A*+LOS (misma n que la
                campaña). La élite (rho = 0) reproduce A*+LOS.
  campana     : repetición de la campaña V9 (9 métodos x 3 reps + descenso, G = 150, centros de A*), con las
                MISMAS semillas que via_v9_circulo/campana_v9.py, para comparar corrida a corrida (útil con --exacto).
--exacto activa la comprobación exacta de colisiones (exacto.py). Sin él, se usa el muestreo original.
Base: via_v9_circulo/{circulo,opt9,v9comun}.py, sin modificarlos."""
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
sys.path[:0] = [HERE, ROOT + '/via_v9_circulo']
import circulo as C, opt9
QS = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
R6 = 6.0; CHK = {150: '1x', 300: '2x', 750: '5x', 1500: '10x'}
ARGS = None

class ProblemaChk(C.Problema):
    """Cuenta llamadas a coste (1 = población inicial, luego 1 por generación) y guarda el mejor U en los cortes."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.ncall = 0; self.bestf = np.inf; self.bestU = None; self.snap = {}
    def coste(self, U):
        f = super().coste(U); j = int(np.argmin(f))
        if f[j] < self.bestf: self.bestf = float(f[j]); self.bestU = np.array(U[j], copy=True)
        gen = self.ncall; self.ncall += 1
        if gen in CHK: self.snap[CHK[gen]] = self.bestU.copy()
        return f

def centros_los(q):
    """Como C.preparar, pero los centros son estaciones sobre la ruta A*+LOS (misma n que la campaña)."""
    import path_planning_sim.algorithms_v8 as v8
    geo, s, g, _ = C.preparar(q)
    pa = v8.run_astar(s, g)[0]; n = v8.k_for_via(v8.Via(pa, half_width=3.0))
    plos = np.asarray(v8.run_astar_los(s, g)[0], float); via = v8.Via(plos, half_width=3.0)
    def ok(): return geo.evalua(np.vstack([s, via.decode(via.encode_seed(n).ravel()), g])[None])[1][0] == 0
    if not ok():                       # estación de relleno exactamente en un vértice de la rejilla
        s_arr, d_arr = via.stations_and_seed(n); pts, _ = via.frame_at(s_arr)
        esq = np.array([np.min(np.linalg.norm(plos[1:-1] - p, axis=1)) < 1e-6 for p in pts])
        for delta in (1e-3, 3e-3, 1e-2, 3e-2, 6e-2):
            via._st_cache[n] = (np.where(esq, s_arr, np.clip(s_arr + delta, 0, via.L)), d_arr)
            if ok(): break
    return geo, s, g, np.asarray(via.decode(via.encode_seed(n).ravel())), float(v8.path_length(plos))

def tarea(t):
    exp, qi, metodo, rep = t; q = QS[qi]
    if ARGS.exacto:
        import exacto; exacto.activar(C)
    import path_planning_sim.algorithms_v8 as v8
    if exp == 'semilla_los':
        geo, s, g, cen, L_los = centros_los(q)
    else:
        geo, s, g, cen = C.preparar(q); L_los = ''
    pb = ProblemaChk(geo, s, g, cen, R6); k = pb.k; tc = time.process_time()
    if metodo == 'descenso':
        U, _sw = C.descenso(pb); snaps = {'1x': U}
    else:
        opt9.G = 1500 if exp == 'presupuesto' else 150
        txt = f'{q["map"]}|{q["q"]}|{metodo}|{rep}' + ('' if exp == 'campana' else f'|{exp}')
        rng = np.random.default_rng(zlib.adler32(txt.encode()))
        U = opt9.OPT9[metodo](pb, 10 * k, rng)
        snaps = pb.snap if exp == 'presupuesto' else {'1x': U}
    out = []
    for nivel, Ub in snaps.items():
        P = pb.decode(Ub[None])[0]; P2 = C.poda(geo, P); L2, v2 = geo.evalua(P2[None])
        out.append(dict(exp=exp, map=q['map'], query=q['q'], metodo=metodo, rep=rep, nivel=nivel, k=k,
                        L_los=L_los, L_podada=round(float(L2[0]), 4), factible=int(v2[0] == 0),
                        nodos=len(P2) - 2, exacto=int(ARGS.exacto), cpu_paralelo=round(time.process_time() - tc, 2)))
    return out

def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument('exp', choices=['presupuesto', 'semilla_los', 'campana'])
    ap.add_argument('--exacto', action='store_true'); ap.add_argument('--reps', type=int, default=3)
    ap.add_argument('--prueba', action='store_true')
    ARGS = ap.parse_args()
    if ARGS.exp == 'presupuesto':
        tareas = [('presupuesto', qi, m, r) for qi in range(len(QS)) for m in ('DE/best/1', 'DE/curr-to-best', 'PSO') for r in range(ARGS.reps)]
    elif ARGS.exp == 'campana':
        tareas = [('campana', qi, m, r) for qi in range(len(QS)) for m in opt9.OPT9 for r in range(ARGS.reps)]
        tareas += [('campana', qi, 'descenso', 0) for qi in range(len(QS))]
    else:
        tareas = [('semilla_los', qi, m, r) for qi in range(len(QS)) for m in opt9.OPT9 for r in range(ARGS.reps)]
        tareas += [('semilla_los', qi, 'descenso', 0) for qi in range(len(QS))]
    OUT = f'{HERE}/circular_{ARGS.exp}{"_exacto" if ARGS.exacto else ""}.csv'
    if ARGS.prueba:
        qi = [i for i, q in enumerate(QS) if q['map'] == 'lgt101d.map' and q['q'] == 0][0]
        for t in [x for x in tareas if x[1] == qi][::3 if ARGS.exp == 'semilla_los' else 1][:4]:
            c = time.time(); r = tarea(t); print([(x['metodo'], x['nivel'], x['L_podada'], x['factible'], x['L_los']) for x in r], f'{time.time()-c:.1f}s', flush=True)
        return
    hechos = set()
    if os.path.exists(OUT):
        pass   # 30-nov-2026: se quitó un primer filtro sin el mapa (podía dar por hecha la consulta q de OTRO mapa);
               # queda solo el filtro por (exp, mapa, consulta, método, rep). Los CSV publicados están completos.
    hechos_mq = set()
    if os.path.exists(OUT):
        hechos_mq = {(r['exp'], r['map'], int(r['query']), r['metodo'], int(r['rep'])) for r in csv.DictReader(open(OUT))}
    tareas = [t for t in tareas if (t[0], QS[t[1]]['map'], QS[t[1]]['q'], t[2], t[3]) not in hechos_mq]
    print(f'{len(tareas)} corridas pendientes -> {OUT}', flush=True)
    t0 = time.time(); nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as fh, mp.get_context('fork').Pool(os.cpu_count(), maxtasksperchild=50) as pool:
        w = None
        for i, rows in enumerate(pool.imap_unordered(tarea, tareas, chunksize=1), 1):
            if w is None:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                if nuevo: w.writeheader()
            w.writerows(rows); fh.flush()
            if i % 100 == 0 or i == len(tareas):
                el = time.time() - t0
                print(f'{time.strftime("%H:%M")} [{i}/{len(tareas)}] ETA {el/i*(len(tareas)-i)/60:.0f} min', flush=True)
    print('FIN', flush=True)

if __name__ == '__main__':
    main()
