#!/usr/bin/env python3
"""Revisión Robotics (R1-3, R2-3): CPU en UN proceso, secuencial, en las 220 consultas (no solo las 22 q0).
Lateral: A*, A*+LOS, A*+descenso y los 9 BIO@A* (incluye A*, vía y semilla, como medir_coste.py).
Circular: descenso y los 9 bio, ahora CON la construcción de la semilla (C.preparar) y el A* dentro del
cronómetro, sin la corrección aproximada del 2 %.
Una corrida por método y consulta (rep 0, misma semilla que la campaña); la incertidumbre se da con IC por
bootstrap de consultas. Correr con la máquina SIN otra carga y fijado a un núcleo:
    taskset -c 2 python3 medir_cpu_220.py [--exacto]
Retoma donde quedó. Salida: cpu_220[_exacto].csv"""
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
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v9_circulo', ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
import movingai, planners
import circulo as C, opt9
BIO = ['PSO', 'DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'GWO', 'ACO', 'GA', 'WOA', 'SSA']

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--exacto', action='store_true'); a = ap.parse_args()
    if a.exacto:
        import path_planning_sim.algorithms_v8, exacto; exacto.activar(C)
    import path_planning_sim.algorithms_v8 as v8, path_planning_sim.algorithms_v5 as v5
    OUT = f'{HERE}/cpu_220{"_exacto" if a.exacto else ""}.csv'
    qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
    hechos = {(r['map'], int(r['query'])) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
    nuevo = not os.path.exists(OUT); fh = open(OUT, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=['map', 'query', 'esquema', 'metodo', 'cpu_s', 'length', 'exacto'])
    if nuevo: w.writeheader()
    for i, qd in enumerate(qs):
        if (qd['map'], qd['q']) in hechos: continue
        planners.configure(movingai.load_map(qd['map_path']), ROOT + '/ros2_ws/src/path_planning_sim', allow_reconfigure=True)
        v8.bind_map(); v8.VIA_K_MAX = 1024
        s = np.array([qd['start_col'] + .5, qd['start_row'] + .5]); g = np.array([qd['goal_col'] + .5, qd['goal_row'] + .5])
        filas = []
        def medir(esq, nom, fn):
            c = time.process_time(); P = fn(); t = time.process_time() - c
            filas.append(dict(map=qd['map'], query=qd['q'], esquema=esq, metodo=nom, cpu_s=round(t, 4),
                              length=round(float(v8.path_length(np.asarray(P, float))), 4), exacto=int(a.exacto)))
        medir('det', 'A*', lambda: v8.run_astar(s, g)[0])
        medir('det', 'A*+LOS', lambda: v8.run_astar_los(s, g)[0])
        def desc():
            via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0); return v8.via_descent(via, s, g, v8.k_for_via(via))[0]
        medir('lat', 'descenso', desc)
        for opt in BIO:
            def bio(opt=opt):
                np.random.seed(zlib.adler32(f"{qd['map']}|{qd['q']}|BIO@A*|{opt}|0".encode()) & 0xffffffff)
                via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0); n = v8.k_for_via(via)
                cls, kw, _, _ = v8.ALGO_CONFIG_V8[BIO.index(opt)]
                o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
                for gen in range(1, v8.MAX_GEN + 1): o.step(gen)
                return o.get_path()
            medir('lat', opt, bio)
        for m in list(opt9.OPT9) + ['descenso']:
            def cir(m=m):
                geo, s_, g_, cen = C.preparar(qd)           # A* + vía + semilla DENTRO del cronómetro
                pb = C.Problema(geo, s_, g_, cen, 6.0)
                if m == 'descenso': U, _ = C.descenso(pb)
                else:
                    opt9.G = 150; rng = np.random.default_rng(zlib.adler32(f'{qd["map"]}|{qd["q"]}|{m}|0'.encode()))
                    U = opt9.OPT9[m](pb, 10 * pb.k, rng)
                return C.poda(geo, pb.decode(U[None])[0])
            medir('cir', m, cir)
        w.writerows(filas); fh.flush()
        print(f'{time.strftime("%H:%M")} {i+1}/220 {qd["map"]} q{qd["q"]}', flush=True)
    print('FIN', flush=True)

if __name__ == '__main__':
    main()
