#!/usr/bin/env python3
"""Revisión Robotics: medir_cpu_v2.py con la comprobación exacta v1 (exacto.py), la MISMA de todas las campañas, para que
las longitudes cronometradas coincidan con ellas (auditoría externa, punto 4.1). Todo lo demás es idéntico a medir_cpu_v2.py.
Original de medir_cpu_v2.py: medición de CPU con un protocolo ÚNICO para todos los métodos (auditoría externa, 30-nov-2026).
Sustituye a medir_cpu_220.py + cpu_extra_220.py + el cronómetro de theta_220.py, que no medían exactamente las mismas
operaciones (carga del mapa y A* repetido dentro del cronómetro en el refinamiento de A*+LOS; métricas y activación
del parche dentro del cronómetro del standalone). Protocolo:
  FUERA del cronómetro: carga del mapa, planners.configure, bind_map, Geo(grid) y la activación (una sola vez por
      proceso) de la comprobación exacta (aquí exacto v1). Cálculo de longitud y factibilidad del resultado.
  DENTRO del cronómetro (time.process_time): todo lo que depende de la consulta: A* (una sola vez por método),
      post-proceso LOS (path_shortcut sobre esa misma ruta A*), construcción de la semilla y del dominio, búsqueda
      y poda final. Sin registro de curvas ni escritura en disco.
  Un solo proceso, secuencial; ejecutar fijado a un núcleo de rendimiento: taskset -c 2 python3 medir_cpu_v2.py
  El orden de los 32 métodos rota de una consulta a la siguiente. Semillas: las de rep 0 de cada campaña.
  Incluye también ACO-R con desviación por componente (ACOc, controles_r1.py) en los esquemas lateral y circular.
Uso: taskset -c 2 python3 medir_cpu_v1.py [--prueba]  -> cpu_v1.csv (retoma)"""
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
    os.environ.setdefault(_v, '1')
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = ROOT + '/benchmark'; PKG = ROOT + '/ros2_ws/src/path_planning_sim'
sys.path[:0] = [HERE, ROOT + '/via_v9_circulo', BENCH, PKG]
import movingai, planners
import circulo as C, opt9
import exacto
exacto.activar(C)
import path_planning_sim.algorithms_v5 as v5
import path_planning_sim.algorithms_v8 as v8
QS = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
LAT = ['PSO', 'DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'GWO', 'ACO', 'GA', 'WOA', 'SSA']
OUT = f'{HERE}/cpu_v1.csv'


def ajusta_semilla_los(via, plos, n, viol):
    """Igual que semilla_los_lateral.py / circular_revision.centros_los: desplaza las estaciones de relleno que caen
    exactamente sobre un vértice de la rejilla (forma parte del método y queda dentro del cronómetro)."""
    if viol():
        s_arr, d_arr = via.stations_and_seed(n); pts, _ = via.frame_at(s_arr)
        esq = np.array([np.min(np.linalg.norm(plos[1:-1] - p, axis=1)) < 1e-6 for p in pts])
        for delta in (1e-3, 3e-3, 1e-2, 3e-2, 6e-2):
            via._st_cache[n] = (np.where(esq, s_arr, np.clip(s_arr + delta, 0, via.L)), d_arr)
            if not viol(): break


def metodos(q, s, g, geo):
    M, Q = q['map'], q['q']

    def lat_bio(opt, via, n, seed_txt):
        np.random.seed(zlib.adler32(seed_txt.encode()) & 0xffffffff)
        cls, kw, _n, _c = v8.ALGO_CONFIG_V8[LAT.index(opt)]
        o = cls(start=s, goal=g, color='k', via=via, turning_points=via.encode_seed(n), **kw)
        for gen in range(1, v8.MAX_GEN + 1): o.step(gen)
        return o.get_path()

    def cir_opt(m, pb, seed_txt):
        if m == 'PR': return C.descenso(pb)[0]
        opt9.G = 150; return opt9.OPT9[m](pb, 10 * pb.k, np.random.default_rng(zlib.adler32(seed_txt.encode())))

    def cir_centros(pa):
        via = v8.Via(pa, half_width=3.0); n = v8.k_for_via(via); return np.asarray(via.decode(via.encode_seed(n).ravel()))

    F = {}
    F[('det', 'A*')] = lambda: v8.run_astar(s, g)[0]
    F[('det', 'A*+LOS')] = lambda: v8.path_shortcut(v8.run_astar(s, g)[0])
    F[('det', 'Theta*')] = lambda: planners.run_theta_star(s, g)[0]

    def lat_pr():
        via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0); return v8.via_descent(via, s, g, v8.k_for_via(via))[0]
    F[('lat', 'PR')] = lat_pr
    for opt in LAT:
        def f(opt=opt):
            via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0)
            return lat_bio(opt, via, v8.k_for_via(via), f'{M}|{Q}|BIO@A*|{opt}|0')
        F[('lat', opt)] = f
    for m in list(opt9.OPT9) + ['PR']:
        def f(m=m):
            pb = C.Problema(geo, s, g, cir_centros(v8.run_astar(s, g)[0]), 6.0)
            U = cir_opt(m, pb, f'{M}|{Q}|{m}|0'); return C.poda(geo, pb.decode(U[None])[0])
        F[('cir', m)] = f

    def solo():
        np.random.seed(zlib.adler32(f'{M}|{Q}|BIO_SOLO|DE/best/1|0'.encode()) & 0xffffffff)
        cls, kw, _n, _c = v5.ALGO_CONFIG[LAT.index('DE/best/1')]
        o = cls(**{**kw, 'start': s, 'goal': g, 'color': 'k', 'turning_points': None})
        for gen in range(1, v5.MAX_GEN + 1): o.step(gen)
        return o.get_path()
    F[('solo', 'DE/best/1')] = solo

    def lat_los(opt):
        pa = v8.run_astar(s, g)[0]; n = v8.k_for_via(v8.Via(pa, half_width=3.0))
        plos = np.asarray(v8.path_shortcut(pa), float); via = v8.Via(plos, half_width=3.0)
        ajusta_semilla_los(via, plos, n, lambda: via.seed_violation(n) > 0)
        if opt == 'PR': return v8.via_descent(via, s, g, n)[0]
        return lat_bio(opt, via, n, f'{M}|{Q}|BIO@LOS|{opt}|0')

    def cir_los(m):
        pa = v8.run_astar(s, g)[0]; n = v8.k_for_via(v8.Via(pa, half_width=3.0))
        plos = np.asarray(v8.path_shortcut(pa), float); via = v8.Via(plos, half_width=3.0)
        ajusta_semilla_los(via, plos, n, lambda: geo.evalua(np.vstack([s, via.decode(via.encode_seed(n).ravel()), g])[None])[1][0] != 0)
        pb = C.Problema(geo, s, g, np.asarray(via.decode(via.encode_seed(n).ravel())), 6.0)
        U = cir_opt('PR' if m == 'PR' else m, pb, f'{M}|{Q}|{m}|0|semilla_los'); return C.poda(geo, pb.decode(U[None])[0])
    import controles_r1 as CT                     # ACO-R canónico (mismas semillas que ACO en las campañas)
    def lat_aco_c():
        via = v8.Via(v8.run_astar(s, g)[0], half_width=3.0)
        paso = v8._V5_VIA.ACO.step; v8._V5_VIA.ACO.step = CT.make_step(v8._V5_VIA)
        try: return lat_bio('ACO', via, v8.k_for_via(via), f'{M}|{Q}|BIO@A*|ACO|0')
        finally: v8._V5_VIA.ACO.step = paso
    F[('lat', 'ACOc')] = lat_aco_c
    def cir_aco_c():
        pb = C.Problema(geo, s, g, cir_centros(v8.run_astar(s, g)[0]), 6.0); opt9.G = 150
        U = CT.aco_canon(pb, 10 * pb.k, np.random.default_rng(zlib.adler32(f'{M}|{Q}|ACO|0'.encode())))
        return C.poda(geo, pb.decode(U[None])[0])
    F[('cir', 'ACOc')] = cir_aco_c
    for m in ('PR', 'DE/best/1', 'DE/curr-to-best', 'PSO'):
        F[('lat_los', m)] = lambda m=m: lat_los(m)
        F[('cir_los', m)] = lambda m=m: cir_los(m)
    return F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--prueba', action='store_true'); a = ap.parse_args()
    out = OUT.replace('.csv', '_prueba.csv') if a.prueba else OUT
    hechos = {(r['map'], r['query']) for r in csv.DictReader(open(out))} if os.path.exists(out) else set()
    nuevo = not os.path.exists(out); fh = open(out, 'a', newline='')
    w = csv.DictWriter(fh, fieldnames=['map', 'query', 'orden', 'esquema', 'metodo', 'cpu_s', 'length', 'feasible'])
    if nuevo: w.writeheader()
    print('núcleo(s) permitidos:', sorted(os.sched_getaffinity(0)), flush=True)
    for i, q in enumerate(QS):
        if (q['map'], str(q['q'])) in hechos: continue
        if a.prueba and not (q['map'] == 'lgt101d.map' and q['q'] == 0): continue
        grid = movingai.load_map(q['map_path'])                       # --- fuera del cronómetro
        planners.configure(grid, PKG, allow_reconfigure=True); v8.bind_map(); v8.VIA_K_MAX = 1024
        geo = C.Geo(grid)
        s = np.array([q['start_col'] + .5, q['start_row'] + .5]); g = np.array([q['goal_col'] + .5, q['goal_row'] + .5])
        F = metodos(q, s, g, geo); keys = list(F); r = i % len(keys); keys = keys[r:] + keys[:r]
        filas = []
        for j, key in enumerate(keys):
            c = time.process_time(); P = F[key](); t = time.process_time() - c   # --- dentro del cronómetro
            P = np.asarray(P, float)
            if key[0] in ('cir', 'cir_los'):
                L2, v2 = geo.evalua(P[None]); L, fe = round(float(L2[0]), 4), int(v2[0] == 0)
            else:
                L, fe = float(v8.path_length(P)), int(v8.count_collisions(P) == 0)
            filas.append(dict(map=q['map'], query=q['q'], orden=j, esquema=key[0], metodo=key[1], cpu_s=round(t, 5), length=L, feasible=fe))
        w.writerows(filas); fh.flush()
        print(f'{time.strftime("%H:%M")} {i+1}/{len(QS)} {q["map"]} q{q["q"]}', flush=True)
    print('FIN', flush=True)


if __name__ == '__main__':
    main()
