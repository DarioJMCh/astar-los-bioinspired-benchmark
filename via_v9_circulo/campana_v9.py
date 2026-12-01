"""Campaña V9 círculo: 220 consultas x 9 bioinspirados x 3 repeticiones, radio 6, + descenso determinista. Todos los procesadores."""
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
import circulo as C
from opt9 import OPT9
import v9comun as V
QS = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
R6, REPS, OUT = 6.0, 3, 'resultados_v9_completo.csv'
_cache = {}
def prep(q):
    key = (q['map'], q['q'])
    if key not in _cache:
        _cache.clear(); _cache[key] = C.preparar(q)
    return _cache[key]
def tarea(t):
    qi, metodo, rep = t; q = QS[qi]
    geo, s, g, cen = prep(q); t0 = time.time()
    fila, P, curva = V.correr(geo, s, g, cen, R6, metodo, f'{q["map"]}|{q["q"]}|{metodo}|{rep}')
    fila.pop('G', None); fila.pop('nfe', None)
    row = dict(map=q['map'], query=q['q'], metodo=metodo, rep=rep, seg=round(time.time() - t0, 1), **fila)
    return row, (curva if metodo != 'descenso' else None)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'prueba':
        qi = [i for i, q in enumerate(QS) if q['map'] == 'lgt101d.map' and q['q'] == 0][0]
        for m in list(OPT9) + ['descenso']: print(tarea((qi, m, 0)), flush=True)
        sys.exit()
    # coste estimado para ordenar de mayor a menor (equilibra la carga)
    K = {}; LA = {}
    for r in csv.DictReader(open(ROOT + '/via_v8/results/pruebas_v2_long.csv')):
        if r['family'] == 'A*+descenso': K[(r['map'], r['query'])] = int(r['k_stations'])
        if r['family'] == 'A*': LA[(r['map'], r['query'])] = float(r['length'])
    coste = lambda qi: K[(QS[qi]['map'], str(QS[qi]['q']))] * LA[(QS[qi]['map'], str(QS[qi]['q']))]
    tareas = [(qi, m, rep) for qi in range(len(QS)) for m in OPT9 for rep in range(REPS)] + [(qi, 'descenso', 0) for qi in range(len(QS))]
    hechos = set()
    if os.path.exists(OUT): hechos = {(r['map'], int(r['query']), r['metodo'], int(r['rep'])) for r in csv.DictReader(open(OUT))}
    tareas = [t for t in tareas if (QS[t[0]]['map'], QS[t[0]]['q'], t[1], t[2]) not in hechos]
    tareas.sort(key=lambda t: (-coste(t[0]), t[0]))
    cols = ['map', 'query', 'metodo', 'rep', 'k', 'NP', 'L_semilla_DP', 'L_opt', 'factible', 'L_podada', 'nodos_antes', 'nodos_despues', 'seg', 'sweeps']
    nuevo = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f, mp.Pool(os.cpu_count(), maxtasksperchild=50) as p:
        w = csv.DictWriter(f, fieldnames=cols)
        if nuevo: w.writeheader()
        cf = open('curva_v9.csv', 'a', newline=''); cw = csv.writer(cf)
        if os.path.getsize('curva_v9.csv') == 0: cw.writerow(['map', 'query', 'metodo', 'rep', 'gen', 'best'])
        for i, (row, curva) in enumerate(p.imap_unordered(tarea, tareas, chunksize=1), 1):
            w.writerow(row); f.flush()
            if curva:
                cw.writerows([row['map'], row['query'], row['metodo'], row['rep'], gi, round(b, 4)] for gi, b in enumerate(curva)); cf.flush()
            if i % 200 == 0: print(time.strftime('%H:%M:%S'), i, 'de', len(tareas), flush=True)
    print('FIN', flush=True)
