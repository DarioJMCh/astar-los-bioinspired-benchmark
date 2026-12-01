"""R1-5: suavidad y holgura por método, esquema lateral (V8), con las métricas ya registradas en la campaña.
Mediana por consulta (mediana de 3 reps en estocásticos) y luego mediana sobre las 220 consultas; solo corridas factibles."""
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
import csv, statistics as st, collections
V8=ROOT + '/via_v8/results/pruebas_v2_long.csv'
M=['L_over_los','n_vertices','turn_total_deg','turn_max_deg','curv_rms','clear_min','clear_mean']
d=collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(V8)):
    if r['family']=='BIO_SOLO' or r['feasible'] not in ('1','True'): continue
    for m in M:
        try: d[r['method']][(r['map'],r['query'],m)].append(float(r[m]))
        except ValueError: pass
print(f"{'método':24}"+''.join(f'{m:>15}' for m in M))
for met in sorted(d):
    fila=[]
    for m in M:
        v=[st.median(x) for (a,b,mm),x in d[met].items() if mm==m]
        fila.append(st.median(v) if v else float('nan'))
    print(f'{met:24}'+''.join(f'{x:15.3f}' for x in fila))
