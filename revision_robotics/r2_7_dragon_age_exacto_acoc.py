"""ACO-R canónico (lee los *_acoc.csv). R2-7 con la comprobación EXACTA (copia de r2_7_dragon_age.py): en las consultas donde el bioinspirado (mediana de 3 reps) es más corto que A*+LOS,
¿la ganancia es de longitud y cómo cambia el número de vértices? Lateral (V8) y circular (V9)."""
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
V8=ROOT + '/revision_robotics/pruebas_v2_long_exacto_acoc.csv'
V9=ROOT + '/revision_robotics/circular_campana_exacto_v9fmt_acoc.csv'
los={}; bio=collections.defaultdict(list)
for r in csv.DictReader(open(V8)):
    k=(r['map'],int(r['query']))
    if r['family']=='A*+LOS': los[k]=(float(r['length']),int(r['n_vertices']))
    elif r['family']=='BIO@A*': bio[(k,r['optimizer'])].append((float(r['length']),int(r['n_vertices'])))
def resumen(nombre, bio):
    gan=collections.defaultdict(list)
    for (k,o),v in bio.items():
        L=st.median(x[0] for x in v); n=st.median(x[1] for x in v)
        Ll,nl=los[k]
        if L<Ll-1e-9: gan[k[0]].append((o,100*(L/Ll-1),n,nl))
    print(f'\n== {nombre}: consultas-método donde el bio es más corto que A*+LOS')
    tot=0
    for m in sorted(gan, key=lambda m:-len(gan[m])):
        g=gan[m]; tot+=len(g)
        dl=st.median(x[1] for x in g); dv=st.median(x[2]-x[3] for x in g)
        print(f'{m:18} casos={len(g):3}  ΔL mediana={dl:+.3f}%  Δvértices mediana={dv:+.1f}  (vért. bio {st.median(x[2] for x in g):.0f} vs LOS {st.median(x[3] for x in g):.0f})')
    print('total',tot)
resumen('LATERAL (V8)', bio)
b9=collections.defaultdict(list)
for r in csv.DictReader(open(V9)):
    if r['metodo']=='descenso' or r['factible'] not in ('1','True'): continue
    b9[((r['map'],int(r['query'])),r['metodo'])].append((float(r['L_podada']),int(r['nodos_despues'])+2))
resumen('CIRCULAR (V9)', b9)
