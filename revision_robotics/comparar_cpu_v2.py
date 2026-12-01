"""Comprueba que cpu_v2.csv (exacto_v2, protocolo único) reproduce las longitudes de rep 0 de las campañas (exacto v1).
Uso: python3 comparar_cpu_v2.py [cpu_v2.csv]"""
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
import csv, sys, collections
f = sys.argv[1] if len(sys.argv) > 1 else 'cpu_v2.csv'
REF = {}
for r in csv.DictReader(open('pruebas_v2_long_exacto.csv')):
    if r['rep'] not in ('0', ''): continue
    m = r['method']; k = None
    if m in ('A*', 'A*+LOS'): k = ('det', m)
    elif m == 'A*+descenso': k = ('lat', 'PR')
    elif m.startswith('BIO@A*:'): k = ('lat', m.split(':')[1])
    elif m == 'BIO_SOLO:DE/best/1': k = ('solo', 'DE/best/1')
    if k and r['length']: REF[(r['map'], r['query'], *k)] = float(r['length'])
for r in csv.DictReader(open('theta_220_exacto.csv')):
    if r['metodo'] == 'Theta*': REF[(r['map'], r['query'], 'det', 'Theta*')] = float(r['length'])
for r in csv.DictReader(open('circular_campana_exacto.csv')):
    if r['rep'] == '0': REF[(r['map'], r['query'], 'cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])] = float(r['L_podada'])
for r in csv.DictReader(open('semilla_los_lateral_exacto.csv')):
    if r['rep'] == '0': REF[(r['map'], r['query'], 'lat_los', 'PR' if r['family'] == 'LOS+descenso' else r['optimizer'])] = float(r['length'])
for r in csv.DictReader(open('circular_semilla_los_exacto.csv')):
    if r['rep'] == '0' and r['exp'] == 'semilla_los': REF[(r['map'], r['query'], 'cir_los', 'PR' if r['metodo'] == 'descenso' else r['metodo'])] = float(r['L_podada'])
import os
if os.path.exists('controles_r1.csv'):
    for r in csv.DictReader(open('controles_r1.csv')):
        if r['rep'] == '0' and r['metodo'] == 'ACOc' and r['esquema'] in ('lat', 'cir'): REF[(r['map'], r['query'], r['esquema'], 'ACOc')] = float(r['length'])
n = ok = 0; mal = collections.Counter(); ej = []
for r in csv.DictReader(open(f)):
    k = (r['map'], r['query'], r['esquema'], r['metodo'])
    if k not in REF: mal['sin referencia'] += 1; ej.append(k); continue
    n += 1
    if abs(float(r['length']) - REF[k]) <= 1e-4: ok += 1
    else: mal[(r['esquema'], r['metodo'])] += 1; ej.append((k, r['length'], REF[k]))
print(f'{ok}/{n} longitudes idénticas (|d| <= 1e-4)'); print(dict(mal)); print(ej[:10])
