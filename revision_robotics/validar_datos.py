#!/usr/bin/env python3
"""Valida la integridad de los CSV por corrida del artículo revisado (comprobación exacta): número de filas, claves
únicas, las 220 consultas en cada método/configuración con repeticiones uniformes, longitudes finitas,
factibilidad donde debe ser total, código de salida de los procesos auxiliares y, si existen cpu_v1.csv (exactas, la del artículo) y cpu_v2.csv, que la medición de CPU reproduce las longitudes de las campañas.
Uso: python3 revision_robotics/validar_datos.py   (código de salida 1 si algo falla)"""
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
import csv, collections, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
rd = lambda f: list(csv.DictReader(open(os.path.join(HERE, f))))
ESPERADO = [  # archivo, filtro, clave, filas esperadas
    ('pruebas_v2_long_exacto.csv', lambda r: True, ('map', 'query', 'method', 'rep'), 12540),
    ('circular_campana_exacto.csv', lambda r: True, ('map', 'query', 'metodo', 'rep'), 6160),
    ('circular_semilla_los_exacto.csv', lambda r: True, ('exp', 'map', 'query', 'metodo', 'rep'), 6160),
    ('semilla_los_lateral_exacto.csv', lambda r: True, ('map', 'query', 'family', 'optimizer', 'rep'), 6160),
    ('circular_presupuesto_exacto.csv', lambda r: True, ('map', 'query', 'metodo', 'rep', 'nivel'), 7920),
    ('presupuesto_10x_lateral_exacto.csv', lambda r: True, ('map', 'query', 'optimizer', 'rep', 'gen'), 39600),
    ('complementos_exacto.csv', lambda r: True, ('map', 'query'), 220),
    ('theta_220_exacto.csv', lambda r: True, ('map', 'query', 'metodo'), 440),
    ('sensibilidad_exacto.csv', lambda r: True, ('esquema', 'barrido', 'config', 'metodo', 'map', 'query', 'rep'), 11000),
    ('controles_r1.csv', lambda r: True, ('esquema', 'metodo', 'map', 'query', 'rep'), 5280),
    ('cpu_v2.csv', lambda r: True, ('map', 'query', 'esquema', 'metodo'), 7480),
    ('cpu_v1.csv', lambda r: True, ('map', 'query', 'esquema', 'metodo'), 7480),
    ('semillas_r1.csv', lambda r: True, ('esquema', 'metodo', 'map', 'query', 'rep'), 5280),
    # ACO-R canónico (aco_canonico_campanas.py) y CSV del manuscrito revisado con ese ACO-R (fusionar_acoc.py)
    ('acoc_lat.csv', lambda r: True, ('map', 'query', 'rep'), 660),
    ('acoc_solo.csv', lambda r: True, ('map', 'query', 'rep'), 660),
    ('acoc_cir.csv', lambda r: True, ('map', 'query', 'rep'), 660),
    ('acoc_lat_los.csv', lambda r: True, ('map', 'query', 'rep'), 660),
    ('acoc_cir_los.csv', lambda r: True, ('map', 'query', 'rep'), 660),
    ('pruebas_v2_long_exacto_acoc.csv', lambda r: True, ('map', 'query', 'method', 'rep'), 12540),
    ('circular_campana_exacto_acoc.csv', lambda r: True, ('map', 'query', 'metodo', 'rep'), 6160),
    ('circular_campana_exacto_v9fmt_acoc.csv', lambda r: True, ('map', 'query', 'metodo', 'rep'), 6160),
    ('semilla_los_lateral_exacto_acoc.csv', lambda r: True, ('map', 'query', 'family', 'optimizer', 'rep'), 6160),
    ('circular_semilla_los_exacto_acoc.csv', lambda r: True, ('exp', 'map', 'query', 'metodo', 'rep'), 6160),
]
import json, math
QJ = os.path.join(HERE, '..', 'via_v8', 'results', 'consultas_22mapas.json')
Q220 = {(q['map'], str(q['q'])) for q in json.load(open(QJ))}
assert len(Q220) == 220, len(Q220)
# Cobertura por grupo (método/configuración): cada grupo debe tener EXACTAMENTE las 220 consultas, con el mismo número
# de repeticiones en todas. TODAS: columna de factibilidad que debe valer 1 en todas las filas (A*-initialized).
GRUPO = {  # archivo: (columnas del grupo, columna de longitud, columna de factibilidad, todas factibles)
    'pruebas_v2_long_exacto.csv': (('method',), 'length', 'feasible', lambda r: not r['method'].startswith('BIO_SOLO')),
    'circular_campana_exacto.csv': (('metodo',), 'L_podada', 'factible', lambda r: True),
    'circular_semilla_los_exacto.csv': (('exp', 'metodo'), 'L_podada', 'factible', lambda r: True),
    'semilla_los_lateral_exacto.csv': (('family', 'optimizer'), 'length', 'feasible', lambda r: True),
    'circular_presupuesto_exacto.csv': (('metodo', 'nivel'), 'L_podada', 'factible', lambda r: True),
    'presupuesto_10x_lateral_exacto.csv': (('optimizer', 'gen'), 'length', 'feasible', lambda r: True),
    'complementos_exacto.csv': ((), 'desc_L', 'desc_fact', lambda r: True),
    'theta_220_exacto.csv': (('metodo',), 'length', 'feasible', lambda r: True),
    'sensibilidad_exacto.csv': (('esquema', 'barrido', 'config', 'metodo'), 'length', 'feasible', lambda r: True),
    'controles_r1.csv': (('esquema', 'metodo'), 'length', 'feasible', lambda r: r['esquema'] != 'solo'),
    'cpu_v2.csv': (('esquema', 'metodo'), 'length', 'feasible', lambda r: r['esquema'] != 'solo'),
    'cpu_v1.csv': (('esquema', 'metodo'), 'length', 'feasible', lambda r: r['esquema'] != 'solo'),
    'semillas_r1.csv': (('esquema', 'metodo'), 'length', 'feasible', lambda r: True),
    'acoc_lat.csv': ((), 'length', 'feasible', lambda r: True),
    'acoc_solo.csv': ((), 'length', 'feasible', lambda r: False),
    'acoc_cir.csv': ((), 'L_podada', 'factible', lambda r: True),
    'acoc_lat_los.csv': ((), 'length', 'feasible', lambda r: True),
    'acoc_cir_los.csv': ((), 'L_podada', 'factible', lambda r: True),
}
for f in list(GRUPO):
    if f.endswith('_exacto.csv') and f.replace('.csv', '_acoc.csv') in [e[0] for e in ESPERADO]:
        GRUPO[f.replace('.csv', '_acoc.csv')] = GRUPO[f]
GRUPO['circular_campana_exacto_v9fmt_acoc.csv'] = (('metodo',), 'L_podada', 'factible', lambda r: True)


# presupuesto lateral 10x: 61 soluciones (todas a >= 4x el presupuesto) con un tramo que pasa por un vértice de la rejilla;
# seg_hit de exacto v1 lo marca y inside_len mide penetración 0 (exacto_v2 lo da libre). Se cuentan como infactibles;
# contarlas como factibles no cambia ninguna mediana del artículo.
INFACTIBLES_CONOCIDAS = {'presupuesto_10x_lateral_exacto.csv': 61}


def finito(x):
    try: return math.isfinite(float(x))
    except ValueError: return False


fallos = 0
for f, filt, key, n in ESPERADO:
    if not os.path.exists(os.path.join(HERE, f)):
        print(f'FALLA   {f}: no existe'); fallos += 1; continue
    R = [r for r in rd(f) if filt(r)]; k = collections.Counter(tuple(r[c] for c in key if c in r) for r in R)
    dup = sum(v > 1 for v in k.values()); msg = []
    if len(R) != n: msg.append(f'{len(R)} filas, esperadas {n}')
    if dup: msg.append(f'{dup} claves duplicadas')
    if f in GRUPO:
        gc, lc, fc, todas = GRUPO[f]; G = collections.defaultdict(collections.Counter)
        nf = inf = 0
        for r in R:
            G[tuple(r[c] for c in gc)][(r['map'], str(r['query']))] += 1
            nf += r[fc] == '1' and not finito(r[lc]); inf += todas(r) and r[fc] != '1'
        if nf: msg.append(f'{nf} longitudes no finitas en filas factibles')
        if inf != INFACTIBLES_CONOCIDAS.get(f, 0): msg.append(f'{inf} infactibles donde se esperaban {INFACTIBLES_CONOCIDAS.get(f, 0)}')
        for g, c in G.items():
            if set(c) != Q220: msg.append(f'grupo {g}: {len(set(c) & Q220)}/220 consultas, {len(set(c) - Q220)} ajenas')
            if len(set(c.values())) != 1: msg.append(f'grupo {g}: repeticiones desiguales {sorted(set(c.values()))}')
    fallos += bool(msg)
    print(f"{'FALLA' if msg else 'OK':6s}  {f}: {len(R)} filas, {len(GRUPO.get(f, ((),))[0]) and len(G) if f in GRUPO else '-'} grupos x 220 consultas"
          + ('' if not msg else '  <- ' + '; '.join(msg[:3])))
if os.path.exists(os.path.join(HERE, 'cpu_v2.csv')):
    p = subprocess.run([sys.executable, os.path.join(HERE, 'comparar_cpu_v2.py'), os.path.join(HERE, 'cpu_v2.csv')],
                       cwd=HERE, capture_output=True, text=True); out = p.stdout
    print('cpu_v2 frente a las campañas:', out.splitlines()[0] if out else p.stderr[-300:])
    fallos += p.returncode != 0 or 'sin referencia' in out or not out  # 28 diferencias esperadas: exacto_v2 frente a exacto v1 (ver README)
if os.path.exists(os.path.join(HERE, 'cpu_v1.csv')):  # CPU del artículo: mismo exacto v1 que las campañas -> 7480/7480
    p = subprocess.run([sys.executable, os.path.join(HERE, 'comparar_cpu_v2.py'), os.path.join(HERE, 'cpu_v1.csv')],
                       cwd=HERE, capture_output=True, text=True); out = p.stdout
    print('cpu_v1 frente a las campañas:', out.splitlines()[0] if out else p.stderr[-300:])
    fallos += p.returncode != 0 or not out.startswith('7480/7480')
r = subprocess.run([sys.executable, os.path.join(HERE, 'fusionar_acoc.py')], cwd=HERE, capture_output=True, text=True)
print('ACO-R canónico frente a controles_r1.csv:', r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]); fallos += r.returncode != 0
sys.exit(1 if fallos else 0)
