"""Revisión 1: convierte la CPU secuencial con test exacto (220 consultas) al formato de coste_secuencial.csv y
coste_secuencial_v9.csv que leen los scripts de figuras, usando como clave 'mapa|consulta' en la columna map.
- circular: cpu_220_exacto ya incluye A* y la semilla; aquí se resta el A* de la misma consulta porque los scripts
  de figuras lo vuelven a sumar.
- Theta*: se reescala a la pasada de A*+LOS de E7 (cpu_Theta* x LOS_E7 / LOS_misma_pasada), de modo que su cociente
  frente a A*+LOS es el medido en la misma pasada que Theta*.
- standalone DE/best/1: de cpu_extra_220_exacto.csv si existe."""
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
import csv, collections, os
RR = ROOT + '/revision_robotics/'; OUT = ROOT + '/paper_via/revision_r1/datos/'
os.makedirs(OUT, exist_ok=True)
E7 = list(csv.DictReader(open(RR + 'cpu_220_exacto.csv')))
c = collections.defaultdict(dict)
for r in E7: c[(r['esquema'], r['metodo'])][(r['map'], r['query'])] = float(r['cpu_s'])
lat = []
for (e, m), d in c.items():
    if e == 'cir': continue
    name = m if e == 'det' else ('A*+descenso' if m == 'descenso' else f'BIO@A*:{m}')
    for (mp, q), v in d.items(): lat.append(dict(map=f'{mp}|{q}', metodo=name, cpu_s=v))
TH = RR + 'theta_220_exacto.csv'
if os.path.exists(TH):
    rows = list(csv.DictReader(open(TH))); los_pass = {(r['map'], r['query']): float(r['cpu_s']) for r in rows if r['metodo'] == 'A*+LOS'}
    for r in rows:
        if r['metodo'] == 'Theta*':
            q = (r['map'], r['query'])
            lat.append(dict(map=f'{q[0]}|{q[1]}', metodo='Theta*', cpu_s=float(r['cpu_s']) * c[('det', 'A*+LOS')][q] / los_pass[q]))
EX = RR + 'cpu_extra_220_exacto.csv'
if os.path.exists(EX):
    for r in csv.DictReader(open(EX)):
        if r['esquema'] == 'solo': lat.append(dict(map=f"{r['map']}|{r['query']}", metodo='BIO_SOLO:DE/best/1', cpu_s=float(r['cpu_s'])))
with open(OUT + 'coste_secuencial_r1.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['map', 'metodo', 'cpu_s']); w.writeheader(); w.writerows(lat)
cir = []
for (e, m), d in c.items():
    if e != 'cir': continue
    for (mp, q), v in d.items():
        cir.append(dict(map=f'{mp}|{q}', metodo=m, cpu_s=v - c[('det', 'A*')][(mp, q)], nfe=''))
with open(OUT + 'coste_secuencial_v9_r1.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['map', 'metodo', 'cpu_s', 'nfe']); w.writeheader(); w.writerows(cir)
# Protocolo único (medir_cpu_v2.py): si está completo, sustituye a todo lo anterior (circular: también se resta el A*
# de la misma consulta, porque los scripts de figuras lo vuelven a sumar).
# cpu_v1.csv (medir_cpu_v1.py: mismo protocolo con la comprobación exacta v1 de las campañas) tiene prioridad si está completo
CPU2 = RR + ('cpu_v1.csv' if os.path.exists(RR + 'cpu_v1.csv') and sum(1 for _ in open(RR + 'cpu_v1.csv')) == 220 * 34 + 1 else 'cpu_v2.csv')
if os.path.exists(CPU2) and len(list(csv.DictReader(open(CPU2)))) == 220 * 34:
    c2 = collections.defaultdict(dict)
    for r in csv.DictReader(open(CPU2)): c2[(r['esquema'], r['metodo'])][(r['map'], r['query'])] = float(r['cpu_s'])
    for e in ('lat', 'cir'):         # ACO-R canónico (ACOc) como ACO-R del manuscrito; el de sigma escalar se descarta aquí
        c2.pop((e, 'ACO')); c2[(e, 'ACO')] = c2.pop((e, 'ACOc'))
    NOM = {('det', 'A*'): 'A*', ('det', 'A*+LOS'): 'A*+LOS', ('det', 'Theta*'): 'Theta*', ('lat', 'PR'): 'A*+descenso',
           ('solo', 'DE/best/1'): 'BIO_SOLO:DE/best/1'}
    lat = [dict(map=f'{mp}|{q}', metodo=NOM.get((e, m), f'BIO@A*:{m}'), cpu_s=v)
           for (e, m), d in c2.items() if e in ('det', 'lat', 'solo') for (mp, q), v in d.items()]
    cir = [dict(map=f'{mp}|{q}', metodo='descenso' if m == 'PR' else m, cpu_s=v - c2[('det', 'A*')][(mp, q)], nfe='')
           for (e, m), d in c2.items() if e == 'cir' for (mp, q), v in d.items()]
    print(os.path.basename(CPU2), '(protocolo único)')
with open(OUT + 'coste_secuencial_r1.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['map', 'metodo', 'cpu_s']); w.writeheader(); w.writerows(lat)
with open(OUT + 'coste_secuencial_v9_r1.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['map', 'metodo', 'cpu_s', 'nfe']); w.writeheader(); w.writerows(cir)
print(len(lat), len(cir), os.path.exists(TH), os.path.exists(EX))
