#!/usr/bin/env python3
"""Revisión Robotics: CPU secuencial (un proceso, un núcleo, máquina libre) con la comprobación EXACTA, en las 220
consultas, de lo que E7 no midió: standalone DE/best/1, y la semilla A*+LOS (descenso, DE/best/1, DE/curr-to-best/1 y PSO)
en los esquemas lateral y circular. Rep 0, misma semilla que las campañas. El cronómetro (time.process_time) envuelve la
corrida completa: A*, A*+LOS, construcción de la vía/semilla, optimización y, en el circular, la poda.
Uso: taskset -c 2 python3 cpu_extra_220.py  -> cpu_extra_220_exacto.csv (retoma por consulta)"""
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
import argparse, csv, json, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v8', ROOT + '/via_v9_circulo', ROOT + '/benchmark', ROOT + '/ros2_ws/src/path_planning_sim']
import movingai
import pruebas_v2 as P2, semilla_los_lateral as SL, circular_revision as CR, circulo as C
import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6, path_planning_sim.algorithms_v8
import exacto; exacto.activar(C)
SL.EXACTO = False                   # ya activado arriba (evita reactivar en cada corrida)
CR.ARGS = argparse.Namespace(exacto=False)
OUT = f'{HERE}/cpu_extra_220_exacto.csv'
qs = json.load(open(ROOT + '/via_v8/results/consultas_22mapas.json'))
PRUEBA = os.environ.get('PRUEBA')
if PRUEBA: OUT = PRUEBA
P2.Q = {(x['map'], x['q']): x for x in qs}; SL.Q = P2.Q
hechos = {(r['map'], r['query']) for r in csv.DictReader(open(OUT))} if os.path.exists(OUT) else set()
nuevo = not os.path.exists(OUT); fh = open(OUT, 'a', newline='')
w = csv.DictWriter(fh, fieldnames=['map', 'query', 'esquema', 'metodo', 'cpu_s', 'length', 'feasible']); 
if nuevo: w.writeheader()
for i, q in enumerate(qs):
    m, qq = q['map'], q['q']
    if (m, str(qq)) in hechos: continue
    if PRUEBA and not (m == 'lgt101d.map' and qq == 0): continue
    filas = []
    tc = time.process_time(); r = P2.run_one((m, qq, 'BIO_SOLO', 'DE/best/1', 0)); c = time.process_time() - tc
    filas.append(dict(esquema='solo', metodo='DE/best/1', cpu_s=c, length=r['length'], feasible=r['feasible']))
    for fam, opt, nom in (('LOS+descenso', '-', 'PR'), ('BIO@LOS', 'DE/best/1', 'DE/best/1'), ('BIO@LOS', 'DE/curr-to-best', 'DE/curr-to-best'), ('BIO@LOS', 'PSO', 'PSO')):
        tc = time.process_time(); r = SL.run_one((m, qq, fam, opt, 0)); c = time.process_time() - tc
        filas.append(dict(esquema='lat_los', metodo=nom, cpu_s=c, length=r['length'], feasible=r['feasible']))
    for met in ('descenso', 'DE/best/1', 'DE/curr-to-best', 'PSO'):
        tc = time.process_time(); r = CR.tarea(('semilla_los', i, met, 0))[0]; c = time.process_time() - tc
        filas.append(dict(esquema='cir_los', metodo='PR' if met == 'descenso' else met, cpu_s=c, length=r['L_podada'], feasible=r['factible']))
    for f in filas: w.writerow(dict(map=m, query=qq, **{k: (round(v, 5) if k == 'cpu_s' else v) for k, v in f.items()}))
    fh.flush(); print(f'{time.strftime("%H:%M")} {i+1}/220 {m} q{qq}', flush=True)
print('FIN')
