#!/usr/bin/env python3
"""Revisión Robotics: ACO-R canónico (sigma por componente, Socha y Dorigo 2008) como ACO-R del manuscrito revisado.
Repite, con la comprobación EXACTA y las MISMAS semillas y flujos de cada campaña, las corridas de ACO-R de:
  lat     : pruebas_v2.run_one BIO@A*   -> filas con el formato de pruebas_v2_long_exacto.csv
  solo    : pruebas_v2.run_one BIO_SOLO -> idem
  cir     : circular_revision.tarea campana     -> formato de circular_campana_exacto.csv
  lat_los : semilla_los_lateral.run_one BIO@LOS -> formato de semilla_los_lateral_exacto.csv
  cir_los : circular_revision.tarea semilla_los -> formato de circular_semilla_los_exacto.csv
El paso canónico se activa con controles_r1.activar() (no se modifican algorithms_v5/v8 ni opt9). Las longitudes deben
coincidir con controles_r1.csv (fusionar_acoc.py lo comprueba). Filas completas (geometría, vértices, tiempos) para que
todas las tablas y figuras se regeneren sin columnas vacías.
Uso: python3 aco_canonico_campanas.py [--procs 15]  -> acoc_<esquema>.csv (retoma)"""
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
import argparse, csv, os, sys, time
import multiprocessing as mp
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import controles_r1 as CT
QS = CT.QS
ESQ = ('lat', 'solo', 'cir', 'lat_los', 'cir_los')


def tarea(t):
    esq, qi, rep = t; CT.activar(); A = CT._ACT; q = QS[qi]
    if esq in ('lat', 'solo'):
        if q['map'] not in A['P2'].DT_CACHE:          # holgura: igual que pruebas_v2.main (DT_CACHE[m] = chamfer_dt(~grid))
            import movingai; A['P2'].DT_CACHE[q['map']] = A['P2'].chamfer_dt(~movingai.load_map(q['map_path']))
        r = A['P2'].run_one((q['map'], q['q'], 'BIO@A*' if esq == 'lat' else 'BIO_SOLO', 'ACO', rep))
    elif esq == 'lat_los':
        r = A['SL'].run_one((q['map'], q['q'], 'BIO@LOS', 'ACO', rep))
    else:
        r = A['CR'].tarea(('campana' if esq == 'cir' else 'semilla_los', qi, 'ACO', rep))[0]
        r['exacto'] = 1          # la comprobación exacta está activa (controles_r1.activar), aunque CR.ARGS diga lo contrario
    return esq, r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=os.cpu_count() - 1); a = ap.parse_args()
    hechos = set()
    for e in ESQ:
        f = f'{HERE}/acoc_{e}.csv'
        if os.path.exists(f):
            for r in csv.DictReader(open(f)): hechos.add((e, r['map'], str(r['query']), str(r['rep'])))
    T = [(e, qi, r) for e in ESQ for qi in range(len(QS)) for r in range(3)
         if (e, QS[qi]['map'], str(QS[qi]['q']), str(r)) not in hechos]
    T.sort(key=lambda t: (t[0] not in ('cir', 'cir_los'), -QS[t[1]]['rows'] * QS[t[1]]['cols']))
    print(f'{len(T)} corridas pendientes', flush=True)
    fh, W = {}, {}; t0 = time.time()
    with mp.get_context('fork').Pool(a.procs, maxtasksperchild=100) as pool:
        for i, (e, row) in enumerate(pool.imap_unordered(tarea, T, chunksize=1), 1):
            if e not in W:
                f = f'{HERE}/acoc_{e}.csv'; nuevo = not os.path.exists(f)
                fh[e] = open(f, 'a', newline=''); W[e] = csv.DictWriter(fh[e], fieldnames=list(row))
                if nuevo: W[e].writeheader()
            W[e].writerow(row); fh[e].flush()
            if i % 200 == 0 or i == len(T):
                el = time.time() - t0; print(f'{time.strftime("%H:%M")} [{i}/{len(T)}] ETA {el/i*(len(T)-i)/60:.0f} min', flush=True)
    print('FIN', flush=True)


if __name__ == '__main__':
    main()
