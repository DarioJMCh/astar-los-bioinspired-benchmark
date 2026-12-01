#!/usr/bin/env python3
"""Revisión Robotics (R2-5): repite la campaña lateral + standalone de via_v8/pruebas_v2.py (220 consultas,
3 reps, 12 540 corridas) con la comprobación EXACTA de colisiones (exacto.py) en A*+LOS, descenso, coste
lateral y coste standalone. Mismas semillas que la campaña original. No modifica via_v8: importa
pruebas_v2 como módulo y solo redirige la salida a revision_robotics/pruebas_v2_long_exacto.csv.
Uso: python3 rehacer_v8_exacto.py [--reps 3]   (--prueba: 2 corridas de cada familia en lgt101d q0)"""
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
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, ROOT + '/via_v8']
import pruebas_v2 as P2
import path_planning_sim.algorithms_v5, path_planning_sim.algorithms_v6, path_planning_sim.algorithms_v8
import exacto
exacto.activar()                    # antes del fork: los procesos hijos heredan los reemplazos
P2.OUT_LONG = os.path.join(HERE, 'pruebas_v2_long_exacto.csv')
if __name__ == '__main__':
    if '--prueba' in sys.argv:
        import json, movingai, numpy as np
        qs = json.load(open(P2.QUERIES_JSON)); P2.Q = {(x['map'], x['q']): x for x in qs}
        P2.DT_CACHE['lgt101d.map'] = P2.chamfer_dt(~movingai.load_map(P2.Q[('lgt101d.map', 0)]['map_path']))
        for t in [('lgt101d.map', 0, f, None, 0) for f in P2.DET_FAMS] + [('lgt101d.map', 0, f, 'DE/best/1', 0) for f in P2.BIO_FAMS]:
            c = time.time(); r = P2.run_one(t)
            print(t[2], t[3], 'L=%.4f' % r['length'] if r['length'] != '' else r['error'], 'fact', r['feasible'], f'{time.time()-c:.1f}s')
        sys.exit()
    P2.main()
