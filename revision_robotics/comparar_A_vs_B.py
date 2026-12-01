#!/usr/bin/env python3
"""Revisión Robotics: comparación A (muestreo, lo anterior) vs B (comprobación exacta, lo nuevo).
Sigue PROTOCOLO_TEST_EXACTO.md. Solo lee CSV; no corre optimizadores. Un experimento sin su CSV B se marca 'pendiente'.

Por experimento (E1–E6) y método:
  - corridas emparejadas (mismo mapa, consulta, método, rep): ΔL = L_B/L_A − 1 (mediana, media, máx |Δ|),
    cambios de factibilidad (1→0, 0→1);
  - brecha frente a A*+LOS de su propia versión (A con LOS_A, B con LOS_B; nunca mezcladas):
    mediana por consulta de las reps factibles, luego mediana y media sobre consultas; % consultas ≤ LOS;
  - ranking de métodos (por brecha mediana) en A y en B; aviso si cambia el signo de la brecha o el puesto.
También: cuánto cambia la propia referencia A*+LOS (y A* y A*+descenso) entre A y B.
Las 3 consultas con artefacto de vértice en la semilla LOS se señalan y se reportan también sin ellas.

Uso: python3 comparar_A_vs_B.py            -> comparacion_A_vs_B.txt / .csv
     python3 comparar_A_vs_B.py --autoprueba  (B := A, y B := A con Δ conocido; comprueba el cálculo)"""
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
import argparse, collections, csv, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
V8A = ROOT + '/via_v8/results/pruebas_v2_long.csv'
V8B = f'{H}/pruebas_v2_long_exacto.csv'
ARTEFACTO = {('Milan_2_512.map', '9'), ('Paris_0_1024.map', '9'), ('lak519d.map', '3')}
TOL = 1e-9


def leer(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else None


def f(x):
    return float(x) if x not in ('', None) else np.nan


# ---------- cargadores: devuelven {(map, q, metodo, rep): (L, factible)} y {(map, q): L_LOS} ----------
def los_de(v8):
    return {(r['map'], r['query']): f(r['length']) for r in v8 if r['method'] == 'A*+LOS'}


def e1(v8):
    return {(r['map'], r['query'], r['method'], r['rep'] or '0'): (f(r['length']), int(r['feasible'] == '1'))
            for r in v8 if r['method'] != 'A*+LOS'}, los_de(v8)


def circ(rows, nivel=None):
    out = {}
    for r in rows:
        if nivel is None and r.get('nivel', '1x') != '1x': continue
        m = r['metodo'] + (f"@{r['nivel']}" if nivel else '')
        out[(r['map'], r['query'], m, r['rep'])] = (f(r['L_podada']), int(r['factible']))
    return out


def los_col(rows, col='L_los'):
    return {(r['map'], r['query']): f(r[col]) for r in rows if r.get(col) not in ('', None)}


def e3(rows):
    return {(r['map'], r['query'], f"{r['family']}:{r['optimizer']}", r['rep']): (f(r['length']), int(r['feasible']))
            for r in rows}


def e5(rows):
    return {(r['map'], r['query'], f"{r['optimizer']}@{int(r['gen']):04d}", r['rep']): (f(r['length']), int(r['feasible']))
            for r in rows}


def experimentos():
    """Lista de (id, nombre, carga_A, carga_B); cada carga devuelve (runs, los) o None si falta el CSV."""
    def par(fa, fb, conv, ref):
        def carga(p, v8):
            rows = leer(p)
            if rows is None: return None
            runs = conv(rows)
            if ref == 'col': los = los_col(rows)
            else:
                v = leer(v8)
                if v is None: return None
                los = los_de(v)
            return runs, los
        return (lambda: carga(fa, V8A)), (lambda: carga(fb, V8B))
    E = [('E1', 'Campaña lateral V8 (+standalone)',
          lambda: e1(leer(V8A)), lambda: e1(leer(V8B)) if os.path.exists(V8B) else None)]
    E.append(('E2', 'Campaña circular V9', *par(ROOT + '/via_v9_circulo/resultados_v9_completo.csv',
                                                f'{H}/circular_campana_exacto.csv', circ, 'v8')))
    E.append(('E3', 'Semilla A*+LOS lateral', *par(f'{H}/semilla_los_lateral.csv', f'{H}/semilla_los_lateral_exacto.csv', e3, 'col')))
    E.append(('E4', 'Semilla A*+LOS circular', *par(f'{H}/circular_semilla_los.csv', f'{H}/circular_semilla_los_exacto.csv', circ, 'col')))
    E.append(('E5', 'Presupuesto 10x lateral', *par(f'{H}/presupuesto_10x_lateral.csv', f'{H}/presupuesto_10x_lateral_exacto.csv', e5, 'v8')))
    E.append(('E6', 'Presupuesto 10x circular', *par(f'{H}/circular_presupuesto.csv', f'{H}/circular_presupuesto_exacto.csv',
                                                    lambda r: circ(r, nivel=True), 'v8')))
    return E


# ---------- cálculo ----------
def brecha(runs, los, metodo, excl=()):
    """Mediana por consulta (reps factibles) de L/LOS − 1, en %. Devuelve {(map,q): valor}."""
    por_q = collections.defaultdict(list)
    for (m, q, met, rep), (L, fe) in runs.items():
        if met != metodo or (m, q) in excl or not fe or np.isnan(L) or (m, q) not in los: continue
        por_q[(m, q)].append(100 * (L / los[(m, q)] - 1))
    return {k: float(np.median(v)) for k, v in por_q.items()}


def comparar(A, B, excl=()):
    runsA, losA = A; runsB, losB = B
    metodos = sorted({k[2] for k in runsA})
    filas = []
    for met in metodos:
        claves = [k for k in runsA if k[2] == met and k in runsB and (k[0], k[1]) not in excl]
        dL = [100 * (runsB[k][0] / runsA[k][0] - 1) for k in claves
              if runsA[k][1] and runsB[k][1] and runsA[k][0] > 0]
        f10 = sum(runsA[k][1] == 1 and runsB[k][1] == 0 for k in claves)
        f01 = sum(runsA[k][1] == 0 and runsB[k][1] == 1 for k in claves)
        qcomun = {(k[0], k[1]) for k in claves}
        gA = brecha({k: runsA[k] for k in claves}, losA, met, excl)
        gB = brecha({k: runsB[k] for k in claves}, losB, met, excl)
        qq = sorted(set(gA) & set(gB))
        va = np.array([gA[q] for q in qq]); vb = np.array([gB[q] for q in qq])
        filas.append(dict(metodo=met, n_pares=len(claves), n_consultas=len(qcomun),
                          dL_med=np.median(dL) if dL else np.nan, dL_media=np.mean(dL) if dL else np.nan,
                          dL_maxabs=np.max(np.abs(dL)) if dL else np.nan, fact_1a0=f10, fact_0a1=f01,
                          nq_brecha=len(qq),
                          brechaA_med=np.median(va) if len(va) else np.nan, brechaB_med=np.median(vb) if len(vb) else np.nan,
                          brechaA_media=va.mean() if len(va) else np.nan, brechaB_media=vb.mean() if len(vb) else np.nan,
                          pctA_le_los=100 * np.mean(va <= TOL) if len(va) else np.nan,
                          pctB_le_los=100 * np.mean(vb <= TOL) if len(vb) else np.nan))
    for lado in ('A', 'B'):
        orden = sorted([x for x in filas if not np.isnan(x[f'brecha{lado}_med'])], key=lambda x: x[f'brecha{lado}_med'])
        for i, x in enumerate(orden, 1): x[f'rango{lado}'] = i
    for x in filas:
        a, b = x['brechaA_med'], x['brechaB_med']
        avisos = []
        if not (np.isnan(a) or np.isnan(b)) and np.sign(round(a, 3)) != np.sign(round(b, 3)): avisos.append('SIGNO')
        if x.get('rangoA') and x.get('rangoB') and x['rangoA'] != x['rangoB']: avisos.append(f"puesto {x['rangoA']}→{x['rangoB']}")
        if x['fact_1a0'] or x['fact_0a1']: avisos.append('factibilidad')
        x['avisos'] = '; '.join(avisos)
    return filas


def cambio_referencia(losA, losB):
    qq = sorted(set(losA) & set(losB))
    d = np.array([100 * (losB[q] / losA[q] - 1) for q in qq])
    return len(qq), int(np.sum(np.abs(d) > 1e-9)), (np.median(d[np.abs(d) > 1e-9]) if np.any(np.abs(d) > 1e-9) else 0.0), np.max(np.abs(d)) if len(d) else 0.0


COLS = ['metodo', 'n_pares', 'dL_med', 'dL_maxabs', 'fact_1a0', 'fact_0a1', 'nq_brecha',
        'brechaA_med', 'brechaB_med', 'brechaA_media', 'brechaB_media', 'pctA_le_los', 'pctB_le_los', 'rangoA', 'rangoB', 'avisos']


def tabla(filas, out):
    out.append(f"  {'método':30}{'pares':>6}{'ΔL med%':>9}{'|ΔL|máx%':>9}{'1→0':>5}{'0→1':>5}{'nq':>5}"
               f"{'brA med%':>9}{'brB med%':>9}{'brA med̄%':>9}{'brB med̄%':>9}{'%q≤LOS A':>9}{'%q≤LOS B':>9}{'rA':>4}{'rB':>4}  avisos")
    for x in filas:
        g = lambda k, fmt='{:+9.3f}': fmt.format(x[k]) if not (isinstance(x[k], float) and np.isnan(x[k])) else f"{'—':>9}"
        out.append(f"  {x['metodo'][:30]:30}{x['n_pares']:6d}{g('dL_med')}{g('dL_maxabs', '{:9.3f}')}{x['fact_1a0']:5d}{x['fact_0a1']:5d}"
                   f"{x['nq_brecha']:5d}{g('brechaA_med')}{g('brechaB_med')}{g('brechaA_media')}{g('brechaB_media')}"
                   f"{g('pctA_le_los', '{:9.1f}')}{g('pctB_le_los', '{:9.1f}')}{x.get('rangoA', 0):4d}{x.get('rangoB', 0):4d}  {x['avisos']}")


def informe(E):
    out = ['Comparación A (muestreo 0,2 celdas, lo enviado) vs B (comprobación exacta). Ver PROTOCOLO_TEST_EXACTO.md.',
           'ΔL: B frente a A por corrida emparejada (solo pares factibles en ambas). br = brecha frente al A*+LOS de su',
           'propia versión, mediana de reps factibles por consulta; "med" = mediana y "med̄" = media sobre consultas.',
           f'Consultas con artefacto de vértice en la semilla LOS: {sorted(ARTEFACTO)}.', '']
    csv_rows = []
    for eid, nombre, cA, cB in E:
        A = cA(); B = cB()
        out.append(f'=== {eid} {nombre}')
        if A is None or not A[0]: out.append('  A pendiente (sin CSV)\n'); continue
        if B is None or not B[0]: out.append(f'  B pendiente (sin CSV); A tiene {len(A[0])} corridas\n'); continue
        nq, ncambia, dmed, dmax = cambio_referencia(A[1], B[1])
        out.append(f'  Referencia A*+LOS: cambia en {ncambia}/{nq} consultas (mediana de los cambios {dmed:+.4f} %, máx |Δ| {dmax:.4f} %)')
        cub = len(set(A[0]) & set(B[0]))
        out.append(f'  Cobertura: A {len(A[0])} corridas, B {len(B[0])}, emparejadas {cub}' + ('' if cub == len(A[0]) else '  (B INCOMPLETO)'))
        for etiqueta, excl in (('todas las consultas', ()), ('sin las 3 consultas con artefacto', ARTEFACTO)):
            filas = comparar(A, B, excl)
            out.append(f'  -- {etiqueta}'); tabla(filas, out)
            for x in filas: csv_rows.append(dict(exp=eid, subconjunto=etiqueta, **{k: x.get(k, '') for k in COLS}))
        out.append('')
    return out, csv_rows


def autoprueba():
    """1) B := A → todo ΔL = 0, sin avisos. 2) B := A con L×1,01 en un método → ΔL = +1 %, brecha B sube ~1 punto."""
    v8 = leer(V8A); A = e1(v8); ok = True
    F = comparar(A, A)
    ok &= all(abs(x['dL_med']) < 1e-12 and not x['avisos'] for x in F if not np.isnan(x['dL_med']))
    print('[1] B = A: ΔL nulo y sin avisos en todos los métodos:', ok)
    runsB = {k: ((v[0] * 1.01, v[1]) if k[2] == 'BIO@A*:PSO' else v) for k, v in A[0].items()}
    F = {x['metodo']: x for x in comparar(A, (runsB, A[1]))}
    p = F['BIO@A*:PSO']
    ok2 = abs(p['dL_med'] - 1.0) < 1e-9 and abs((p['brechaB_media'] - p['brechaA_media']) - (1.01 * (100 + p['brechaA_media']) - 100 - p['brechaA_media'])) < 0.05
    ok2 &= all(abs(F[m]['dL_med']) < 1e-12 for m in F if m != 'BIO@A*:PSO' and not np.isnan(F[m]['dL_med']))
    print(f"[2] PSO ×1,01: ΔL med {p['dL_med']:+.4f} %, brecha {p['brechaA_med']:+.3f} → {p['brechaB_med']:+.3f} %; resto intacto:", ok2)
    # 3) referencia propia: si LOS_B = LOS_A×1,01 y las rutas no cambian, la brecha B baja ~1 punto
    losB = {q: v * 1.01 for q, v in A[1].items()}
    F = {x['metodo']: x for x in comparar(A, (A[0], losB))}
    p = F['BIO@A*:PSO']; ok3 = p['brechaB_med'] < p['brechaA_med'] - 0.9 and abs(p['dL_med']) < 1e-12
    print(f"[3] LOS_B ×1,01: brecha PSO {p['brechaA_med']:+.3f} → {p['brechaB_med']:+.3f} % (usa la referencia de B):", ok3)
    print('AUTOPRUEBA', 'OK' if ok and ok2 and ok3 else 'FALLA')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--autoprueba', action='store_true'); a = ap.parse_args()
    if a.autoprueba: autoprueba(); sys.exit()
    out, rows = informe(experimentos())
    open(f'{H}/comparacion_A_vs_B.txt', 'w').write('\n'.join(out) + '\n')
    with open(f'{H}/comparacion_A_vs_B.csv', 'w', newline='') as fh:
        if rows:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('\n'.join(out))
