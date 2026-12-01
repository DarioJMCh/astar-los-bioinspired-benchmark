"""Revisión 1 (robotics-4736773): todas las cifras de Resultados con la comprobación EXACTA de colisiones (B).
Basado en paper_via/stats_resultados_secc5_v2.py (no se modifica). Solo lee CSV; no ejecuta optimizadores.
Fuentes (todas en revision_robotics/): pruebas_v2_long_exacto_acoc.csv (lateral + standalone + deterministas),
circular_campana_exacto_acoc.csv (circular), complementos_exacto.csv (semilla y barridos del descenso circular),
cpu_220_exacto.csv (CPU secuencial, 220 consultas), theta_220_exacto.csv (Theta*), semilla_los_*_exacto.csv
(semilla A*+LOS), presupuesto_10x_lateral_exacto.csv y circular_presupuesto_exacto.csv (escalado de presupuesto),
cpu_extra_220_exacto.csv (CPU secuencial de standalone DE/best/1 y de la semilla A*+LOS), si existe.
ACO-R (30-nov-2026): el manuscrito revisado usa ACO-R canónico (sigma por componente); los *_acoc.csv los construye
revision_robotics/fusionar_acoc.py y en cpu_v2.csv la fila ACOc pasa a ser ACO.
Uso: python3 stats_r1.py salida.json"""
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
import csv, collections, json, os, sys
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

T = ROOT + '/'; RR = T + 'revision_robotics/'
rd = lambda f: list(csv.DictReader(open(RR + f)))
V8 = rd('pruebas_v2_long_exacto_acoc.csv'); V9 = rd('circular_campana_exacto_acoc.csv'); CO = rd('complementos_exacto.csv')
CPU = rd('cpu_220_exacto.csv')
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']
LOS = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
Q = sorted(LOS); TOL = 1e-9
TOL_ABS = 1e-4   # las longitudes circulares se guardan con 4 decimales: diferencias menores son empates
rng = np.random.default_rng(20261129)
SEED = {(r['map'], r['query']): float(r['L_seed']) for r in CO}
KSEED = {(r['map'], r['query']): int(r['k']) for r in CO}

runs = collections.defaultdict(lambda: collections.defaultdict(list))   # runs[key][q] = [(feas, L, n_int, rep)]
for r in V8:
    q = (r['map'], r['query']); m = r['method']
    if m in ('A*', 'A*+LOS'): key = ('det', m)
    elif m == 'A*+descenso': key = ('lat', 'PR')
    else:
        fam, a = m.split(':'); key = ({'BIO_SOLO': 'solo', 'BIO@A*': 'lat'}[fam], a)
    runs[key][q].append((r['feasible'] == '1', float(r['length']) if r['length'] else np.nan, int(r['n_interior']), int(r['rep'] or 0)))
for r in V9:
    q = (r['map'], r['query']); a = 'PR' if r['metodo'] == 'descenso' else r['metodo']
    runs[('cir', a)][q].append((r['factible'] == '1', float(r['L_podada']), int(r['nodos']), int(r['rep'])))
TH = RR + 'theta_220_exacto.csv'
if os.path.exists(TH):
    for r in csv.DictReader(open(TH)):
        if r['metodo'] == 'Theta*':
            runs[('det', 'Theta*')][(r['map'], r['query'])].append((r['feasible'] == '1', float(r['length']), int(r['n_vertices']) - 2, 0))


def med(key, what=1):
    out = {}
    for q in Q:
        xs = [x[what] for x in runs[key][q] if x[0]]
        if xs: out[q] = float(np.median(xs))
    return out


def holm(ps):
    idx = np.argsort(ps); m = len(ps); adj = [0.0] * m; run = 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj


def boot_ci(x, B=5000):
    x = np.asarray(x); return [float(v) for v in np.percentile([np.median(x[rng.integers(len(x), size=len(x))]) for _ in range(B)], [2.5, 97.5])]


def tost(d, m):
    # Dos pruebas unilaterales de Wilcoxon sobre d + m y d - m. Los empates (d = 0) se CONSERVAN: tras sumar o restar
    # el margen dejan de ser cero y son evidencia de equivalencia (corrección del 30-nov-2026; antes se eliminaban).
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    if len(d) == 0: raise ValueError('sin observaciones')
    return float(max(wilcoxon(d + m, alternative='greater').pvalue, wilcoxon(d - m, alternative='less').pvalue))


def comp(A, B, full=False):
    qs = [q for q in A if q in B]
    a = np.array([A[q] for q in qs]); b = np.array([B[q] for q in qs])
    rel = (a - b) / b; tie = np.abs(a - b) <= TOL_ABS; nz = rel[~tie]
    out = dict(n=len(qs), d_rel=float(np.median(rel)) * 100, d_abs=float(np.median(a - b)),
               S=int(((a - b) < -TOL_ABS).sum()), E=int(tie.sum()), L=int(((a - b) > TOL_ABS).sum()),
               p=float(wilcoxon(nz).pvalue) if len(nz) else 1.0)
    if full:
        out.update(ci=boot_ci(100 * rel), tost01=tost(np.where(tie, 0.0, 100 * rel), 0.1), tost05=tost(np.where(tie, 0.0, 100 * rel), 0.5))
    return out


R = {}
LEN = {key: med(key) for key in runs}
RAT = {key: {q: v / LOS[q] for q, v in LEN[key].items()} for key in runs}
WP = {key: med(key, 2) for key in runs}

# --- deterministas y semilla
a = np.array([RAT[('det', 'A*')][q] for q in Q]); s = np.array([SEED[q] / LOS[q] for q in Q])
R['det'] = dict(astar_med=float(np.median(a)), astar_q=[float(np.percentile(a, 25)), float(np.percentile(a, 75))],
                astar_max=float(a.max()), seed_med=float(np.median(s)), seed_q=[float(np.percentile(s, 25)), float(np.percentile(s, 75))],
                seed_max=float(s.max()), seed_min=float(s.min()), k_rng=[min(KSEED.values()), max(KSEED.values())],
                bound_max=max(float(r['bound_r6']) for r in CO),
                wp_astar=float(np.median(list(WP[('det', 'A*')].values()))), wp_los=float(np.median(list(WP[('det', 'A*+LOS')].values()))),
                wp_los_rng=[min(WP[('det', 'A*+LOS')].values()), max(WP[('det', 'A*+LOS')].values())],
                Lcells_los_med=float(np.median(list(LOS.values()))), Lcells_los_rng=[min(LOS.values()), max(LOS.values())])
if ('det', 'Theta*') in runs:
    th = np.array([RAT[('det', 'Theta*')][q] for q in Q])
    R['theta'] = dict(feas=sum(x[0] for v in runs[('det', 'Theta*')].values() for x in v), med=float(np.median(th)),
                      q=[float(np.percentile(th, 25)), float(np.percentile(th, 75))], min=float(th.min()), max=float(th.max()),
                      wp=float(np.median(list(WP[('det', 'Theta*')].values()))), vsLOS=comp(LEN[('det', 'Theta*')], LOS, True))

# --- por configuración (tablas 5-7) + tamaño práctico, TOST y análisis por corrida
for conf in ('solo', 'lat', 'cir'):
    algs = ALG + (['PR'] if conf != 'solo' else [])
    rows, tests = {}, []
    for al in algs:
        key = (conf, al); d = runs[key]
        nr = sum(len(v) for v in d.values()); nf = sum(x[0] for v in d.values() for x in v)
        vals = list(RAT[key].values())
        rngq = [max(x[1] for x in d[q] if x[0]) / LOS[q] - min(x[1] for x in d[q] if x[0]) / LOS[q]
                for q in Q if sum(x[0] for x in d[q]) >= 2]
        row = dict(runs=nr, feas=nf, feas_pct=100 * nf / nr, nq=len(vals), med=float(np.median(vals)),
                   q1=float(np.percentile(vals, 25)), q3=float(np.percentile(vals, 75)),
                   rng=float(np.median(rngq)) * 100 if (rngq and al != 'PR') else None,
                   wp=float(np.median(list(WP[key].values()))), vsLOS=comp(LEN[key], LOS, conf != 'solo'))
        if conf != 'solo':
            allr = [100 * (x[1] / LOS[q] - 1) for q in Q for x in d[q] if x[0]]
            rep0 = {q: x[1] for q in Q for x in d[q] if x[0] and x[3] == 0}
            allabs = [x[1] - LOS[q] for q in Q for x in d[q] if x[0]]
            row['runs_shorter_pct'] = float(100 * np.mean(np.array(allabs) < -TOL_ABS)); row['runs_d_med'] = float(np.median(allr))
            row['rep0_d_med'] = comp(rep0, LOS)['d_rel']
        tests.append((al, 'vsLOS'))
        if conf != 'solo' and al != 'PR':
            row['vsPR'] = comp(LEN[key], LEN[(conf, 'PR')]); tests.append((al, 'vsPR'))
        rows[al] = row
    adj = holm([rows[al][k]['p'] for al, k in tests])
    for (al, k), pa in zip(tests, adj): rows[al][k]['pH'] = pa
    R[conf] = dict(rows=rows, m=len(tests))
    if conf != 'solo':
        R[conf]['gain_seed_med'] = float(np.median([(SEED[q] - LEN[(conf, 'PR')][q]) / LOS[q] * 100 for q in Q]))

fm = collections.defaultdict(lambda: [0, 0])
for al in ALG:
    for q, v in runs[('solo', al)].items():
        fm[(q[0], al)][0] += sum(x[0] for x in v); fm[(q[0], al)][1] += len(v)
R['solo_map_alg'] = {f'{m}|{al}': v for (m, al), v in fm.items()}
qa = [q for q in Q if any(x[0] for al in ALG for x in runs[('solo', al)][q])]; qn = [q for q in Q if q not in qa]
R['solo_q_any'] = len(qa)
R['solo_Llos_feasQ_vs_rest'] = [float(np.median([LOS[q] for q in qa])), float(np.median([LOS[q] for q in qn]))]
R['solo_tot'] = [sum(x[0] for al in ALG for v in runs[('solo', al)].values() for x in v), sum(len(v) for al in ALG for v in runs[('solo', al)].values())]
qc = [q for q in Q if all(any(x[0] for x in runs[('solo', al)][q]) for al in ALG)]
R['solo_common'] = dict(n=len(qc), d={al: float(np.median([100 * (LEN[('solo', al)][q] / LOS[q] - 1) for q in qc])) if qc else None for al in ALG})

# --- comparación global (22 enfoques + Theta* si existe)
METH = [('det', 'A*'), ('det', 'A*+LOS')] + ([('det', 'Theta*')] if ('det', 'Theta*') in runs else []) + \
       [('lat', a) for a in ALG + ['PR']] + [('cir', a) for a in ALG + ['PR']]
M = np.array([[LEN[k][q] for k in METH] for q in Q])
ranks = np.array([rankdata(np.round(row, 4)) for row in M])
best = (np.abs(M - M.min(1, keepdims=True)) <= TOL_ABS)
fr = friedmanchisquare(*[M[:, j] for j in range(M.shape[1])])
R['global'] = dict(methods=['|'.join(k) for k in METH], mean_rank=ranks.mean(0).tolist(), n_best=best.sum(0).tolist(),
                   friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue), df=len(METH) - 1,
                   S=[int((M[:, j] < np.array([LOS[q] for q in Q]) - TOL_ABS).sum()) for j in range(len(METH))],
                   oracle_med=float(np.median(M.min(1) / np.array([LOS[q] for q in Q]))),
                   oracle_shorter=int((M.min(1) < np.array([LOS[q] for q in Q]) - TOL_ABS).sum()))
# sin Theta*, para comparar con lo enviado
j = [i for i, k in enumerate(METH) if k != ('det', 'Theta*')]
M2 = M[:, j]; r2 = np.array([rankdata(np.round(row, 4)) for row in M2]); b2 = (np.abs(M2 - M2.min(1, keepdims=True)) <= TOL_ABS)
R['global_sin_theta'] = dict(mean_rank=r2.mean(0).tolist(), n_best=b2.sum(0).tolist(),
                             friedman_chi2=float(friedmanchisquare(*[M2[:, i] for i in range(M2.shape[1])]).statistic),
                             oracle_shorter=int((M2.min(1) < np.array([LOS[q] for q in Q]) - TOL_ABS).sum()),
                             oracle_med=float(np.median(M2.min(1) / np.array([LOS[q] for q in Q]))))

# --- coste secuencial, 220 consultas (E7-B) + extras
cpu = collections.defaultdict(dict)
for r in CPU:
    k = ('det', r['metodo']) if r['esquema'] == 'det' else (r['esquema'], 'PR' if r['metodo'] == 'descenso' else r['metodo'])
    cpu[k][(r['map'], r['query'])] = float(r['cpu_s'])
if os.path.exists(TH):
    for r in csv.DictReader(open(TH)):
        if r['metodo'] == 'Theta*':
            q = (r['map'], r['query']); los_pass = [x for x in csv.DictReader(open(TH)) if x['map'] == q[0] and x['query'] == q[1] and x['metodo'] == 'A*+LOS'][0]
            cpu[('det', 'Theta*')][q] = float(r['cpu_s']); cpu[('det', 'Theta*_LOSpass')][q] = float(los_pass['cpu_s'])
EX = RR + 'cpu_extra_220_exacto.csv'
if os.path.exists(EX):
    for r in csv.DictReader(open(EX)): cpu[(r['esquema'], r['metodo'])][(r['map'], r['query'])] = float(r['cpu_s'])
# Protocolo único (medir_cpu_v2.py, 30-nov-2026): si la medición está completa, sustituye a TODAS las anteriores.
# cpu_v1.csv (medir_cpu_v1.py: mismo protocolo con la comprobación exacta v1 de las campañas) tiene prioridad si está completo
CPU2 = RR + ('cpu_v1.csv' if os.path.exists(RR + 'cpu_v1.csv') and sum(1 for _ in open(RR + 'cpu_v1.csv')) == 220 * 34 + 1 else 'cpu_v2.csv')
if os.path.exists(CPU2):
    C2 = list(csv.DictReader(open(CPU2)))
    if len(C2) == 220 * 34:
        cpu = collections.defaultdict(dict); CPU = C2
        for r in C2: cpu[(r['esquema'], r['metodo'])][(r['map'], r['query'])] = float(r['cpu_s'])
        for e in ('lat', 'cir'):     # ACO-R del manuscrito revisado = canónico (ACOc); el de sigma escalar queda aparte
            cpu[(e, 'ACO_sigma_escalar')] = cpu.pop((e, 'ACO')); cpu[(e, 'ACO')] = cpu.pop((e, 'ACOc'))
        cpu[('det', 'Theta*_LOSpass')] = cpu[('det', 'A*+LOS')]
        R['cpu_protocolo'] = 'v1' if CPU2.endswith('cpu_v1.csv') else 'v2'


def cpu_row(k):
    v = cpu[k]; base = cpu[('det', 'A*+LOS')] if k[0] != 'det' or k[1] not in ('Theta*',) else cpu[('det', 'Theta*_LOSpass')]
    ratio = [v[q] / base[q] for q in v]
    return dict(n=len(v), med=float(np.median(list(v.values()))), q1=float(np.percentile(list(v.values()), 25)),
                q3=float(np.percentile(list(v.values()), 75)), ratio_los=float(np.median(ratio)), ratio_ci=boot_ci(ratio))
R['cpu'] = {'|'.join(k): cpu_row(k) for k in cpu if not k[1].endswith('_LOSpass')}

ev_lat_pr = [int(x['sweeps']) * int(x['k_stations']) * 25 for x in V8 if x['method'] == 'A*+descenso']
ev_cir_pr = [int(r['desc_sweeps']) * int(r['k']) * 80 + 1 for r in CO]
ev_cir_bio = [10 * int(r['k']) * 151 for r in CO]
R['evals'] = dict(lat_pr=[float(np.median(ev_lat_pr)), min(ev_lat_pr), max(ev_lat_pr)],
                  cir_pr=[float(np.median(ev_cir_pr)), min(ev_cir_pr), max(ev_cir_pr)],
                  cir_bio=[float(np.median(ev_cir_bio)), min(ev_cir_bio), max(ev_cir_bio)],
                  sw_lat=[float(np.median([int(x['sweeps']) for x in V8 if x['method'] == 'A*+descenso'])), max(int(x['sweeps']) for x in V8 if x['method'] == 'A*+descenso')],
                  sw_cir=[float(np.median([int(r['desc_sweeps']) for r in CO])), max(int(r['desc_sweeps']) for r in CO)])
w8 = collections.defaultdict(float)
for r in V8: w8[r['family']] += float(r['wall_s'])
R['effort_h'] = dict(v8={k: v / 3600 for k, v in w8.items()}, v8_total=sum(w8.values()) / 3600,
                     v9_total=sum(float(r['cpu_paralelo']) for r in V9) / 3600,
                     seq_min=sum(float(r['cpu_s']) for r in CPU) / 60)

# --- semilla A*+LOS (E3, E4)
def seedlos(rows, fam_col, L_col, f_col, pr_name):
    d = collections.defaultdict(lambda: collections.defaultdict(list)); losq = {}
    for r in rows:
        q = (r['map'], r['query']); losq[q] = float(r['L_los'])
        m = r[fam_col]
        if f_col == 'factible' and r[f_col] != '1': continue
        if f_col == 'feasible' and r[f_col] != '1': continue
        d[m][q].append(float(r[L_col]))
    L = {m: {q: float(np.median(v)) for q, v in dd.items()} for m, dd in d.items()}
    rows_o, tests = {}, []
    for m in L:
        x = np.array([L[m][q] / losq[q] for q in L[m]])
        rows_o[m] = dict(nq=len(x), med=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)),
                         vsLOS=comp(L[m], losq)); tests.append((m, 'vsLOS'))
        if m != pr_name: rows_o[m]['vsPR'] = comp(L[m], L[pr_name]); tests.append((m, 'vsPR'))
    adj = holm([rows_o[m][k]['p'] for m, k in tests])
    for (m, k), pa in zip(tests, adj): rows_o[m][k]['pH'] = pa
    dlos = max(abs(losq[q] / LOS[q] - 1) for q in losq)
    return dict(rows=rows_o, m=len(tests), los_consistency_maxrel=float(dlos))
s3 = rd('semilla_los_lateral_exacto_acoc.csv')
for r in s3: r['metodo'] = 'PR' if r['family'] == 'LOS+descenso' else r['optimizer']
s4 = rd('circular_semilla_los_exacto_acoc.csv')
for r in s4: r['metodo'] = 'PR' if r['metodo'] == 'descenso' else r['metodo']
R['seedlos'] = dict(lat=seedlos(s3, 'metodo', 'length', 'feasible', 'PR'), cir=seedlos(s4, 'metodo', 'L_podada', 'factible', 'PR'))

# --- escalado de presupuesto (E5, E6)
bud = {}
p5 = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd('presupuesto_10x_lateral_exacto.csv'):
    if r['feasible'] == '1': p5[(r['optimizer'], int(r['gen']))][(r['map'], r['query'])].append(float(r['length']))
p6 = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rd('circular_presupuesto_exacto.csv'):
    if r['factible'] == '1': p6[(r['metodo'], {'1x': 150, '2x': 300, '5x': 750, '10x': 1500}[r['nivel']])][(r['map'], r['query'])].append(float(r['L_podada']))
for nm, P, G0 in (('lat', p5, 90), ('cir', p6, 150)):
    out = {}
    for (m, g), dd in sorted(P.items()):
        x = np.array([np.median(v) / LOS[q] for q, v in dd.items()])
        out[f'{m}|{g}'] = dict(mult=g / G0, nq=len(x), med=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)),
                               pct_le=float(100 * np.mean(np.array([np.median(v) - LOS[q] for q, v in dd.items()]) <= TOL_ABS)), vsLOS=comp({q: np.median(v) for q, v in dd.items()}, LOS))
    bud[nm] = out
R['budget'] = bud

# --- suavidad y holgura (esquema lateral y deterministas), medianas por consulta
GEO = ['turn_total_deg', 'curv_rms', 'clear_mean', 'clear_min']
geo = collections.defaultdict(lambda: collections.defaultdict(list))
for r in V8:
    if r['feasible'] != '1' or r['family'] == 'BIO_SOLO': continue
    k = r['method'].replace('BIO@A*:', 'lat:')
    for g in GEO:
        if r[g] != '': geo[k][g].append(float(r[g]))
if os.path.exists(TH):
    for r in csv.DictReader(open(TH)):
        if r['metodo'] == 'Theta*':
            for g in GEO:
                if r[g] != '': geo['Theta*'][g].append(float(r[g]))
R['geometry'] = {k: {g: float(np.median(v)) for g, v in d.items()} for k, d in geo.items()}
json.dump(R, open(sys.argv[1], 'w'), indent=1, default=float)
print('ok', 'theta' in R, os.path.exists(EX))
