"""Revisión 1 (R2-6): modelo lineal mixto a nivel de corrida, con la comprobación EXACTA.
Para cada esquema (lateral, circular) y método, con las 660 corridas (220 consultas x 3 repeticiones):
  (1) y_qr = 100 (L_qr / L_LOS,q - 1) = beta + u_q + e_qr,  u_q ~ N(0, s_q^2), e_qr ~ N(0, s_r^2)
      beta = exceso medio frente a A*+LOS (IC 95 % de Wald), s_q = desviación entre consultas, s_r = entre corridas.
  (2) frente al refinamiento puntual del mismo esquema (una corrida por consulta):
      y_qr = gamma0 + gamma * bio + u_q + e_qr  ->  gamma = diferencia media bio - refinamiento (IC 95 %).
Cada método se ajusta por separado para no imponer una varianza residual común (ACO-R tiene colas largas).
Estimación por REML (statsmodels MixedLM). Uso: python3 modelo_mixto_r1.py salida.json
v2 (30-nov-2026, auditoría externa): (a) estructura anidada consulta-dentro-de-mapa: efecto aleatorio del mapa
(grupo) y componente de varianza de la consulta (vc_formula), y_mqr = beta + u_m + v_q(m) + e_mqr; (b) solo se acepta
un ajuste CONVERGIDO (se prueban lbfgs, powell y nm) y las advertencias no se ocultan: se registran en el JSON."""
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
import csv, collections, json, sys, warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

RR = ROOT + '/revision_robotics/'
V8 = list(csv.DictReader(open(RR + 'pruebas_v2_long_exacto_acoc.csv')))
V9 = list(csv.DictReader(open(RR + 'circular_campana_exacto_acoc.csv')))
LOS = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']
rows = collections.defaultdict(list)   # (esq, metodo) -> [(qid, rep, y)]
for r in V8:
    m = r['method']
    if r['feasible'] != '1': continue
    if m == 'A*+descenso': k = ('lat', 'PR')
    elif m.startswith('BIO@A*:'): k = ('lat', m.split(':')[1])
    else: continue
    q = (r['map'], r['query']); rows[k].append((f'{q[0]}|{q[1]}', q[0], int(r['rep'] or 0), 100 * (float(r['length']) / LOS[q] - 1)))
for r in V9:
    if r['factible'] != '1': continue
    q = (r['map'], r['query']); k = ('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])
    rows[k].append((f'{q[0]}|{q[1]}', q[0], int(r['rep']), 100 * (float(r['L_podada']) / LOS[q] - 1)))


def ajusta(df, formula, coef, anidado=True):
    """anidado=True: mapa (grupo) + consulta dentro del mapa (componente de varianza); False: solo consulta (v1)."""
    if anidado:
        md = smf.mixedlm(formula, df, groups=df['map'], re_formula='1', vc_formula={'q': '0 + C(q)'})
    else:
        md = smf.mixedlm(formula, df, groups=df['q'])
    f = None; avisos = []
    for metodo in ('lbfgs', 'powell', 'nm'):
        with warnings.catch_warnings(record=True) as W:
            warnings.simplefilter('always')
            try:
                g = md.fit(reml=True, method=metodo, maxiter=2000)
            except Exception as e:
                avisos.append(f'{metodo}: {type(e).__name__}: {e}'); continue
        avisos += [f'{metodo}: {w.category.__name__}: {w.message}' for w in W]
        if g.converged and np.isfinite(g.params[coef]) and np.isfinite(g.bse[coef]):
            f = g; break
    if f is None:
        return dict(converged=False, avisos=avisos, n=int(len(df)))
    ci = f.conf_int().loc[coef].tolist()
    out = dict(est=float(f.params[coef]), ci=[float(ci[0]), float(ci[1])], p=float(f.pvalues[coef]),
               s_r=float(np.sqrt(f.scale)), converged=True, metodo=metodo, avisos=avisos, n=int(len(df)))
    if anidado:
        out.update(s_m=float(np.sqrt(max(f.cov_re.iloc[0, 0], 0))), s_q=float(np.sqrt(max(f.vcomp[0], 0))))
    else:
        out.update(s_q=float(np.sqrt(max(f.cov_re.iloc[0, 0], 0))))
    return out


def fmt(d, p=False):
    """Texto de un ajuste; no falla si el modelo no convergió (sin 'est' ni 'ci')."""
    if not d.get('converged') or 'est' not in d:
        return 'no convergió'
    return (f"beta {d['est']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]" + (f" p {d['p']:.2g}" if p and 'p' in d else ''))


R = {}
for esq in ('lat', 'cir'):
    pr = pd.DataFrame(rows[(esq, 'PR')], columns=['q', 'map', 'rep', 'y'])
    for a in ALG + ['PR']:
        df = pd.DataFrame(rows[(esq, a)], columns=['q', 'map', 'rep', 'y'])
        if a == 'PR':   # una corrida por consulta: no hay varianza entre corridas; media con IC t
            from scipy import stats
            y = df['y'].to_numpy(); se = y.std(ddof=1) / np.sqrt(len(y)); t = stats.t.ppf(0.975, len(y) - 1)
            out = dict(vsLOS=dict(est=float(y.mean()), ci=[float(y.mean() - t * se), float(y.mean() + t * se)],
                                  p=float(stats.ttest_1samp(y, 0).pvalue), s_q=float(y.std(ddof=1)), s_r=None, converged=True, n=int(len(y))))
            # una corrida por consulta: mapa como efecto aleatorio y la consulta en el residuo
            g = smf.mixedlm('y ~ 1', df, groups=df['map']).fit(reml=True)
            ci = g.conf_int().loc['Intercept'].tolist()
            out['vsLOS_mapa'] = dict(est=float(g.params['Intercept']), ci=[float(ci[0]), float(ci[1])], p=float(g.pvalues['Intercept']),
                                     s_m=float(np.sqrt(max(g.cov_re.iloc[0, 0], 0))), s_q=float(np.sqrt(g.scale)), converged=bool(g.converged))
        else:
            out = dict(vsLOS=ajusta(df, 'y ~ 1', 'Intercept', anidado=False), vsLOS_mapa=ajusta(df, 'y ~ 1', 'Intercept'))
        if a != 'PR':
            d2 = pd.concat([df.assign(bio=1), pr.assign(bio=0)], ignore_index=True)
            out['vsPR'] = ajusta(d2, 'y ~ bio', 'bio', anidado=False)
            out['vsPR_mapa'] = ajusta(d2, 'y ~ bio', 'bio')
        R[f'{esq}|{a}'] = out
        v = out['vsLOS']; w = out.get('vsPR'); vm = out['vsLOS_mapa']; wm = out.get('vsPR_mapa')
        print(f"   anidado: {fmt(vm)}" + ('' if not wm else f" | vsPR {fmt(wm, True)}"))
        print(f"{esq} {a:16s} {fmt(v)} s_q {v.get('s_q', float('nan')):.3f} s_r {v.get('s_r')}"
              + ('' if not w else f" | vsPR {fmt(w, True)}"))
json.dump(R, open(sys.argv[1], 'w'), indent=1)
