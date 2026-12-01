"""Revisión 1: cuerpos LaTeX de las tablas de Resultados, generados desde la salida de stats_r1.py (sin transcribir a mano).
Uso: python3 tablas_r1.py stats_r1.json > tablas_r1.tex"""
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
import json, sys
R = json.load(open(sys.argv[1]))
NAME = {'DE/rand/1': 'DE/rand/1', 'DE/best/1': 'DE/best/1', 'DE/curr-to-best': 'DE/current-to-best/1', 'PSO': 'PSO', 'GA': 'GA',
        'ACO': 'ACO-R', 'GWO': 'GWO', 'WOA': 'WOA', 'SSA': 'SSA', 'PR': 'Pointwise refinement'}
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']


def p(x):
    return '$<$0.001' if x < 0.001 else f'{x:.3f}'


def d(x, n=2):
    return f'${x:+.{n}f}$'


def sel(c):
    return f"{c['S']}/{c['E']}/{c['L']}"


out = []
# --- standalone
out.append('% ---- tab:res_standalone')
for a in ALG:
    r = R['solo']['rows'][a]
    if r['nq'] == 0:
        out.append(f"{NAME[a]:22s} & {r['feas']} ({r['feas_pct']:.1f}) & 0 & -- & -- & -- & -- & -- \\\\"); continue
    rng = f"{r['rng']:.2f}" if r['rng'] is not None else '--'
    out.append(f"{NAME[a]:22s} & {r['feas']} ({r['feas_pct']:.1f}) & {r['nq']} & {r['med']:.4f} [{r['q1']:.4f}, {r['q3']:.4f}] & {d(r['vsLOS']['d_rel'])} & {sel(r['vsLOS'])} & {p(r['vsLOS']['pH'])} & {rng} \\\\")
# --- lateral y circular
for conf in ('lat', 'cir'):
    out.append(f'% ---- tab:res_{"lateral" if conf == "lat" else "circular"}')
    for a in ALG + ['PR']:
        r = R[conf]['rows'][a]; v = r['vsLOS']
        if a == 'PR':
            out.append(f"{NAME[a]:22s} & {r['med']:.4f} [{r['q1']:.4f}, {r['q3']:.4f}] & {d(v['d_rel'])} & {sel(v)} & {p(v['pH'])} & -- & -- & -- & -- \\\\")
        else:
            w = r['vsPR']
            out.append(f"{NAME[a]:22s} & {r['med']:.4f} [{r['q1']:.4f}, {r['q3']:.4f}] & {d(v['d_rel'])} & {sel(v)} & {p(v['pH'])} & {d(w['d_rel'], 3)} & {sel(w)} & {p(w['pH'])} & {r['rng']:.3f} \\\\")
# --- tamaño práctico, equivalencia y nivel de corrida (A*-initialized)
out.append('% ---- tab:res_practical')
for conf, lab in (('lat', 'Lateral'), ('cir', 'Circular')):
    for a in ALG + ['PR']:
        r = R[conf]['rows'][a]; v = r['vsLOS']
        out.append(f"{NAME[a]:22s} & {lab} & {d(v['d_rel'], 3)} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] & {v['d_abs']:+.2f} & {p(v['tost01'])} & {p(v['tost05'])} & {r['runs_shorter_pct']:.1f} & {d(r['runs_d_med'], 3)} & {d(r['rep0_d_med'], 3)} \\\\")
    out.append('\\midrule')
# --- refinamiento de A*+LOS
out.append('% ---- tab:res_losref')
for conf, lab in (('lat', 'Lateral'), ('cir', 'Circular')):
    rows = R['seedlos'][conf]['rows']
    for a in ALG + ['PR']:
        r = rows[a]; v = r['vsLOS']
        tail = '-- & -- & --' if a == 'PR' else f"{d(r['vsPR']['d_rel'], 3)} & {sel(r['vsPR'])} & {p(r['vsPR']['pH'])}"
        out.append(f"{NAME[a]:22s} & {lab} & {r['med']:.4f} [{r['q1']:.4f}, {r['q3']:.4f}] & {d(v['d_rel'], 3)} & {sel(v)} & {p(v['pH'])} & {tail} \\\\")
    out.append('\\midrule')
# --- coste
out.append('% ---- tab:res_cost')
C = R['cpu']; E = R['evals']


def cr(k):
    c = C[k]; return f"{c['med']:.3f} [{c['q1']:.3f}, {c['q3']:.3f}]", f"{c['ratio_los']:.2f} [{c['ratio_ci'][0]:.2f}, {c['ratio_ci'][1]:.2f}]"


def grp(keys):
    ms = [C[k]['med'] for k in keys if k in C]; rs = [C[k]['ratio_los'] for k in keys if k in C]
    return f"{min(ms):.3f}--{max(ms):.3f}", f"{min(rs):.2f}--{max(rs):.2f}"


def fmt_ev(e):
    return f"{int(e[0])} ({int(e[1])}--{int(e[2])})".replace('000 ', '\\,000 ')


rows = [('A*', '--', cr('det|A*')), ('A*+LOS', '--', cr('det|A*+LOS'))]
if 'det|Theta*' in C: rows.append(('Theta*', '--', cr('det|Theta*')))
if 'solo|DE/best/1' in C: rows.append(('Standalone, DE/best/1', '3185', cr('solo|DE/best/1')))
rows += [('Lateral, bio-inspired', '3185$^{\\dagger}$', grp([f'lat|{a}' for a in ALG])),
         ('Lateral, pointwise refinement', f"{int(E['lat_pr'][0])} ({int(E['lat_pr'][1])}--{int(E['lat_pr'][2])})", cr('lat|PR')),
         ('Circular, bio-inspired', f"{int(E['cir_bio'][0])} ({int(E['cir_bio'][1])}--{int(E['cir_bio'][2])})", grp([f'cir|{a}' for a in ALG])),
         ('Circular, pointwise refinement', f"{int(E['cir_pr'][0])} ({int(E['cir_pr'][1])}--{int(E['cir_pr'][2])})", cr('cir|PR'))]
if 'lat_los|PR' in C:
    rows += [('A*+LOS refinement, lateral, bio-inspired$^{\\ddagger}$', '3185', grp([f'lat_los|{a}' for a in ('DE/best/1', 'DE/curr-to-best', 'PSO')])),
             ('A*+LOS refinement, lateral, pointwise', '--', cr('lat_los|PR')),
             ('A*+LOS refinement, circular, bio-inspired$^{\\ddagger}$', f"{int(E['cir_bio'][0])} ({int(E['cir_bio'][1])}--{int(E['cir_bio'][2])})", grp([f'cir_los|{a}' for a in ('DE/best/1', 'DE/curr-to-best', 'PSO')])),
             ('A*+LOS refinement, circular, pointwise', '--', cr('cir_los|PR'))]
for n, ev, (t, rr) in rows:
    out.append(f"{n:46s} & {ev} & {t} & {rr} \\\\")
# --- comparación global
out.append('% ---- tab:res_overall')
G = R['global']; meth = G['methods']
for i, k in enumerate(meth):
    conf, a = k.split('|')
    if conf == 'det':
        med = {'A*': R['det']['astar_med'], 'A*+LOS': 1.0}.get(a, R.get('theta', {}).get('med'))
        S = '--' if a == 'A*+LOS' else G['S'][i]
        wp = {'A*': R['det']['wp_astar'], 'A*+LOS': R['det']['wp_los']}.get(a, R.get('theta', {}).get('wp'))
        cpu = C[f'det|{a}']['ratio_los']; sch = '--'; nm = a
    else:
        r = R[conf]['rows'][a]; med = r['med']; S = G['S'][i]; wp = r['wp']; cpu = C[f'{conf}|{a}']['ratio_los']
        sch = 'Lateral' if conf == 'lat' else 'Circular'; nm = NAME[a]
    out.append(f"{nm:22s} & {sch:8s} & {med:.4f} & {S} & {G['mean_rank'][i]:.2f} & {G['n_best'][i]} & {cpu:.2f} & {wp:.0f} \\\\")
# --- geometría
out.append('% ---- tab:res_geometry')
GEO = R['geometry']
for k, n in [('A*', 'A*'), ('A*+LOS', 'A*+LOS'), ('Theta*', 'Theta*'), ('A*+descenso', 'Pointwise refinement (lateral)')] + [(f'lat:{a}', f'{NAME[a]} (lateral)') for a in ALG]:
    if k not in GEO: continue
    g = GEO[k]
    out.append(f"{n:34s} & {g['turn_total_deg']:.0f} & {g['curv_rms']:.3f} & {g['clear_mean']:.2f} & {g['clear_min']:.2f} \\\\")
# --- modelo mixto (R2-6)
import os
MX = ROOT + '/paper_via/revision_r1/datos/mixto_r1.json'
if os.path.exists(MX):
    M = json.load(open(MX)); out.append('% ---- tab:res_mixed')
    for conf, lab in (('lat', 'Lateral'), ('cir', 'Circular')):
        for a in ALG + ['PR']:
            r = M[f'{conf}|{a}']; v = r['vsLOS_mapa']; w = r.get('vsPR_mapa')     # modelo anidado mapa / consulta
            if not v.get('converged') or (w is not None and not w.get('converged')):      # sin coeficientes: no inventar cifras
                out.append(f"{NAME[a]:22s} & {lab} & \\multicolumn{{6}}{{c}}{{not converged}} \\\\"); continue
            sq, sr = (v['s_q'], '--') if a == 'PR' else (v['s_q'], f"{v['s_r']:.2f}")
            tail = '-- & --' if w is None else f"{w['est']:+.3f} [{w['ci'][0]:+.3f}, {w['ci'][1]:+.3f}] & {p(w['p'])}"
            out.append(f"{NAME[a]:22s} & {lab} & {v['est']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] & {v['s_m']:.2f} & {sq:.2f} & {sr} & {tail} \\\\")
        out.append('\\midrule')
import re
print(re.sub(r'(?<![\d.])(\d{2,3})(\d{3})(?![\d.])', r'\1\\,\2', '\n'.join(out)))
