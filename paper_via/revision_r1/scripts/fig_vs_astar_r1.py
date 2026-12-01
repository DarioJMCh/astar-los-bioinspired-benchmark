"""Revisión 1 (copia con la comprobación EXACTA de colisiones y Theta*; el original no se modifica).
(EN, paper del tutor) fig_res_vs_astar: comparativa total con A* como referencia.
(a) reducción de longitud respecto de A* por consulta, (1 - L/L_A*) x 100, para todos los enfoques;
(b) tiempo de CPU relativo a A* (mediana por consulta, 22 consultas q0, medición secuencial).
Solo lee los CSV ya existentes; no importa ni ejecuta via_v8/via_v9."""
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
import csv, collections, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T = ROOT + '/'
OUT = T + 'paper_via/revision_r1/Figures/fig_res_vs_astar'
import os; os.makedirs(os.path.dirname(OUT), exist_ok=True)
V8 = list(csv.DictReader(open(T + 'revision_robotics/pruebas_v2_long_exacto_acoc.csv')))
V9 = list(csv.DictReader(open(T + 'revision_robotics/circular_campana_exacto_v9fmt_acoc.csv')))
C8 = list(csv.DictReader(open(T + 'paper_via/revision_r1/datos/coste_secuencial_r1.csv')))
C9 = list(csv.DictReader(open(T + 'paper_via/revision_r1/datos/coste_secuencial_v9_r1.csv')))
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']
LAB = {'DE/rand/1': 'DE/rand/1', 'DE/best/1': 'DE/best/1', 'DE/curr-to-best': 'DE/current-to-best/1', 'PSO': 'PSO', 'GA': 'GA',
       'ACO': 'ACO-R', 'GWO': 'GWO', 'WOA': 'WOA', 'SSA': 'SSA', 'PR': 'Pointwise refinement'}
INK, GREY, GRID = '#222222', '#8a8a8a', '#d9d9d9'
COL = {'det': INK, 'seed': GREY, 'solo': '#1baf7a', 'lat': '#2a78d6', 'cir': '#eb6834'}
LIGHT = {'det': '#bdbdbd', 'seed': '#dedede', 'solo': '#bfe8d8', 'lat': '#b7d3f6', 'cir': '#f8c9b4'}

LA = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*'}
LOS_ = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
Q = sorted(LA)
runs = collections.defaultdict(lambda: collections.defaultdict(list))
nrun = collections.defaultdict(lambda: [0, 0])
SEED = {}
for r in V8:
    q = (r['map'], r['query']); m = r['method']
    if m in ('A*', 'A*+LOS'): key = ('det', m)
    elif m == 'A*+descenso': key = ('lat', 'PR')
    else:
        fam, a = m.split(':'); key = ({'BIO_SOLO': 'solo', 'BIO@A*': 'lat'}[fam], a)
    nrun[key][1] += 1
    if r['feasible'] == '1':
        nrun[key][0] += 1; runs[key][q].append(float(r['length']))
for r in V9:
    q = (r['map'], r['query']); key = ('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])
    SEED[q] = float(r['L_semilla_DP']); nrun[key][1] += 1
    if r['factible'] == '1':
        nrun[key][0] += 1; runs[key][q].append(float(r['L_podada']))
for q in Q: runs[('seed', 'Seed')][q] = [SEED[q]]
import os
_TH = ROOT + '/revision_robotics/theta_220_exacto.csv'
HAS_TH = os.path.exists(_TH)
if HAS_TH:
    for r in csv.DictReader(open(_TH)):
        if r['metodo'] == 'Theta*':
            nrun[('det', 'Theta*')][1] += 1
            if r['feasible'] == '1': nrun[('det', 'Theta*')][0] += 1; runs[('det', 'Theta*')][(r['map'], r['query'])].append(float(r['length']))


def red(key):
    return np.array([100 * (1 - np.median(v) / LA[q]) for q, v in runs[key].items()])


cpu = collections.defaultdict(dict)
for r in C8:
    m = r['metodo']
    key = {'A*': ('det', 'A*'), 'A*+LOS': ('det', 'A*+LOS'), 'Theta*': ('det', 'Theta*'), 'A*+descenso': ('lat', 'PR'), 'BIO_SOLO:DE/best/1': ('solo', 'DE/best/1')}.get(m)
    if key is None and m.startswith('BIO@A*:'): key = ('lat', m.split(':')[1])
    if key: cpu[key][r['map']] = float(r['cpu_s'])
for r in C9:
    cpu[('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])][r['map']] = float(r['cpu_s']) + cpu[('det', 'A*')][r['map']]
crel = {k: float(np.median([v[m] / cpu[('det', 'A*')][m] for m in v])) for k, v in cpu.items()}

ROWS = [('det', 'A*'), ('det', 'A*+LOS')] + ([('det', 'Theta*')] if HAS_TH else []) + [('seed', 'Seed')] + [('solo', a) for a in ALG] + \
       [('lat', a) for a in ALG + ['PR']] + [('cir', a) for a in ALG + ['PR']]
GROUP = {'det': 'Deterministic', 'seed': 'Deterministic', 'solo': 'Standalone', 'lat': 'A*-initialized, lateral', 'cir': 'A*-initialized, circular'}
XMIN, XMAX, XTXT = -10, 8, 11.6

plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'axes.edgecolor': '#555555', 'axes.linewidth': 0.6})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 8.4), sharey=True, gridspec_kw={'width_ratios': [2.6, 1], 'wspace': 0.05})
y = []; yy = 0.0; prev = None; labels = []; ticks = []; gpos = {}
for k in ROWS:
    g = GROUP[k[0]]
    if g != prev: yy += 1.3
    gpos.setdefault(g, []).append(yy); ticks.append(yy); prev = g
    y.append(yy); yy += 1
y = np.array(y)
summary = {}
for yi, k in zip(y, ROWS):
    v = red(k); med = float(np.median(v))
    summary['|'.join(k)] = dict(med=med, n=len(v), feas=100 * nrun[k][0] / nrun[k][1] if nrun[k][1] else 100.0)
    if k == ('det', 'A*'):
        ax.plot([0], [yi], marker='s', ms=5, color=INK, zorder=4)
    else:
        bp = ax.boxplot([np.clip(v, XMIN - 5, XMAX + 5)], positions=[yi], vert=False, widths=0.6, patch_artist=True,
                        whis=(5, 95), showfliers=False, medianprops=dict(color=INK, lw=1.3),
                        whiskerprops=dict(color=COL[k[0]], lw=0.8), capprops=dict(color=COL[k[0]], lw=0.8),
                        boxprops=dict(lw=0.8, edgecolor=COL[k[0]]))
        bp['boxes'][0].set_facecolor(LIGHT[k[0]])
    if k[0] == 'solo':   # A*+LOS sobre las mismas consultas en que el método fue factible
        lq = [100 * (1 - LOS_[q] / LA[q]) for q in runs[k]]
        ax.plot([np.median(lq)], [yi], marker='D', ms=4.5, mew=1.0, mfc='white', mec=INK, ls='', zorder=5)
        summary['|'.join(k)]['los_same_q'] = float(np.median(lq))
    txt = f'{med:+.2f}'
    if med < XMIN:
        ax.annotate('', xy=(XMIN, yi), xytext=(XMIN + 1.2, yi), arrowprops=dict(arrowstyle='->', color=COL[k[0]], lw=1))
    ax.text(XTXT, yi, txt, ha='right', va='center', fontsize=6.5, color=INK, zorder=7)
    lb = 'A*' if k[1] == 'A*' else 'A*+LOS' if k[1] == 'A*+LOS' else 'Theta*' if k[1] == 'Theta*' else 'Seed (Douglas–Peucker)' if k[0] == 'seed' else LAB[k[1]]
    if k[0] == 'solo': lb += f' ({summary["|".join(k)]["feas"]:.0f}% feas.)'
    labels.append(lb)
ax.axvline(0, color=INK, lw=0.9)
los = float(np.median(red(('det', 'A*+LOS'))))
ax.axvline(los, color=INK, lw=0.8, ls='--')
ax.text(los, -0.1, 'A*+LOS', ha='center', va='bottom', fontsize=6.5); ax.text(0, -0.1, 'A*', ha='center', va='bottom', fontsize=6.5)
ax.set_xlim(XMIN, XTXT + 0.2); ax.set_ylim(y.max() + 0.8, -0.2)
ax.set_xticks(range(-10, 9, 2))
ax.axvspan(XMAX + 0.3, XTXT + 0.2, color='white', zorder=2.5)
ax.text(XTXT, -0.1, 'Median', ha='right', va='bottom', fontsize=6.5, fontweight='bold')
ax.set_yticks(y); ax.set_yticklabels(labels)
for g, ps in gpos.items():
    ax.text(XMIN + 0.2, ps[0] - 0.95, g, ha='left', va='center', fontsize=7.2, fontweight='bold', zorder=6,
            color=COL[{'Deterministic': 'det', 'Standalone': 'solo', 'A*-initialized, lateral': 'lat', 'A*-initialized, circular': 'cir'}[g]])
ax.set_xlabel('Length reduction with respect to A* (%)\n(positive = shorter than A*)')
ax.grid(True, axis='x', color=GRID, lw=0.5); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.set_title('(a)', loc='left', fontweight='bold', fontsize=9)

for yi, k in zip(y, ROWS):
    if k in crel:
        bx.barh(yi, crel[k], height=0.6, color=COL[k[0]] if k[0] != 'det' else (INK if k[1] == 'A*+LOS' else GREY), left=0)
        bx.text(crel[k] * 1.08, yi, f'{crel[k]:.1f}', va='center', fontsize=6.3)
    else:
        bx.text(1.05, yi, 'not measured', va='center', fontsize=6, color=GREY)
bx.axvline(1, color=INK, lw=0.9)
bx.set_xscale('log'); bx.set_xlim(0.7, 45); bx.set_xticks([1, 2, 5, 10, 20]); bx.set_xticklabels(['1', '2', '5', '10', '20'])
bx.set_xlabel('CPU time relative to A*\n(median over the 220 queries)')
bx.grid(True, axis='x', color=GRID, lw=0.5); bx.set_axisbelow(True)
for sp in ('top', 'right'): bx.spines[sp].set_visible(False)
bx.tick_params(axis='y', length=0)
bx.set_title('(b)', loc='left', fontweight='bold', fontsize=9)
fig.subplots_adjust(left=0.27, right=0.98, top=0.97, bottom=0.08)
for ext in ('eps', 'pdf', 'png'):
    fig.savefig(f'{OUT}.{ext}', dpi=300 if ext == 'png' else None)
summary['cpu_rel_astar'] = {'|'.join(k): v for k, v in crel.items()}
json.dump(summary, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/null', 'w'), indent=1)
print('ok')
