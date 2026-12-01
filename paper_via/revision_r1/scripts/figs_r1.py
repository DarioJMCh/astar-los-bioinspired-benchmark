"""(EN) Revisión 1: figuras de la Secc. 5 con la comprobación EXACTA de colisiones. Copia de figuras_tutor/gen_fig_results_v2.py
(no se modifica); cambian las fuentes, se añade Theta* y la convergencia se sustituye por el escalado de presupuesto (fig_res_budget).
Original v2: Solo lee CSV ya existentes; no importa ni ejecuta via_v8/via_v9.
  fig_res_standalone_feas   : factibilidad standalone por mapa y método (mapa de calor)
  fig_res_lengths           : distribución de L/L_LOS por consulta, esquemas lateral y circular (+ refinamiento)
  fig_res_convergence       : convergencia (mediana de L/L_LOS por iteración), lateral y circular
  fig_res_overall           : (a) recorrido A* -> semilla -> refinamiento -> mejor bio; (b) calidad frente a coste; (c) rango medio
"""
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
import csv, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import rankdata

T = ROOT + '/'
OUT = T + 'paper_via/revision_r1/Figures/'
import os; os.makedirs(os.path.dirname(OUT + 'x'), exist_ok=True)
RR = T + 'revision_robotics/'; DD = T + 'paper_via/revision_r1/datos/'
V8 = list(csv.DictReader(open(RR + 'pruebas_v2_long_exacto_acoc.csv')))
V9 = list(csv.DictReader(open(RR + 'circular_campana_exacto_v9fmt_acoc.csv')))
C8 = list(csv.DictReader(open(DD + 'coste_secuencial_r1.csv')))
C9 = list(csv.DictReader(open(DD + 'coste_secuencial_v9_r1.csv')))
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA']
LAB = {'DE/rand/1': 'DE/rand/1', 'DE/best/1': 'DE/best/1', 'DE/curr-to-best': 'DE/c-t-b/1', 'PSO': 'PSO', 'GA': 'GA',
       'ACO': 'ACO-R', 'GWO': 'GWO', 'WOA': 'WOA', 'SSA': 'SSA', 'PR': 'Pointwise'}
MAPS = ['Milan_2_512', 'Sydney_0_512', 'Sydney_1_512', 'Denver_0_512', 'lak104d', 'den407d', 'den201d', 'Paris_0_1024',
        'AR0502SR', 'AR0302SR', 'AR0016SR', 'AR0701SR', 'lak519d', 'den403d', 'AR0015SR', 'AR0704SR', 'arena2',
        'AR0309SR', 'lgt101d', 'AR0604SR', 'lak505d', 'brc503d']
BLUE, ORANGE, INK, GRID, GREY = '#2a78d6', '#eb6834', '#222222', '#d9d9d9', '#8a8a8a'
LIGHT = {BLUE: '#b7d3f6', ORANGE: '#f8c9b4'}
CAT = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#7a5af5', '#8a6a3a', '#5a5a5a']
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.edgecolor': '#555555', 'axes.linewidth': 0.6})


def clean(ax, grid='y'):
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    if grid: ax.grid(True, axis=grid, color=GRID, lw=0.5); ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    for ext in ('eps', 'pdf', 'png'):
        fig.savefig(OUT + f'{name}.{ext}', dpi=300 if ext == 'png' else None)
    plt.close(fig)


LOS = {(r['map'], r['query']): float(r['length']) for r in V8 if r['method'] == 'A*+LOS'}
Q = sorted(LOS)
runs = collections.defaultdict(lambda: collections.defaultdict(list))
feas = collections.defaultdict(lambda: [0, 0])
SEED = {}
for r in V8:
    q = (r['map'], r['query']); m = r['method']
    if m in ('A*', 'A*+LOS'): key = ('det', m)
    elif m == 'A*+descenso': key = ('lat', 'PR')
    else:
        fam, a = m.split(':'); key = ({'BIO_SOLO': 'solo', 'BIO@A*': 'lat'}[fam], a)
        if fam == 'BIO_SOLO':
            feas[(r['map'][:-4], a)][0] += r['feasible'] == '1'; feas[(r['map'][:-4], a)][1] += 1
    if r['feasible'] == '1': runs[key][q].append(float(r['length']) / LOS[q])
for r in V9:
    q = (r['map'], r['query']); SEED[q] = float(r['L_semilla_DP']) / LOS[q]
    runs[('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])][q].append(float(r['L_podada']) / LOS[q])
import os
HAS_TH = os.path.exists(RR + 'theta_220_exacto.csv')
if HAS_TH:
    for r in csv.DictReader(open(RR + 'theta_220_exacto.csv')):
        if r['metodo'] == 'Theta*' and r['feasible'] == '1': runs[('det', 'Theta*')][(r['map'], r['query'])].append(float(r['length']) / LOS[(r['map'], r['query'])])
RAT = {k: {q: float(np.median(v)) for q, v in d.items()} for k, d in runs.items()}

# ---------------- 1. factibilidad standalone
F = np.array([[100 * feas[(m, a)][0] / feas[(m, a)][1] for a in ALG] for m in MAPS])
fig, ax = plt.subplots(figsize=(7.0, 4.6))
im = ax.imshow(F.T, cmap='Blues', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(len(MAPS))); ax.set_xticklabels([f'{i + 1}' for i in range(len(MAPS))])
ax.set_yticks(range(len(ALG))); ax.set_yticklabels([LAB[a] for a in ALG])
ax.set_xlabel('Map No.')
for i in range(len(MAPS)):
    for j in range(len(ALG)):
        v = F[i, j]
        ax.text(i, j, f'{v:.0f}', ha='center', va='center', fontsize=5.5, color='white' if v > 55 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label('Feasible runs (%)')
cb.outline.set_linewidth(0.4)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
save(fig, 'fig_res_standalone_feas')

# ---------------- 2. distribución de L/L_LOS
ORDER = ALG + ['PR']
fig, ax = plt.subplots(figsize=(7.0, 3.4))
x = np.arange(len(ORDER))
for off, s, col in [(-0.19, 'lat', BLUE), (0.19, 'cir', ORANGE)]:
    bp = ax.boxplot([list(RAT[(s, a)].values()) for a in ORDER], positions=x + off, widths=0.32, patch_artist=True,
                    whis=(5, 95), medianprops=dict(color=INK, lw=1.2),
                    flierprops=dict(marker='.', ms=2.5, mfc=col, mec='none'),
                    whiskerprops=dict(color=col, lw=0.8), capprops=dict(color=col, lw=0.8), boxprops=dict(lw=0.8, edgecolor=col))
    for b in bp['boxes']: b.set_facecolor(LIGHT[col])
ax.axhline(1.0, color=INK, lw=0.8, ls='--')
ax.axvline(len(ALG) - 0.5, color=GREY, lw=0.6, ls=':')
ax.set_xticks(x); ax.set_xticklabels([LAB[a] for a in ORDER]); ax.set_xlim(-0.6, len(ORDER) - 0.4); ax.set_ylim(0.96, 1.08)
ax.set_ylabel(r'$L/L_{\mathrm{LOS}}$ per query')
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=LIGHT[BLUE], ec=BLUE, label='Lateral scheme'),
                   plt.Rectangle((0, 0), 1, 1, fc=LIGHT[ORANGE], ec=ORANGE, label='Circular scheme')],
          loc='upper left', frameon=False, ncol=2)
clean(ax)
save(fig, 'fig_res_lengths')

# ---------------- 3. escalado de presupuesto (sustituye a la convergencia)
BUD = {'lat': collections.defaultdict(lambda: collections.defaultdict(list)), 'cir': collections.defaultdict(lambda: collections.defaultdict(list))}
for r in csv.DictReader(open(RR + 'presupuesto_10x_lateral_exacto.csv')):
    if r['feasible'] == '1': BUD['lat'][(r['optimizer'], int(r['gen']) / 90)][(r['map'], r['query'])].append(float(r['length']) / LOS[(r['map'], r['query'])])
for r in csv.DictReader(open(RR + 'circular_presupuesto_exacto.csv')):
    if r['factible'] == '1': BUD['cir'][(r['metodo'], float(r['nivel'][:-1]))][(r['map'], r['query'])].append(float(r['L_podada']) / LOS[(r['map'], r['query'])])
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
BO = ['DE/best/1', 'DE/curr-to-best', 'PSO']; BC = {'DE/best/1': CAT[0], 'DE/curr-to-best': CAT[1], 'PSO': CAT[3]}
for ax, sname, ttl, G0 in [(axs[0], 'lat', '(a) Lateral scheme', 90), (axs[1], 'cir', '(b) Circular scheme', 150)]:
    for a in BO:
        xs = sorted({x for (o, x) in BUD[sname] if o == a and x >= 0.1})  # laterales: se muestran los 16 puntos de 10 a 900 iteraciones
        ys = [np.median([np.median(v) for v in BUD[sname][(a, x)].values()]) for x in xs]
        ax.plot(xs, ys, marker='o', ms=3.5, color=BC[a], lw=1.2, label=LAB[a])
    ax.axhline(1.0, color=INK, lw=0.8, ls='--')
    ax.axhline(np.median(list(RAT[(sname, 'PR')].values())), color=GREY, lw=1.0, ls='-.')
    if HAS_TH: ax.axhline(np.median(list(RAT[('det', 'Theta*')].values())), color='#7a5af5', lw=1.0, ls=':')
    ax.set_xscale('log'); ax.set_xticks([0.1, 0.3, 0.5, 1, 2, 3, 5, 10] if sname == 'lat' else [1, 2, 5, 10])
    ax.set_xticklabels(['0.1', '0.3', '0.5', '1', '2', '3', '5', '10'] if sname == 'lat' else ['1', '2', '5', '10'])
    ax.set_xlabel(f'Budget relative to the main runs ($\\times N(G+1)$, $G={G0}$)')
    ax.set_title(ttl, loc='left', fontweight='bold', fontsize=9); clean(ax, 'both')
axs[0].set_ylim(0.99, 1.025); axs[0].set_ylabel(r'Median $L/L_{\mathrm{LOS}}$ over queries')
h = [Line2D([], [], color=BC[a], marker='o', ms=3.5, lw=1.2, label=LAB[a]) for a in BO] + \
    [Line2D([], [], color=INK, ls='--', lw=0.8, label='A*+LOS'), Line2D([], [], color=GREY, ls='-.', lw=1.0, label='Pointwise refinement')] + \
    ([Line2D([], [], color='#7a5af5', ls=':', lw=1.0, label='Theta*')] if HAS_TH else [])
fig.legend(handles=h, loc='lower center', ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ('eps', 'pdf', 'png'):
    fig.savefig(OUT + f'fig_res_budget.{ext}', dpi=300 if ext == 'png' else None)
plt.close(fig)

# ---------------- 4. comparación global
cpu = collections.defaultdict(dict)
for r in C8:
    m = r['metodo']
    key = {'A*': ('det', 'A*'), 'A*+LOS': ('det', 'A*+LOS'), 'Theta*': ('det', 'Theta*'), 'A*+descenso': ('lat', 'PR')}.get(m)
    if key is None and m.startswith('BIO@A*:'): key = ('lat', m.split(':')[1])
    if key: cpu[key][r['map']] = float(r['cpu_s'])
for r in C9:
    cpu[('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])][r['map']] = float(r['cpu_s']) + cpu[('det', 'A*')][r['map']]
cratio = {k: np.median([v[m] / cpu[('det', 'A*+LOS')][m] for m in v]) for k, v in cpu.items()}
METH = [('det', 'A*'), ('det', 'A*+LOS')] + ([('det', 'Theta*')] if HAS_TH else []) + [('lat', a) for a in ALG + ['PR']] + [('cir', a) for a in ALG + ['PR']]
M = np.array([[RAT[k][q] for k in METH] for q in Q])
mrank = np.array([rankdata(np.round(row * LOS[q], 4)) for row, q in zip(M, Q)]).mean(0)   # longitudes absolutas, empate < 1e-4 celdas (como stats_r1)
med = np.median(M, 0)

fig = plt.figure(figsize=(7.0, 6.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1, 1.05])
ax = fig.add_subplot(gs[0, 0])
steps = [('A*', np.median(M[:, 0])), ('Seed', np.median([SEED[q] for q in Q])),
         ('Pointwise\n(lateral)', med[METH.index(('lat', 'PR'))]), ('Pointwise\n(circular)', med[METH.index(('cir', 'PR'))]),
         ('Best bio\n(lateral)', min(med[METH.index(('lat', a))] for a in ALG)),
         ('Best bio\n(circular)', min(med[METH.index(('cir', a))] for a in ALG)), ('A*+LOS', 1.0)] + ([('Theta*', med[METH.index(('det', 'Theta*'))])] if HAS_TH else [])
cols = [GREY, GREY, BLUE, ORANGE, BLUE, ORANGE, INK] + (['#7a5af5'] if HAS_TH else [])
yy = np.arange(len(steps))[::-1]
ax.barh(yy, [100 * (v - 1) for _, v in steps], color=cols, height=0.6)
for i, (_, v) in zip(yy, steps):
    ax.text(max(100 * (v - 1), 0) + 0.08, i, f'{100 * (v - 1):+.2f}', ha='left', va='center', fontsize=6.5)
ax.set_yticks(yy); ax.set_yticklabels([s.replace(chr(10), ' ') for s, _ in steps], fontsize=6.5)
ax.set_xlabel(r'Median excess length over A*+LOS (%)'); ax.set_xlim(min(0, 100 * (min(v for _, v in steps) - 1)) - 0.2, 5.6)
ax.set_title('(a)', loc='left', fontweight='bold', fontsize=9); clean(ax, 'x')

bx = fig.add_subplot(gs[0, 1])
for k, mk in [(('det', 'A*'), 's'), (('det', 'A*+LOS'), 's')] + ([(('det', 'Theta*'), 's')] if HAS_TH else []):
    bx.scatter(cratio[k], med[METH.index(k)], marker=mk, s=36, color=GREY if k[1] == 'A*' else INK, zorder=3)
    bx.annotate(k[1], (cratio[k], med[METH.index(k)]), xytext=(5, 4), textcoords='offset points', fontsize=6.5)
for s, col in [('lat', BLUE), ('cir', ORANGE)]:
    for a in ALG + ['PR']:
        k = (s, a)
        bx.scatter(cratio[k], med[METH.index(k)], marker='D' if a == 'PR' else 'o', s=34 if a == 'PR' else 18,
                   color=col, edgecolor='white', lw=0.7, zorder=3)
bx.annotate('Pointwise', (cratio[('lat', 'PR')], med[METH.index(('lat', 'PR'))]), xytext=(5, 3), textcoords='offset points', fontsize=6.5)
bx.annotate('Pointwise', (cratio[('cir', 'PR')], med[METH.index(('cir', 'PR'))]), xytext=(5, 3), textcoords='offset points', fontsize=6.5)
bx.annotate('ACO-R', (cratio[('lat', 'ACO')], med[METH.index(('lat', 'ACO'))]), xytext=(-28, -2), textcoords='offset points', fontsize=6.5)
bx.annotate('DE/c-t-b/1', (cratio[('cir', 'DE/curr-to-best')], med[METH.index(('cir', 'DE/curr-to-best'))]), xytext=(5, -8), textcoords='offset points', fontsize=6.5)
bx.set_xscale('log'); bx.set_xticks([0.5, 1, 2, 5, 10, 20, 40]); bx.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '40'])
bx.set_xlim(0.5, 40); bx.set_ylim(0.985, 1.05)
bx.set_xlabel('CPU time relative to A*+LOS'); bx.set_ylabel(r'Median $L/L_{\mathrm{LOS}}$')
bx.legend(handles=[Line2D([], [], marker='s', ls='', color=INK, label='Deterministic'),
                   Line2D([], [], marker='o', ls='', color=BLUE, label='Lateral, bio'),
                   Line2D([], [], marker='o', ls='', color=ORANGE, label='Circular, bio'),
                   Line2D([], [], marker='D', ls='', color=GREY, label='Pointwise')],
          loc='center left', bbox_to_anchor=(0.02, 0.55), frameon=False, fontsize=6.5)
bx.set_title('(b)', loc='left', fontweight='bold', fontsize=9); clean(bx, 'both')

cx = fig.add_subplot(gs[1, :])
o = np.argsort(mrank)
names = [k[1] if k[0] == 'det' else LAB[k[1]] + (' (L)' if k[0] == 'lat' else ' (C)') for k in METH]
cc = [INK if METH[i][0] == 'det' else (BLUE if METH[i][0] == 'lat' else ORANGE) for i in o]
cx.bar(range(len(o)), mrank[o], color=cc, width=0.65)
cx.set_xticks(range(len(o))); cx.set_xticklabels([names[i] for i in o], rotation=60, ha='right', fontsize=6.5)
cx.set_ylabel('Mean rank over 220 queries\n(1 = shortest path)')
cx.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=INK, label='Deterministic'), plt.Rectangle((0, 0), 1, 1, fc=BLUE, label='Lateral scheme (L)'),
                   plt.Rectangle((0, 0), 1, 1, fc=ORANGE, label='Circular scheme (C)')], loc='upper left', frameon=False, fontsize=6.5)
cx.set_title('(c)', loc='left', fontweight='bold', fontsize=9); clean(cx)
save(fig, 'fig_res_overall')
print('ok')
