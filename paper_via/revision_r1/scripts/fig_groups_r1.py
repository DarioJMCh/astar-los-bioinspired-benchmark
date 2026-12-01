"""Revisión 1 (copia con la comprobación EXACTA de colisiones y Theta*; el original no se modifica).
(EN, paper del tutor) fig_res_groups: los 22 mapas en 4 grupos, con un mapa representativo por grupo.
Fila superior: rutas de la consulta q0 (repetición 0) en el mapa representativo, reproducidas con la misma
semilla de la campaña (repro_rutas_representativas.py; longitudes idénticas a los CSV).
Fila inferior: para cada grupo, mediana sobre sus mapas del exceso de la longitud media de cada enfoque
frente a A*+LOS (%), enfoques ordenados de menor a mayor; color = método, marcador = esquema.
Solo lee CSV y el JSON de rutas reproducidas."""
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
sys.path.insert(0, ROOT + '/benchmark')
import movingai

T = ROOT + '/'
OUT = T + 'paper_via/revision_r1/Figures/fig_res_groups'
import os; os.makedirs(os.path.dirname(OUT), exist_ok=True)
V8 = list(csv.DictReader(open(T + 'revision_robotics/pruebas_v2_long_exacto_acoc.csv')))
V9 = list(csv.DictReader(open(T + 'revision_robotics/circular_campana_exacto_v9fmt_acoc.csv')))
QS = {(q['map'], q['q']): q for q in json.load(open(T + 'via_v8/results/consultas_22mapas.json'))}
RUT = json.load(open(T + 'paper_via/revision_r1/datos/rutas_representativas_r1.json'))

GROUPS = [('Street maps', ['Milan_2_512', 'Sydney_0_512', 'Sydney_1_512', 'Denver_0_512', 'Paris_0_1024'], 'Sydney_1_512'),
          ("Baldur's Gate II maps", ['AR0502SR', 'AR0302SR', 'AR0016SR', 'AR0701SR', 'AR0015SR', 'AR0704SR', 'AR0309SR', 'AR0604SR'], 'AR0704SR'),
          ('Small Dragon Age maps', ['lak104d', 'den407d', 'den201d', 'den403d', 'lgt101d'], 'den407d'),
          ('Medium Dragon Age maps', ['lak519d', 'arena2', 'lak505d', 'brc503d'], 'lak519d')]
ALG = ['DE/rand/1', 'DE/best/1', 'DE/curr-to-best', 'PSO', 'GA', 'ACO', 'GWO', 'WOA', 'SSA', 'PR']
LAB = {'DE/rand/1': 'DE/rand/1', 'DE/best/1': 'DE/best/1', 'DE/curr-to-best': 'DE/current-to-best/1', 'PSO': 'PSO',
       'GA': 'GA', 'ACO': 'ACO-R', 'GWO': 'GWO', 'WOA': 'WOA', 'SSA': 'SSA', 'PR': 'Pointwise refinement',
       'A*': 'A*', 'A*+LOS': 'A*+LOS', 'Theta*': 'Theta*'}
COLOR = {'A*': '#8a8a8a', 'A*+LOS': '#111111', 'Theta*': '#7a5af5', 'PR': '#5b5b5b',
         'DE/rand/1': '#2a78d6', 'DE/best/1': '#6250d6', 'DE/curr-to-best': '#e34948', 'PSO': '#eda100',
         'GA': '#008300', 'ACO': '#9a6b3f', 'GWO': '#eb6834', 'WOA': '#1baf7a', 'SSA': '#e87ba4'}
MARK = {'det': 's', 'lat': '^', 'cir': 'o'}

# ---------- longitud media por mapa (igual que fig_res_per_map) ----------
L = collections.defaultdict(list)
for r in V8:
    m = r['method']
    if m.startswith('BIO_SOLO'): continue
    key = ('det', m) if m in ('A*', 'A*+LOS') else ('lat', 'PR') if m == 'A*+descenso' else ('lat', m.split(':')[1])
    if r['feasible'] == '1': L[(key, r['map'], r['query'])].append(float(r['length']))
for r in V9:
    key = ('cir', 'PR' if r['metodo'] == 'descenso' else r['metodo'])
    if r['factible'] == '1': L[(key, r['map'], r['query'])].append(float(r['L_podada']))

import os
_TH = ROOT + '/revision_robotics/theta_220_exacto.csv'
HAS_TH = os.path.exists(_TH)
if HAS_TH:
    for r in csv.DictReader(open(_TH)):
        if r['metodo'] == 'Theta*' and r['feasible'] == '1': L[(('det', 'Theta*'), r['map'], r['query'])].append(float(r['length']))
KEYS = [('det', 'A*'), ('det', 'A*+LOS')] + ([('det', 'Theta*')] if HAS_TH else []) + [('lat', a) for a in ALG] + [('cir', a) for a in ALG]
MAPS = list(dict.fromkeys(r['map'] for r in V8))
mean = {}
for mp in MAPS:
    qs = sorted({q for (k, m2, q) in L if m2 == mp and k == ('det', 'A*')}, key=int)
    for k in KEYS:
        mean[(k, mp)] = float(np.mean([np.mean(L[(k, mp, q)]) for q in qs]))
exc = {(k, mp): 100 * (mean[(k, mp)] / mean[(('det', 'A*+LOS'), mp)] - 1) for k in KEYS for mp in MAPS}

# ---------- figura ----------
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.edgecolor': '#555555', 'axes.linewidth': 0.5})
# maquetación manual en pulgadas para eliminar espacios muertos
FW = 7.2; LM, RM, CG = 0.10, 0.05, 0.12
CW = (FW - LM - RM - 3 * CG) / 4
ASP_MAP, ASP_ZOOM = 0.85, 1.4                      # ancho/alto de las ventanas de mapa y de detalle
H_LEG, H_T1, H_MAP, H_T2, H_ZOOM, H_T3, H_RANK, H_XL, H_LEG2 = 0.40, 0.30, CW / ASP_MAP, 0.17, CW / ASP_ZOOM, 0.20, 2.25, 0.36, 0.55
FH = H_LEG + H_T1 + H_MAP + H_T2 + H_ZOOM + H_T3 + H_RANK + H_XL + H_LEG2
fig = plt.figure(figsize=(FW, FH))
def _box(j, ytop, h):
    return fig.add_axes([(LM + j * (CW + CG)) / FW, (FH - ytop - h) / FH, CW / FW, h / FH])
Y_MAP = H_LEG + H_T1; Y_ZOOM = Y_MAP + H_MAP + H_T2; Y_RANK = Y_ZOOM + H_ZOOM + H_T3
OBST = plt.get_cmap('Greys')(1 / 1.6)
ROUTES = [('A*', COLOR['A*'], '-', 2.2, 'A*'), ('A*+LOS', COLOR['A*+LOS'], '-', 1.1, 'A*+LOS'),
          ('BIO@A*:DE/best/1', COLOR['DE/best/1'], (0, (4, 1.5)), 1.0, 'DE/best/1 (lateral)'),
          ('CIR:DE/curr-to-best', COLOR['DE/curr-to-best'], '-', 1.0, 'DE/current-to-best/1 (circular)'),
          ('CIR:descenso', COLOR['PR'], (0, (1, 1)), 1.0, 'Pointwise refinement (circular)')]
summary = {}
for j, (gname, gmaps, rep) in enumerate(GROUPS):
    # --- rutas en el mapa representativo
    ax = _box(j, Y_MAP, H_MAP); ax.set_facecolor(OBST)
    q = QS[(rep + '.map', 0)]
    occ = movingai.load_map(q['map_path'])
    H, W = occ.shape
    ax.imshow(occ, cmap='Greys', vmin=0, vmax=1.6, origin='upper', extent=(0, W, H, 0), interpolation='nearest')
    allP = []
    for key, c, ls, lw, _ in ROUTES:
        P = np.array(RUT[rep + '.map'][key]['P']); allP.append(P)
        ax.plot(P[:, 0], P[:, 1], color=c, ls=ls, lw=lw, solid_capstyle='round', zorder=3)
    s, g = allP[0][0], allP[0][-1]
    ax.plot(*s, marker='o', ms=4.5, mfc='white', mec='#111111', mew=0.9, zorder=5)
    ax.plot(*g, marker='*', ms=7, mfc='white', mec='#111111', mew=0.8, zorder=5)
    pts = np.vstack(allP); pad = 0.08 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) + 2
    x0, x1 = pts[:, 0].min() - pad, pts[:, 0].max() + pad; y0, y1 = pts[:, 1].min() - pad, pts[:, 1].max() + pad
    cx, cy, w_, h_ = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if w_ / h_ < ASP_MAP: w_ = h_ * ASP_MAP
    else: h_ = w_ / ASP_MAP
    ax.set_xlim(cx - w_ / 2, cx + w_ / 2); ax.set_ylim(cy + h_ / 2, cy - h_ / 2); ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f'({chr(97 + j)}) {gname}\n{rep} ({len(gmaps)} maps)', fontsize=7, pad=2)
    # --- ampliación donde más se separan A*+LOS y DE/current-to-best/1 circular
    A, B = allP[1], allP[3]
    def _d(p, Q):
        a, b = Q[:-1], Q[1:]; ab = b - a; t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-12), 0, 1)
        return np.min(np.hypot(*(a + t[:, None] * ab - p).T))
    sa = np.vstack([np.linspace(A[i], A[i + 1], 20) for i in range(len(A) - 1)])
    sb = np.vstack([np.linspace(B[i], B[i + 1], 20) for i in range(len(B) - 1)])
    da = np.array([_d(p, B) for p in sa]); db = np.array([_d(p, A) for p in sb])
    c0 = sa[da.argmax()] if da.max() >= db.max() else sb[db.argmax()]
    half = max(6.0, 0.07 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
    zx0, zx1, zy0, zy1 = c0[0] - half * 1.4, c0[0] + half * 1.4, c0[1] - half, c0[1] + half
    ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec='#1f5fbf', lw=0.9, zorder=6))
    zx = _box(j, Y_ZOOM, H_ZOOM); zx.set_facecolor(OBST)
    zx.imshow(occ, cmap='Greys', vmin=0, vmax=1.6, origin='upper', extent=(0, W, H, 0), interpolation='nearest')
    for (key, c, ls, lw, _), P in zip(ROUTES, allP):
        zx.plot(P[:, 0], P[:, 1], color=c, ls=ls, lw=lw * 1.3, solid_capstyle='round', zorder=3)
    zx.set_xlim(zx0, zx1); zx.set_ylim(zy1, zy0); zx.set_xticks([]); zx.set_yticks([])
    for sp in zx.spines.values(): sp.set_edgecolor('#1f5fbf'); sp.set_linewidth(0.9)
    zx.set_title(f'({chr(101 + j)}) detail of ({chr(97 + j)})', fontsize=6.5, pad=2)
    # --- resumen del grupo
    bx = _box(j, Y_RANK, H_RANK)
    med = {k: float(np.median([exc[(k, m + '.map')] for m in gmaps])) for k in KEYS}
    order = sorted(KEYS, key=lambda k: med[k])
    y = np.arange(len(order))
    bx.axvline(0, color='#111111', lw=0.7, zorder=1)
    for yi, k in zip(y, order):
        bx.hlines(yi, 0, med[k], color='#e3e3e3', lw=0.6, zorder=1)
        bx.plot(med[k], yi, marker=MARK[k[0]], ms=4.4, color=COLOR[k[1]], mec='white', mew=0.4, ls='', zorder=3)
    bx.set_ylim(len(order) - 0.4, -0.6); bx.set_yticks([])
    lo = min(med.values()); hi = max(v for k, v in med.items() if k != ('det', 'A*'))
    bx.set_xlim(min(-0.3, lo - 0.3), hi + 0.6)
    ka = med[('det', 'A*')]
    bx.annotate(f'A*: +{ka:.1f}%', xy=(hi + 0.6, len(order) - 1), xytext=(-2, 0), textcoords='offset points',
                ha='right', va='center', fontsize=6, color='#555555')
    bx.tick_params(axis='x', labelsize=6, length=2, pad=1)
    bx.grid(True, axis='x', color='#e3e3e3', lw=0.4); bx.set_axisbelow(True)
    for sp in ('top', 'right', 'left'): bx.spines[sp].set_visible(False)
    best = order[0]
    bx.set_title(f'({chr(105 + j)}) {len(gmaps)} maps', fontsize=6.8, pad=3)
    summary[gname] = dict(rep=rep, maps=gmaps, order=[(k[0], LAB[k[1]], round(med[k], 3)) for k in order])
# eje del recorte de A*: A* se dibuja en el borde derecho
fig.text(0.5, (H_LEG2 + 0.13) / FH, 'Median excess of the mean path length over A*+LOS (%); approaches ordered from shortest (top) to longest (bottom)',
         ha='center', fontsize=7)
h_routes = [Line2D([], [], color=c, ls=ls, lw=max(lw, 1.2), label=lab) for _, c, ls, lw, lab in ROUTES] + \
           [Line2D([], [], marker='o', ms=4.5, mfc='white', mec='#111111', ls='', label='Start'),
            Line2D([], [], marker='*', ms=7, mfc='white', mec='#111111', ls='', label='Goal')]
fig.legend(handles=h_routes, loc='upper center', bbox_to_anchor=(0.5, 1.0 + 0.02 / FH), ncol=4, frameon=False, fontsize=6.3,
           title='Paths of the first query (q0) in (a)–(h)', title_fontsize=6.5, handlelength=2.2, columnspacing=1.2)
h_col = [Patch(facecolor=COLOR[a], label=LAB[a]) for a in ['A*', 'A*+LOS'] + ALG]
fig.legend(handles=h_col, loc='lower left', bbox_to_anchor=(0.06, 0.0), ncol=4, frameon=False, fontsize=6.3,
           title='Method (color) in (i)–(l)', title_fontsize=6.5, handlelength=1.0, columnspacing=0.8)
h_mk = [Line2D([], [], marker=MARK[s], color='#555555', ls='', ms=4.6, label=t)
        for s, t in (('det', 'Deterministic'), ('lat', 'Lateral'), ('cir', 'Circular'))]
fig.legend(handles=h_mk, loc='lower left', bbox_to_anchor=(0.80, 0.0), ncol=1, frameon=False, fontsize=6.3,
           title='Scheme', title_fontsize=6.5)
for ext in ('eps', 'pdf', 'png'):
    fig.savefig(f'{OUT}.{ext}', dpi=300 if ext == 'png' else None)
json.dump(summary, open(sys.argv[1] if len(sys.argv) > 1 else '/dev/null', 'w'), indent=1)
for gname, d in summary.items():
    print(gname, d['rep'], d['order'][:4], 'LOS pos', [i for i, x in enumerate(d['order']) if x[1] == 'A*+LOS'][0] + 1)
