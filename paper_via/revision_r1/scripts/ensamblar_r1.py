"""Revisión 1: ensambla r1/template.tex. Inserta r1/seccion5_r1.tex (con las tablas de datos/tablas_r1.tex, cada fila de
datos resaltada) en lugar de la sección de Resultados, copia las figuras nuevas a r1/Figures y protege los \\rev{}.
Se puede repetir: siempre reemplaza desde '\\section{Results and Discussion}' hasta '\\section{Conclusions}'."""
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
import os, re, shutil, subprocess
B = ROOT + '/paper_via/revision_r1/'
tex = open(B + 'r1/template.tex').read()
sec = open(B + 'r1/seccion5_r1.tex').read()
tabs = open(B + 'datos/tablas_r1.tex').read()
bloques = {}
for m in re.finditer(r'% ---- tab:(\S+)\n(.*?)(?=\n% ---- tab:|\Z)', tabs, re.S):
    filas = []
    for ln in m.group(2).strip().splitlines():
        filas.append(ln if ln.startswith('\\midrule') else '\\rowcolor{yellow!45}' + ln)
    while filas and filas[-1].startswith('\\midrule'): filas.pop()
    bloques[m.group(1)] = '\n'.join(filas)
if os.path.exists(B + 'datos/sens_tabla.tex'):
    bloques['res_sensitivity'] = open(B + 'datos/sens_tabla.tex').read().strip()
for k, v in bloques.items():
    sec = sec.replace(f'%%TAB:{k}%%', v)
assert '%%TAB:' not in sec, re.findall(r'%%TAB:\S+%%', sec)
i0 = tex.index('\\section{Results and Discussion}'); i1 = tex.index('\\section{Conclusions}')
tex = tex[:i0] + sec.rstrip() + '\n\n' + tex[i1:]
open(B + 'r1/template.tex', 'w').write(tex)
for f in os.listdir(B + 'Figures'):
    if f.endswith('.eps'): shutil.copy2(B + 'Figures/' + f, B + 'r1/Figures/' + f)
if os.path.exists(B + 'r1/Figures/fig_res_convergence.eps'): os.remove(B + 'r1/Figures/fig_res_convergence.eps')
subprocess.run(['python3', B + 'scripts/proteger_rev.py', B + 'r1/template.tex'], check=True)
t = open(B + 'r1/template.tex').read()
print('marcadores pendientes:', re.findall(r'@@[A-Z_]+@@', t))
