"""Revisión 1: dentro de cada \\rev{...} del .tex, envuelve \\cite, \\ref, \\eqref y las fórmulas $...$ en \\mbox{}
para que \\hl (soul) las acepte. Idempotente. Uso: python3 proteger_rev.py archivo.tex"""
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
import re, sys
p = sys.argv[1]; s = open(p).read()

def proteger(t):
    t = re.sub(r'(?<!\\mbox\{)(\\(?:cite|ref|eqref)\{[^}]*\})', r'\\mbox{\1}', t)
    out = []; i = 0
    while i < len(t):
        if t[i] == '$' and (i == 0 or t[i-1] != '\\'):
            j = t.index('$', i + 1)
            frag = t[i:j+1]
            pre = ''.join(out)
            out.append(frag if pre.endswith('\\mbox{') else '\\mbox{' + frag + '}')
            i = j + 1
        else:
            out.append(t[i]); i += 1
    return ''.join(out)

res = []; i = 0
while True:
    j = s.find('\\rev{', i)
    if j < 0: res.append(s[i:]); break
    k = j + 5; depth = 1
    while depth:
        depth += {'{': 1, '}': -1}.get(s[k], 0); k += 1
    res.append(s[i:j]); res.append('\\rev{' + proteger(s[j+5:k-1]) + '}'); i = k
open(p, 'w').write(''.join(res)); print('ok')
