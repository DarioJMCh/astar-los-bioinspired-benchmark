"""Piezas comunes de las pruebas V9 (etapa circular). No cambia el comportamiento de circulo.py/opt9.py:
solo añade el registro del mejor coste por generación (curva de presupuesto) y el cambio de G por tarea."""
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
import zlib, numpy as np
import circulo as C
import opt9

class ProblemaCurva(C.Problema):
    """Igual que Problema, pero guarda el mejor coste alcanzado tras cada llamada (= cada generación)."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k); self.curva = []; self.nfe = 0
    def coste(self, U):
        f = super().coste(U); self.nfe += len(U)
        b = float(f.min()); self.curva.append(b if not self.curva else min(b, self.curva[-1])); return f

def correr(geo, s, g, cen, radio, metodo, semilla_txt, NP=None, G=150):
    """Una corrida: devuelve fila base (sin identificadores) y la curva."""
    pb = ProblemaCurva(geo, s, g, cen, radio); k = pb.k
    if metodo == 'descenso':
        U, sw = C.descenso(pb); extra = dict(sweeps=sw); NP_ = ''
    else:
        NP_ = NP if NP else 10 * k
        opt9.G = G
        rng = np.random.default_rng(zlib.adler32(semilla_txt.encode())); U = opt9.OPT9[metodo](pb, NP_, rng); extra = {}
    P = pb.decode(U[None])[0]; L, v = geo.evalua(P[None]); P2 = C.poda(geo, P); L2, v2 = geo.evalua(P2[None])
    seed_L = geo.evalua(np.vstack([s, cen, g])[None])[0][0]
    fila = dict(k=k, NP=NP_, G=G if metodo != 'descenso' else '', nfe=pb.nfe, L_semilla_DP=round(float(seed_L), 4), L_opt=round(float(L[0]), 4),
                factible=int(v2[0] == 0), L_podada=round(float(L2[0]), 4), nodos_antes=len(P) - 2, nodos_despues=len(P2) - 2, **extra)
    return fila, P2, pb.curva
