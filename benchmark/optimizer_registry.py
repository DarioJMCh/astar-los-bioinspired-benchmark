#!/usr/bin/env python3
"""
REGISTRO UNICO de optimizadores.

Defecto que esto corrige
------------------------
La lista de nueve optimizadores estaba escrita a mano en seis sitios distintos:
`planners.OPTIMIZER_NAMES`, `planners.optimizer_hyperparameters`,
`calibrate_timing.py`, `calibrate_timing_v2.py`, `tests/test_stable_seed.py` y
`tests/test_path_reproducibility.py`. Peor: `planners` seguia incluyendo **ACO**
mientras el protocolo principal usa **ACO-R**, de modo que dos partes del mismo
codigo discrepaban sobre que se esta evaluando.

Aqui hay UNA definicion. Todo lo demas la importa.
`tests/test_optimizer_registry.py` falla si reaparece una lista paralela.

Politica
--------
`ACO-R` sustituye a `ACO` en el analisis principal porque la implementacion
original calcula la desviacion como la norma euclidiana del vector completo en
lugar de por dimension. `ACO` se conserva como SUPLEMENTARIO para poder reportar
ambos por separado.
"""

from __future__ import annotations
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

# ── analisis principal: nueve metodos, con ACO-R y SIN ACO ───────────────────
PRINCIPAL_OPTIMIZERS: tuple[str, ...] = (
    'PSO',
    'DE/rand/1',
    'DE/best/1',
    'DE/curr-to-best',
    'GWO',
    'ACO-R',
    'GA',
    'WOA',
    'SSA',
)

# ── suplementario: la implementacion original, solo para contraste ───────────
SUPPLEMENTARY_OPTIMIZERS: tuple[str, ...] = ('ACO',)

ALL_OPTIMIZERS: tuple[str, ...] = PRINCIPAL_OPTIMIZERS + SUPPLEMENTARY_OPTIMIZERS

# Las dos lineas base deterministas que reciben el mismo post-procesamiento.
BASE_NAMES: tuple[str, ...] = ('A*+LOS', 'Dijkstra+LOS')

# Las cinco bases que `planners.baselines()` computa.
ALL_BASELINES: tuple[str, ...] = ('A*', 'Dijkstra', 'A*+LOS', 'Dijkstra+LOS',
                                  'Theta*')

REGISTRY_NOTE = (
    'ACO-R sustituye a ACO en el analisis principal; ACO es suplementario. '
    'Definicion unica en optimizer_registry.py.'
)


def n_principal() -> int:
    return len(PRINCIPAL_OPTIMIZERS)


def is_principal(name: str) -> bool:
    return name in PRINCIPAL_OPTIMIZERS


def check_list(names, where: str = '') -> None:
    """
    Falla si `names` no es exactamente el conjunto principal. Lo usan los
    scripts para negarse a arrancar con una lista divergente.
    """
    got = tuple(names)
    if got != PRINCIPAL_OPTIMIZERS:
        raise ValueError(
            f'lista de optimizadores divergente{" en " + where if where else ""}: '
            f'{got!r} != {PRINCIPAL_OPTIMIZERS!r}. '
            'Importa PRINCIPAL_OPTIMIZERS de optimizer_registry.')
