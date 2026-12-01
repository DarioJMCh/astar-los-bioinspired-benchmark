"""
Cargador del banco de pruebas estandarizado MovingAI (Sturtevant, 2012).

Formato .map (octile):
    type octile
    height H
    width W
    map
    <H filas de W caracteres>

Caracteres: '.' y 'G' transitables; '@', 'O', 'T' bloqueados;
            'S' (pantano) y 'W' (agua) se tratan como bloqueados, que es la
            convención usada en los resultados publicados sobre estos mapas.

Formato .map.scen (separado por tabuladores):
    version 1
    bucket  map  width  height  start_x  start_y  goal_x  goal_y  optimal_length

`optimal_length` es la longitud óptima del camino en grilla de 8 vecinos
(recto = 1, diagonal = sqrt(2)). Sirve como verificación independiente de la
implementación de A*: A* debe reproducirla exactamente.

Convención de coordenadas: en MovingAI, x = columna e y = fila. El centro de la
celda (x, y) en coordenadas de mundo es (x + 0.5, y + 0.5).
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

import os
import urllib.request
import zipfile
from dataclasses import dataclass

import numpy as np

PASSABLE = frozenset('.G')

BENCHMARK_SETS = {
    'dao':   ('https://movingai.com/benchmarks/dao/dao-map.zip',
              'https://movingai.com/benchmarks/dao/dao-scen.zip'),
    'bg512': ('https://movingai.com/benchmarks/bg512/bg512-map.zip',
              'https://movingai.com/benchmarks/bg512/bg512-scen.zip'),
    'street': ('https://movingai.com/benchmarks/street/street-map.zip',
               'https://movingai.com/benchmarks/street/street-scen.zip'),
}


@dataclass(frozen=True)
class Scenario:
    """Una consulta del banco de pruebas, con su óptimo publicado."""
    bucket: int
    map_name: str
    width: int
    height: int
    start_x: int
    start_y: int
    goal_x: int
    goal_y: int
    optimal_length: float

    @property
    def start_world(self) -> np.ndarray:
        return np.array([self.start_x + 0.5, self.start_y + 0.5], dtype=float)

    @property
    def goal_world(self) -> np.ndarray:
        return np.array([self.goal_x + 0.5, self.goal_y + 0.5], dtype=float)


def load_map(path: str) -> np.ndarray:
    if not _os_root.path.isabs(path):
        path = _os_root.path.join(ROOT, path)
    """Devuelve una matriz booleana (filas x columnas); True = obstáculo."""
    with open(path, 'r') as fh:
        lines = fh.read().split('\n')

    header = {}
    body_at = None
    for i, line in enumerate(lines[:8]):
        token = line.strip().split()
        if not token:
            continue
        if token[0] == 'map':
            body_at = i + 1
            break
        if len(token) >= 2:
            header[token[0]] = token[1]

    if body_at is None:
        raise ValueError(f'{path}: no se encontró la marca "map" en la cabecera')

    height = int(header['height'])
    width = int(header['width'])

    grid = np.ones((height, width), dtype=bool)
    for r in range(height):
        row = lines[body_at + r]
        if len(row) < width:
            raise ValueError(f'{path}: fila {r} tiene {len(row)} caracteres, se esperaban {width}')
        grid[r] = [ch not in PASSABLE for ch in row[:width]]
    return grid


def load_scenarios(path: str) -> list[Scenario]:
    """Lee un archivo .map.scen completo."""
    out = []
    with open(path, 'r') as fh:
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 9:
                continue
            try:
                out.append(Scenario(
                    bucket=int(parts[0]), map_name=parts[1],
                    width=int(parts[2]), height=int(parts[3]),
                    start_x=int(parts[4]), start_y=int(parts[5]),
                    goal_x=int(parts[6]), goal_y=int(parts[7]),
                    optimal_length=float(parts[8]),
                ))
            except ValueError:
                continue          # la línea "version 1"
    return out


def occupancy(grid: np.ndarray) -> float:
    """Fracción de celdas bloqueadas."""
    return float(grid.mean())


def download(which: str, dest: str) -> tuple[str, str]:
    """Descarga y descomprime un conjunto del banco. Devuelve (dir_maps, dir_scen)."""
    if which not in BENCHMARK_SETS:
        raise KeyError(f'conjunto desconocido: {which}. Opciones: {sorted(BENCHMARK_SETS)}')
    map_url, scen_url = BENCHMARK_SETS[which]
    maps_dir = os.path.join(dest, 'maps')
    scen_dir = os.path.join(dest, 'scen')
    os.makedirs(dest, exist_ok=True)

    for url, target in ((map_url, maps_dir), (scen_url, scen_dir)):
        archive = os.path.join(dest, os.path.basename(url))
        if not os.path.exists(archive):
            print(f'  descargando {url}')
            urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
    return maps_dir, scen_dir
