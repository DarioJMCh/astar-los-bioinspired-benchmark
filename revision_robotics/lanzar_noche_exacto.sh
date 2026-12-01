#!/bin/bash
# Revisión Robotics: todas las campañas con la comprobación EXACTA de colisiones (R2-5). ~8 h estimadas.
# Cada paso retoma donde quedó si se corta (salvo rehacer_v8_exacto, que reescribe su CSV).
# NO incluye la medición de CPU: esa va aparte, secuencial y con la máquina sin carga.
cd "$(dirname "$0")"
echo "=== INICIO $(date)"
echo ">>> [1/6] V8 lateral + standalone exacto $(date +%H:%M)";  python3 rehacer_v8_exacto.py --reps 3 2>&1 | grep --line-buffered -v Axes3D
echo ">>> [2/6] V9 circular exacto $(date +%H:%M)";              python3 circular_revision.py campana --exacto 2>&1 | grep --line-buffered -v Axes3D
echo ">>> [3/6] semilla LOS lateral exacto $(date +%H:%M)";      python3 semilla_los_lateral.py --exacto 2>&1 | grep --line-buffered -v Axes3D
echo ">>> [4/6] semilla LOS circular exacto $(date +%H:%M)";     python3 circular_revision.py semilla_los --exacto 2>&1 | grep --line-buffered -v Axes3D
echo ">>> [5/6] presupuesto 10x lateral exacto $(date +%H:%M)";  python3 presupuesto_10x_lateral.py --exacto 2>&1 | grep --line-buffered -v Axes3D
echo ">>> [6/6] presupuesto 10x circular exacto $(date +%H:%M)"; python3 circular_revision.py presupuesto --exacto 2>&1 | grep --line-buffered -v Axes3D
echo "=== FIN $(date)"
