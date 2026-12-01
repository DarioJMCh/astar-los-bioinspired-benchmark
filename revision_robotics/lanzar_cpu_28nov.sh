#!/bin/bash
# E7 (R1-3/R2-3): CPU secuencial en las 220 consultas, A (muestreo) y luego B (exacto), un solo núcleo, máquina libre.
cd "$(dirname "$0")"
echo "=== INICIO $(date)"
echo ">>> E7-A CPU muestreo $(date +%H:%M)"; taskset -c 2 python3 medir_cpu_220.py 2>&1 | grep --line-buffered -v Axes3D
echo ">>> E7-B CPU exacto $(date +%H:%M)";   taskset -c 2 python3 medir_cpu_220.py --exacto 2>&1 | grep --line-buffered -v Axes3D
echo "=== FIN $(date)"
