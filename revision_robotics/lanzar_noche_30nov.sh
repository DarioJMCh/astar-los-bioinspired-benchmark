#!/bin/bash
# Auditoría externa (puntos 4.1 y 4.3): campaña de semillas nuevas (paralela) y, desde las 22:00 y con la máquina libre,
# CPU con la comprobación exacta v1 (un solo núcleo). Cada paso retoma si se corta.
cd "$(dirname "$0")"
echo ">>> semillas_r1 $(date +%H:%M)"; python3 semillas_r1.py --procs 15 2>&1 | grep --line-buffered -v Axes3D
while [ "$(date +%H%M)" -lt 2200 ] && [ "$(date +%H%M)" -gt 0600 ]; do sleep 60; done
echo ">>> CPU v1 $(date +%H:%M)"; taskset -c 2 python3 medir_cpu_v1.py 2>&1 | grep --line-buffered -v Axes3D
echo ">>> FIN CADENA $(date +%H:%M)"
