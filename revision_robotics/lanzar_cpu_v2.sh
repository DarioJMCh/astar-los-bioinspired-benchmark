#!/bin/bash
# Espera a que terminen los controles y lanza la medición de CPU con protocolo único, sola en la máquina.
cd "$(dirname "$0")"
while pgrep -f "controles_r1.py --procs" >/dev/null; do sleep 20; done
sleep 30
nohup taskset -c 2 python3 medir_cpu_v2.py > log_cpu_v2.txt 2>&1
