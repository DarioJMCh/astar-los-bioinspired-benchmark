#!/bin/bash
# Espera a que termine E4-A (semilla circular, muestreo), luego E6-A (presupuesto circular, muestreo) y luego la tanda B.
cd "$(dirname "$0")"
while pgrep -f "circular_revision.py semilla_los$" >/dev/null; do sleep 60; done
echo ">>> E6-A presupuesto circular (muestreo) $(date +%H:%M)"
python3 circular_revision.py presupuesto 2>&1 | grep --line-buffered -v Axes3D
./lanzar_noche_exacto.sh
