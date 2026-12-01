#!/bin/bash
# Regenerates every table and figure of the revised article from the published per-run CSV files, without
# re-running the optimizers. Usage: bash reproduce_results.sh
# Output: paper_via/revision_r1/datos/ (JSON with all numbers, LaTeX table bodies) and paper_via/revision_r1/Figures/.
set -e
cd "$(dirname "$0")"
S=paper_via/revision_r1/scripts; D=paper_via/revision_r1/datos; mkdir -p "$D" paper_via/revision_r1/Figures
echo "== 1. data integrity";            python3 revision_robotics/validar_datos.py
echo "== 2. exact collision tests";     python3 revision_robotics/tests/test_colision_exacta.py > /dev/null && echo OK
echo "== 3. statistics";                python3 $S/make_cost_fmt.py
python3 $S/stats_r1.py $D/stats_r1.json
python3 $S/modelo_mixto_r1.py $D/mixto_r1.json > $D/mixto_r1.txt
python3 $S/bootstrap_mapas_r1.py $D/bootstrap_mapas_r1.json > $D/bootstrap_mapas_r1.txt
python3 revision_robotics/analizar_controles.py > $D/controles_r1.txt
python3 revision_robotics/analizar_semillas_r1.py > $D/semillas_r1.txt
echo "== 4. tables";                    python3 $S/tablas_r1.py $D/stats_r1.json > $D/tablas_r1.tex
python3 $S/sens_r1.py $D/sens_r1.json > $D/sens_tabla.tex
echo "== 5. figures";                   python3 $S/figs_r1.py; python3 $S/fig_vs_astar_r1.py
if ls benchmark/data/maps/*.map > /dev/null 2>&1; then
    python3 $S/repro_rutas_r1.py && python3 $S/fig_groups_r1.py
else
    echo "fig_res_groups needs the maps: run 'python3 fetch_maps.py' first"
fi
echo "done: $D and paper_via/revision_r1/Figures"
