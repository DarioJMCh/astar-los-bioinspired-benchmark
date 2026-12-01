# A*+LOS vs. bio-inspired metaheuristics for grid path planning

Code and per-run results for the article

> D. Mendoza-Chipantasi and J. Zambrano-Abad, *Balancing Path Quality and Computational Cost: A Comparative
> Evaluation of A\*+LOS, Bio-Inspired Metaheuristics, and Hybrid Approaches for Mobile Robot Path Planning*,
> submitted to *Robotics* (MDPI), manuscript robotics-4736773 (under review).

The study compares A\* with line-of-sight post-processing (A\*+LOS), Theta\*, nine bio-inspired optimizers
(DE/rand/1, DE/best/1, DE/current-to-best/1, PSO, GA, ACO-R, GWO, WOA, SSA) and a deterministic pointwise
refinement on 220 queries from 22 Moving AI maps, in a standalone configuration and as refiners of an A\* seed
(lateral and circular schemes), together with refinement of the A\*+LOS path and a budget-scaling experiment.

Code comments and some identifiers are in Spanish. Method names map as follows:
`descenso` / `A*+descenso` = deterministic pointwise refinement; `BIO@A*` = A\*-initialized (lateral);
`BIO_SOLO` = standalone; `BIO@LOS` = refinement of the A\*+LOS path; `DE/curr-to-best` = DE/current-to-best/1;
`ACO` = ACO-R; `semilla` = seed; `exacto` = exact collision check; `muestreo` = sampled collision check.

## Requirements

Python 3.10 with the packages in `requirements.txt` (the results were produced with Python 3.10.12,
NumPy 2.2.6, SciPy 1.15.3 and Matplotlib 3.10.9 on Ubuntu 22.04).

```bash
pip install -r requirements.txt
python3 fetch_maps.py      # downloads the Moving AI sets and checks the SHA-256 of the 22 maps
```

## Quick check (no simulations)

```bash
bash reproduce_results.sh   # validates the CSV files, runs the collision tests and regenerates all tables and figures
```

The maps are not redistributed here; `fetch_maps.py` downloads them from <https://movingai.com/benchmarks/>.
All scripts locate the repository root through the `.via_root` marker (or the `VIA_ROOT` environment variable).

## Collision check

The submitted version evaluated feasibility by sampling each segment every 0.2 cell widths. The revised version
uses an **exact** check (`revision_robotics/exacto.py`): each segment is split where it crosses the grid lines and
every sub-segment is assigned to the cell that contains its midpoint; touching a cell edge or vertex is not a
collision. `exacto.activar()` replaces the sampled check in memory, so every experiment can be run with either check.
Files whose name ends in `_exacto` were produced with the exact check (version B); the others with the sampled
check (version A). With the check switched off, the replicas reproduce the original campaigns run by run.

`exacto_v2.py` (used by `medir_cpu_v2.py`) fixes three details found in an external audit: a sub-segment lying
exactly on a grid line collides only if the cells on **both** sides are occupied (version 1 assigned it to the cell
below/left of the line); a single geometric tolerance of 1e-9 cell widths; and an idempotent `activar()`. The
campaigns were run with `exacto.py`. The CPU times of the article come from `medir_cpu_v1.py`, which times
repetition 0 of every measured method with the same `exacto.py` as the campaigns; `comparar_cpu_v2.py cpu_v1.csv`
confirms that all 7480 timed paths have the same length as in the campaigns. The 7480 timed runs (34 method-scheme groups x 220 queries) include,
as a control, the scalar-sigma ACO-R of the submitted version (`ACO` rows); the article reports the canonical ACO-R
(`ACOc` rows), and the statistics scripts select it. `medir_cpu_v2.py` (same protocol with
`exacto_v2.py`, `cpu_v2.csv`) is kept as a check of the grid-line rule: 7452 of the 7480 paths are identical, and the
other 28 (circular scheme and A\*+LOS refinement) differ by a median of 0.03% and at most 0.51%. Version 1 is
conservative: it may reject a path that runs along an obstacle edge, but never accepts one that penetrates an
occupied cell. Version 1 also uses two tolerances: its scalar segment test (`seg_hit`) can flag a segment that
passes exactly through a grid vertex, with zero length inside the occupied cell (`inside_len` = 0). This happened in
61 of the 39 600 solutions recorded in `presupuesto_10x_lateral_exacto.csv`, all at four or more times the main
budget; they are counted as infeasible, and counting them as feasible leaves every reported median unchanged
(`validar_datos.py` expects exactly these 61). `exacto_v2.py` uses a single tolerance and accepts them.
`tests/test_colision_exacta.py` also checks that a zero-length segment inside an occupied cell cannot hide a
collision at path level (start and goal are free, so the point receives a segment of positive length).
`tests/test_colision_exacta.py`
covers edges, vertices, seams between occupied cells, degenerate segments and the map border.

### Seeds

Seeds are the Adler-32 checksum of `map|query|level|algorithm|rep` (circular: `map|query|algorithm|rep`). Adler-32 is
not designed to spread similar strings: of the 5940 seeds of the standalone, lateral and circular configurations,
5596, 5572 and 5237 are distinct, and 686, 732 and 1344 runs share their seed with at least one run of a **different**
query; no two runs of the same query share a seed. The historical seed scheme is kept so that the published CSV files remain reproducible.
`semillas_r1.py` reruns DE/best/1, DE/current-to-best/1, PSO and ACO-R in both A\*-initialized schemes (220 queries x 3
repetitions, 5280 runs) with all-distinct seeds from `numpy.random.SeedSequence` fed with a SHA-256 hash of
`map|query|scheme|method|rep|semillas_r1` (`semillas_r1.csv`). `analizar_semillas_r1.py` compares them with the main runs:
every median L/L_LOS changes by at most 0.08%, no paired difference is significant (p >= 0.07), and the comparisons
with A\*+LOS lead to the same conclusions (`analizar_semillas_r1.txt`; also run by `reproduce_results.sh`).

### Implementation variants

* **ACO-R in the revised article is the canonical formulation** (Socha and Dorigo, 2008): one standard deviation per
  component, `xi * sum_e |x_e - x_l| / (NP - 1)`. The submitted version used one scalar standard deviation per sampled
  solution (mean Euclidean distance to the archive), which is what `algorithms_v5.ACO` and `opt9.aco` still implement.
  The canonical step is defined in `controles_r1.py` (`make_step`, `aco_canon`) and activated at run time, without
  editing those modules. `aco_canonico_campanas.py` reruns every ACO-R run of the article (lateral, standalone,
  circular and both A\*+LOS refinements) with the same seeds (`acoc_*.csv`), and `fusionar_acoc.py` writes the
  `*_acoc.csv` files that the statistics and figures read, checking every length against `controles_r1.csv`.
* Circular DE (`opt9.de`) draws donor indices with replacement; the lateral DE (`algorithms_v5.DE`) uses distinct
  donors. `controles_r1.py` also runs circular DE with distinct donors and the same seeds (`controles_r1.csv`,
  analysed by `analizar_controles.py`); the median length changed by at most 0.03 %.
* The `nfe` column is the nominal budget N(G+1); the GA adds 14 evaluations per partial reinitialization.

## Layout

| Path | Content |
|---|---|
| `benchmark/` | Map loading (`movingai.py`), A\*, A\*+LOS and Theta\* (`planners.py`) |
| `ros2_ws/src/path_planning_sim/path_planning_sim/` | Optimizers, lateral domain and pointwise refinement (`algorithms_v5`–`v8`) |
| `via_v8/pruebas_v2.py` | Standalone, lateral and deterministic campaign (12 540 runs) |
| `via_v9_circulo/` | Circular scheme (`circulo.py`, `opt9.py`) and its campaign (`campana_v9.py`) |
| `revision_robotics/` | Exact check, all revision experiments, CPU measurements, A-vs-B comparison |
| `paper_via/revision_r1/scripts/` | Statistics and figures of the revised article |
| `via_v8/results/consultas_22mapas.json` | The 220 queries (start, goal, map) |

## Reproducing the results

Each script documents its usage in its docstring. Seeds are derived from the Adler-32 checksum of
`map|query|level|algorithm|rep`, so every stochastic run is reproducible.

| Article item | Script | Output |
|---|---|---|
| Lateral + standalone + A\*, A\*+LOS (exact) | `revision_robotics/rehacer_v8_exacto.py` | `pruebas_v2_long_exacto.csv` |
| Circular scheme (exact) | `revision_robotics/circular_revision.py campana --exacto` | `circular_campana_exacto.csv` |
| Refinement of the A\*+LOS path | `semilla_los_lateral.py --exacto`, `circular_revision.py semilla_los --exacto` | `semilla_los_lateral_exacto.csv`, `circular_semilla_los_exacto.csv` |
| Budget scaling (1×–10×) | `presupuesto_10x_lateral.py --exacto`, `circular_revision.py presupuesto --exacto` | `presupuesto_10x_lateral_exacto.csv`, `circular_presupuesto_exacto.csv` |
| Theta\* | `theta_220.py --exacto` | `theta_220_exacto.csv` |
| Sequential CPU time, 220 queries (**used in the article**) | `taskset -c 2 python3 medir_cpu_v1.py` (one protocol for all methods, same collision check as the campaigns) | `cpu_v1.csv` |
| Same protocol with `exacto_v2.py` (check of the grid-line rule) | `taskset -c 2 python3 medir_cpu_v2.py` | `cpu_v2.csv` |
| Earlier CPU measurements (superseded) | `medir_cpu_220.py --exacto`, `cpu_extra_220.py` | `cpu_220_exacto.csv`, `cpu_extra_220_exacto.csv` |
| Canonical DE and ACO-R controls | `controles_r1.py`, then `analizar_controles.py` | `controles_r1.csv` |
| Canonical ACO-R in every experiment (**used in the article**) | `aco_canonico_campanas.py`, then `fusionar_acoc.py` | `acoc_*.csv`, `*_exacto_acoc.csv` |
| Map-clustered bootstrap | `paper_via/revision_r1/scripts/bootstrap_mapas_r1.py out.json` | JSON |
| Data integrity | `validar_datos.py` | row counts, unique keys, CPU-run lengths (`cpu_v1.csv`: 7480/7480 identical) |
| Parameter sensitivity (11 000 runs) | `sensibilidad_exacto.py`, then `paper_via/revision_r1/scripts/sens_r1.py out.json` | `sensibilidad_exacto.csv` (`..._preliminar_rep1_rep2.csv`: 17 runs of an aborted 3-repetition attempt, not used) |
| Run-level linear mixed models | `paper_via/revision_r1/scripts/modelo_mixto_r1.py out.json` | JSON |
| Seeds and circular refinement sweeps | `complementos_exacto.py` | `complementos_exacto.csv` |
| Sampled vs exact comparison | `comparar_A_vs_B.py` | `comparacion_A_vs_B.txt` |
| Corner cutting under the sampled check | `colision_exacta.py` | `colision_exacta_deterministas.csv` |
| All numbers in the Results section | `paper_via/revision_r1/scripts/stats_r1.py out.json` | JSON |
| Figures of the Results section | `make_cost_fmt.py`, then `figs_r1.py`, `fig_groups_r1.py`, `fig_vs_astar_r1.py` | `paper_via/revision_r1/Figures/` |

Campaigns use all available processors (`multiprocessing`); CPU times are measured separately in a single
process pinned to one performance core (`taskset -c 2`, Intel Core i7-13620H). In `medir_cpu_v1.py` (and `medir_cpu_v2.py`) the timer covers
everything that depends on the query (A\* once, LOS post-processing of that same path, seed, domain, search and final
waypoint removal) and excludes map loading; the order of the methods rotates from one query to the next. 

### Which files feed which manuscript

| Manuscript | Collision check | Files |
|---|---|---|
| Submitted version | sampled (A) | `via_v8/results/pruebas_v2_long.csv`, `via_v9_circulo/resultados_v9_completo.csv`, `revision_robotics/*.csv` without `_exacto` |
| Revised version | exact (B) | `revision_robotics/*_exacto_acoc.csv` (main campaigns and A\*+LOS refinement, canonical ACO-R), the other `*_exacto.csv`, `sensibilidad_exacto.csv`, `controles_r1.csv`, `cpu_v1.csv` (ACO-R = `ACOc` rows) |

## License

Code: MIT (see `LICENSE`). Moving AI maps: see the terms at <https://movingai.com/benchmarks/>.
