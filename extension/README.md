# Extension: elapsed-time leakage in intra-arrest ROSC prediction

Code and results for the Original paper "Elapsed-time leakage in intra-arrest prediction of return of spontaneous circulation: simulation, three open datasets and a methodological review" (Kumar R, Bansal U; under review). It extends the Correspondence analysis in the repository root.

## Contents
| File | Purpose |
|---|---|
| `sim.py`, `simsum.py` | Simulation of four leakage routes under four termination policies; summary of the runs |
| `real.py` | Three open datasets: time-only event AUROC, landmark-matched AUROC, binormal benchmark |
| `real2.py` | Legitimate durations, duration proxies and the quartile time-only benchmark |
| `data_ihca.py` | Downloads the ICU in-hospital cardiac arrest dataset |
| `pub_bench.py` | Time-only benchmark for published studies that report duration quartiles by outcome |
| `figures.py`, `fig1.py` | Figures 1–3 and Table 2 |
| `review/` | PubMed search string and the extraction table of the methodological review |
| `results/` | Reference outputs (`simulation_runs.csv` holds every simulation run) |

## Two tools for readers
- **Quartile time-only benchmark** (`sim.qpu_time_auc`): from the reported duration quartiles (Q1, median, Q3) in the ROSC and no-ROSC groups, it approximates the event-level AUROC that elapsed time alone would reach. Example: `qpu_time_auc((10.25, 19.5, 27), (30, 40, 58))` returns 0.82.
- **Landmark-matched AUROC** (`sim.matched_auc`): concordance only between patient-cycles at the same landmark, so elapsed time alone scores exactly 0.5.

## Run (from this folder)
```
python sim.py 200 results/simulation_runs.csv
python simsum.py results/simulation_runs.csv
python real.py ../data
python real2.py ../data
python pub_bench.py
python figures.py
python fig1.py
```
The datasets download automatically into `../data` (see the root README; the third dataset is Kailasam K, *IHCA data* [dataset], Zenodo 2026, doi:10.5281/zenodo.20578205, CC BY 4.0). The full simulation takes a few hours on one CPU.

## Review
`review/review_extraction.csv` lists the 50 shortlisted studies with setting, predictors, prediction time, leakage routes, evaluation unit, reported AUROC and leak risk; 42 are included (`include = yes`).
