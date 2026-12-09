# Extension: elapsed-time leakage in intra-arrest ROSC prediction

Code and results for the Original paper "Beyond elapsed time: identifying information leakage in intra-arrest prediction of return of spontaneous circulation" (Kumar R, Bansal U; under review). It extends the Correspondence analysis in the repository root.

## Contents
| File | Purpose |
|---|---|
| `sim.py`, `simsum.py` | Simulation of leakage routes R1–R4 under four termination policies; summary of the runs |
| `real.py` | Three open datasets: time-only event AUROC, landmark-matched AUROC, binormal benchmark |
| `real2.py` | Legitimate durations, duration proxies and the quartile time-only benchmark |
| `data_ihca.py` | Downloads the ICU in-hospital cardiac arrest dataset |
| `pub_bench.py` | Time-only benchmark for published studies that report duration quartiles by outcome |
| `sim3.py` | Sequence models without a duration input (route R5: gradient-boosted trees, LSTM) and one-at-a-time sensitivity analyses |
| `real3.py` | Calibration by landmark window, per-landmark AUROC, decision impact at 10 and 20 min, CAAM EtCO2 |
| `pub_ci.py` | Parametric-bootstrap 95% CIs for the published-study benchmarks |
| `lit2.py` | Europe PMC search; lists records not already in the PubMed set |
| `figures.py`, `fig1.py`, `tables_v21.py` | Figures 1–3, Table 2, Supplementary Fig. S1 and Supplementary Tables S6 and S8–S11 |
| `verify.py`, `verify_q.py`, `pub_tails.py` | Data audit, brute-force check of the landmark-matched AUROC, quartile benchmark under eight duration distributions, tail sensitivity for published studies |
| `review_check.py` | Checks every included study and reported AUROC against PubMed / Europe PMC |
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
python pub_ci.py
python sim3.py seq 10 results/sim3_seq.csv
python sim3.py sens 20 results/sim3_sens.csv
python real3.py ../data
python lit2.py
python figures.py
python fig1.py
python tables_v21.py
python verify.py ../data
python pub_tails.py
python review_check.py
```
The datasets download automatically into `../data` (see the root README; the third dataset is Kailasam K, *IHCA data* [dataset], Zenodo 2026, doi:10.5281/zenodo.20578205, CC BY 4.0). The full simulation takes a few hours on one CPU.

## Review
`review/review_extraction.csv` lists the 74 studies assessed for eligibility (50 from PubMed, 24 added from Europe PMC) with setting, predictors, prediction time, leakage routes, evaluation unit, reported AUROC and leak risk; 64 are included (`include = yes`). Rows added from Europe PMC were coded from abstracts (see `notes`). Search strings: `review/pubmed_search.txt`, `review/europepmc_search.txt`.
