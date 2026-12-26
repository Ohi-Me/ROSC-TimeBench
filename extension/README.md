# Extension: elapsed-time leakage in intra-arrest ROSC prediction

Code and results for the Original paper "Beyond elapsed time: identifying information leakage in intra-arrest prediction of return of spontaneous circulation" (Kumar R, Bansal U; in preparation). It extends the Correspondence analysis in the repository root.

## Contents
| File | Purpose |
|---|---|
| `sim.py`, `simsum.py` | Simulation of leakage routes R1–R4 under four termination policies; summary of the runs |
| `sim4.py` | Evaluation grouped by end time (as proposed in the reply to the Correspondence) versus landmark-matched AUROC; Supplementary Table S15 |
| `real.py` | Three open datasets: time-only event AUROC, landmark-matched AUROC, binormal benchmark |
| `real2.py` | Legitimate durations, duration proxies and the quartile time-only benchmark |
| `data_ihca.py` | Downloads the ICU in-hospital cardiac arrest dataset |
| `pub_bench.py` | Time-only benchmark for published studies that report duration quartiles by outcome |
| `sim3.py` | Sequence models without a duration input (route R5: gradient-boosted trees, LSTM) and one-at-a-time sensitivity analyses |
| `real3.py` | Calibration by landmark window, per-landmark AUROC, decision impact at 10 and 20 min, CAAM EtCO2 |
| `real4.py` | End-time grouping in the three datasets (exact 2-min groups and 10-min bands) and decision curve analysis of a futility flag at 10 and 20 min; Supplementary Tables S17-S18, Fig. S2 |
| `real5.py` | Baseline components of termination-of-resuscitation rules, ROSC and survival among patients still in CPR at 0, 10 and 20 min, and survivors among patients flagged by the landmark model; Supplementary Table S19 |
| `pub_ci.py` | Parametric-bootstrap 95% CIs for the published-study benchmarks |
| `lit2.py` | Europe PMC search; lists records not already in the PubMed set |
| `figures.py`, `fig1.py`, `tables_v21.py` | Figures 1–3, Table 2, Supplementary Fig. S1 and Supplementary Tables S6 and S8–S11 |
| `verify.py`, `verify_q.py`, `pub_tails.py` | Data audit, brute-force check of the landmark-matched AUROC, quartile benchmark under eight duration distributions, tail sensitivity for published studies |
| `review_check.py` | Checks every included study and reported AUROC against PubMed / Europe PMC |
| `ft2.py` | Searches open full texts (PubMed Central, Europe PMC) of included studies for landmark or time-dependent analyses; flags for manual re-coding |
| `review/` | Search strings and the extraction table of the methodological survey |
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
python real4.py ../data
python real5.py ../data
python lit2.py
python figures.py
python fig1.py
python tables_v21.py
python verify.py ../data
python pub_tails.py
python review_check.py
python sim4.py 50
python ft2.py
```
The datasets download automatically into `../data` (see the root README; the third dataset is Kailasam K, *IHCA data* [dataset], Zenodo 2026, doi:10.5281/zenodo.20578205, CC BY 4.0). The full simulation takes a few hours on one CPU.

## Survey
`review/review_extraction.csv` lists the 74 studies assessed for eligibility (50 from PubMed, 24 added from Europe PMC) with setting, predictors, prediction time, leakage routes, evaluation unit, reported AUROC and leak risk; 64 are included (`include = yes`). Rows added from Europe PMC were first coded from abstracts (see `notes`); on 11 December 2026 all 27 studies with open full text were re-checked (`ft2.py`, `results/ft2_flags.csv`), which changed one classification (PMID 42949906, high to moderate). Routes R1-R3, evaluation unit and leak risk were then coded independently by a second author from a blinded sheet; agreement (Cohen's kappa) was 0.74 (R1), 0.70 (R2), 0.74 (R3) and 0.57 for leak risk (`results/kappa_results.csv`), and the 22 studies with any disagreement were resolved by consensus (`review/consensus_codes.csv`). Leak risk after consensus: 27 high, 3 moderate, 26 low, 8 unclear. A time-only baseline was reported in 0 of the 64 studies (`time_only_baseline`; checked in 27 full texts and 37 abstracts). Search strings: `review/pubmed_search.txt`, `review/europepmc_search.txt`.
