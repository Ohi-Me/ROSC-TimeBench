"""Quartile time-only benchmark for published studies (durations extracted from their Table 1)."""
import pandas as pd
from sim import qpu_time_auc  # published duration quartiles extracted from Table 1 of each study
S = [  # pmid, label, ROSC quartiles, no-ROSC quartiles, reported AUROC, note
 ("43058494", "AutoML Utstein model (total CPR duration)", (10.25, 19.5, 27), (30, 40, 58), 0.98, "model includes cumulative adrenaline and intervention times"),
 ("42947809", "intra-arrest blood-marker model (chest compression duration)", (8, 13, 30), (34, 46, 63), 0.807, "duration and adrenaline deliberately excluded from model"),
 ("40941689", "ED real-time predictors (total CPR duration)", (17, 30, 40), (30, 40, 50), None, "AUROC of final model not extracted"),
 ("37278780", "EtCO2 + RACA score (ED CPR duration, derivation cohort)", (9, 14, 28), (27, 31, 34), 0.82, "minimum EtCO2 over the whole ED resuscitation"),
 ("40596889", "ROSC scores in ambulance arrests (CPR duration, s)", (295, 372, 705), (220, 526, 900), 0.791, "baseline scores; durations similar between groups"),
 ("37900904", "prehospital ROSC nomogram (CPR duration; median and IQR width only)", (2, 10, 18), (29, 38, 47), 0.963, "quartiles approximated from median and IQR width"),
]
rows = []
for pm, lab, q1, q0, rep, note in S:
    b = qpu_time_auc(q1, q0)
    rows.append(dict(pmid=pm, study=lab, rosc_q=q1, no_rosc_q=q0, time_only_benchmark=round(b, 3), reported_auroc=rep,
                     share_of_reported_above_0_5=round((b - .5) / (rep - .5), 2) if rep else None, note=note))
d = pd.DataFrame(rows); d.to_csv("results/pub_bench.csv", index=False); pd.set_option("display.width", 250); print(d.to_string())
