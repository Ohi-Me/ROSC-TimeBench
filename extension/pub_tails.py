"""Benchmark interpolation uncertainty: tails of 0.5, 1 and 1.5 IQR for the published studies; tidy robustness table."""
import re, numpy as np, pandas as pd
from verify_q import qpu
p = pd.read_csv("results/pub_bench.csv", dtype={"pmid": str}); rows = []
num = lambda s: tuple(float(v) for v in re.findall(r"[\d.]+", str(s)))
for r in p.itertuples():
    q1, q0 = num(r.rosc_q), num(r.no_rosc_q)
    if len(q1) != 3 or len(q0) != 3: continue
    rows.append(dict(pmid=r.pmid, study=r.study.split(" (")[0], benchmark_tail_0_5_iqr=qpu(q1, q0, .5), benchmark_tail_1_iqr=qpu(q1, q0, 1.0),
                     benchmark_tail_1_5_iqr=qpu(q1, q0, 1.5), bootstrap_ci=f"{r.bench_ci_low:.3f}-{r.bench_ci_high:.3f}", reported_auroc=r.reported_auroc))
pd.DataFrame(rows).round(3).to_csv("results/tableS13_pub_tails.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())
s = pd.read_csv("results/verify_quartile_summary.csv").rename(columns={"emp_auroc_range": "empirical_time_only_auroc_range", "mean_err": "mean_error",
    "mae": "mean_absolute_error", "p95_abs": "p95_absolute_error", "share_under": "share_underestimated",
    "mae_tail05": "mae_tail_0_5_iqr", "mae_tail15": "mae_tail_1_5_iqr"})
s.to_csv("results/tableS12_quartile_robustness.csv", index=False); print(s.to_string())
