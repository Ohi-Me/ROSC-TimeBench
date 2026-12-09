"""Parametric-bootstrap 95% intervals for the quartile time-only benchmark of published studies (group sizes from each paper)."""
import numpy as np, pandas as pd
from sim import qpu_time_auc, auc
N = {"43058494": (114, 256), "42947809": (94, 189), "40941689": (93, 593), "37278780": (281, 249), "40596889": (82, 248), "37900904": (156, 2529)}
def qf(q, u, lo=0.0):
    q1, q2, q3 = q; iqr = q3 - q1
    return np.interp(u, [0, .25, .5, .75, 1], [max(lo, q1 - iqr), q1, q2, q3, q3 + iqr])
p = pd.read_csv("results/pub_bench.csv", dtype={"pmid": str}); rng = np.random.default_rng(7); lo, hi = [], []
for r in p.itertuples():
    q1, q0 = eval(r.rosc_q), eval(r.no_rosc_q); n1, n0 = N[r.pmid]; b = []
    for _ in range(2000):
        a, c = qf(q1, rng.random(n1)), qf(q0, rng.random(n0))
        b.append(auc(np.r_[np.ones(n1), np.zeros(n0)], -np.r_[a, c]))
    lo.append(np.quantile(b, .025)); hi.append(np.quantile(b, .975))
p["n_rosc"] = [N[x][0] for x in p.pmid]; p["n_no_rosc"] = [N[x][1] for x in p.pmid]
p["bench_ci_low"] = np.round(lo, 3); p["bench_ci_high"] = np.round(hi, 3); p.to_csv("results/pub_bench.csv", index=False)
pd.set_option("display.width", 250); print(p[["pmid", "time_only_benchmark", "bench_ci_low", "bench_ci_high", "reported_auroc", "n_rosc", "n_no_rosc"]].to_string())
