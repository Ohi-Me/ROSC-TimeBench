"""Open datasets: three public datasets (Zenodo ED OHCA, CAAM prehospital, IHCA ICU).
Reuses the published ROSC-TimeBench code for the designs and adds:
  N1 binormal time-only benchmark from group medians/IQRs vs empirical time-only event AUROC
  N2 landmark-matched AUROC (concordance only within the same landmark) for each cycle-level score.
"""
import sys, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rosc_timebench as tb
from sim import matched_auc, binormal_time_auc, auc
from sklearn.linear_model import LogisticRegression as LR

from data_ihca import load_ihca
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
Z, C = tb.load(DATA)

x = load_ihca(DATA)
t = pd.to_numeric(x["TIME IN MIN"], errors="coerce")
reason = x["Reason resuscitation ended"].astype(str)
print("IHCA reasons:", reason.value_counts().to_dict(), "| non-numeric times:", x["TIME IN MIN"][t.isna()].unique()[:10])
y = reason.str.startswith("Survived").astype(float)
rh = x["First documented pulseless rhythm"].astype(str)
I = dict(t=t.values.astype(float), y=y.values,
         X=np.c_[x["Age at Event"].astype(float), (x["Gender"] == "Male").astype(float).where(x["Gender"].notna()),
                 rh.str.contains("Fibrillation|Tachycardia").astype(float), x["Acute Physiology Score (APS)"].astype(float)])
print("IHCA time by outcome:", pd.Series(t.values).groupby(y.values).describe().round(1).to_string())


def extra(name, d, cap=30, seed=0, B=2000):
    D = tb.build(d["t"], d["y"], d["X"], cap); P = tb.crossfit(D, seed)
    n, pid, L, X, e, yv, last = D["n"], D["pid"], D["L"], D["X"], D["e"], D["y"], D["last"]
    k = (L / 2).astype(int)
    fold = np.random.default_rng(seed).permutation(n) % 10; lm_base = np.zeros(len(L))
    for q in range(10):
        TR, TE = fold[pid] != q, fold[pid] == q
        a, b = tb.scale(X[pid[TR]], X[pid[TE]])
        lm_base[TE] = LR(C=.3, max_iter=1000).fit(a, e[TR]).predict_proba(b)[:, 1]
    dur = 2.0 * D["C"]                     # completed cycles in minutes (event-level time input)
    def m(rp, rc):
        return {"N1 empirical time-only event AUROC": auc(yv[rp], -dur[rp]),
                "N1 binormal benchmark from medians/IQRs": binormal_time_auc(dur[rp][yv[rp] == 1], dur[rp][yv[rp] == 0]),
                "N2 landmark-matched AUROC: elapsed time": matched_auc(e[rc], -L[rc], k[rc]),
                "N2 landmark-matched AUROC: baseline-only landmark model": matched_auc(e[rc], lm_base[rc], k[rc]),
                "N2 landmark-matched AUROC: baseline + time landmark model": matched_auc(e[rc], P["lm_full"][rc], k[rc]),
                "N2 landmark-matched AUROC: event-level model at every cycle": matched_auc(e[rc], P["transfer"][rc], k[rc]),
                "pooled cycle AUROC: baseline-only landmark model": auc(e[rc], lm_base[rc]),
                "event AUROC: baseline + time model": auc(yv[rp], P["ev_full"][rp]),
                "event AUROC: baseline-only model": auc(yv[rp], P["ev_base"][rp])}
    pt = m(np.arange(n), np.arange(len(e)))
    idx = [np.where(pid == i)[0] for i in range(n)]; r = np.random.default_rng(seed + 100); bs = []
    for _ in range(B):
        s = r.integers(0, n, n); bs.append(m(s, np.concatenate([idx[i] for i in s])))
    bs = pd.DataFrame(bs)
    out = [dict(cohort=name, horizon=cap, n=n, rosc=int(yv.sum()), cycles=len(e), metric=kk, estimate=round(v, 4),
                ci_low=round(bs[kk].quantile(.025), 4), ci_high=round(bs[kk].quantile(.975), 4)) for kk, v in pt.items()]
    for o in out: print("%-8s %-62s %.3f [%.3f, %.3f]" % (o["cohort"], o["metric"], o["estimate"], o["ci_low"], o["ci_high"]))
    return out


rows = []
for nm, d in (("Zenodo", Z), ("CAAM", C), ("IHCA", I)):
    rows += extra(nm, d)
pd.DataFrame(rows).to_csv("results/real_extra.csv", index=False)
base = tb.analyse("IHCA", I) + tb.analyse("IHCA, no cap", I, cap=1e9)
pd.DataFrame(base).to_csv("results/real_ihca_timebench.csv", index=False)
print("done")
