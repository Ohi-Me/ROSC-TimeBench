"""Verification for the revision:
 A data audit (rows, exclusions, outcome counts, horizon, durations, missingness per predictor);
 B brute-force check of the landmark-matched AUROC and the per-landmark identity;
 C quartile time-only benchmark under different duration distributions and tail choices;
 D interpolation uncertainty of the benchmark for the published studies;
 E direct check of observed remaining chance of ROSC by 30 min (decision analysis);
 F cycles per patient (clustering).
Writes verify_*.csv."""
import sys, os, numpy as np, pandas as pd, pyreadstat
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rosc_timebench as tb
from sim import matched_auc, auc, quart
from data_ihca import load_ihca
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
Z, C = tb.load(DATA)
z0, _ = pyreadstat.read_sav(os.path.join(DATA, "zenodo_20162201.sav"))
import glob; c0 = pd.read_stata(glob.glob(os.path.join(DATA, "mbwykx585m_*.dta"))[0], convert_categoricals=False)
x = load_ihca(DATA)
os.chdir(os.path.join(HERE, "results"))
rh = x["First documented pulseless rhythm"].astype(str)
I = dict(t=pd.to_numeric(x["TIME IN MIN"], errors="coerce").values.astype(float),
         y=x["Reason resuscitation ended"].astype(str).str.startswith("Survived").astype(float).values,
         X=np.c_[x["Age at Event"].astype(float), (x["Gender"] == "Male").astype(float).where(x["Gender"].notna()),
                 rh.str.contains("Fibrillation|Tachycardia").astype(float), x["Acute Physiology Score (APS)"].astype(float)])
NAMES = {"ED": ["age", "sex", "location", "bystander CPR", "shockable rhythm", "aetiology"],
         "CAAM": ["age", "sex", "witnessed", "bystander CPR", "shockable rhythm"],
         "ICU": ["age", "sex", "shockable rhythm", "APS"]}
COH = {"ED": Z, "CAAM": C, "ICU": I}
RAW = {"ED": len(z0), "CAAM": len(c0), "ICU": len(x)}

# ---------------- A data audit
A = []
for nm, d in COH.items():
    t, y, X = d["t"], d["y"], d["X"]; ok = np.isfinite(t) & np.isfinite(y) & (t > 0)
    A.append(dict(cohort=nm, item="raw rows in file", value=RAW[nm]))
    A.append(dict(cohort=nm, item="rows with a usable record (CAAM: trial ID present)", value=len(t)))
    A.append(dict(cohort=nm, item="excluded: duration missing or <= 0", value=int((~ok).sum())))
    A.append(dict(cohort=nm, item="analysed", value=int(ok.sum())))
    A.append(dict(cohort=nm, item="ROSC (any time)", value=int(y[ok].sum())))
    A.append(dict(cohort=nm, item="ROSC within 30 min", value=int(((y == 1) & (t <= 30))[ok].sum())))
    A.append(dict(cohort=nm, item="ROSC after 30 min (counted as no ROSC at 30-min horizon)", value=int(((y == 1) & (t > 30))[ok].sum())))
    A.append(dict(cohort=nm, item="no ROSC, resuscitation longer than 30 min", value=int(((y == 0) & (t > 30))[ok].sum())))
    for g, lab in ((1, "ROSC"), (0, "no ROSC")):
        q = np.percentile(t[ok & (y == g)], [25, 50, 75]); A.append(dict(cohort=nm, item=f"duration Q1/median/Q3, {lab} (min)", value="/".join(f"{v:g}" for v in np.round(q, 1))))
    for j, v in enumerate(NAMES[nm]):
        A.append(dict(cohort=nm, item=f"missing: {v}", value=f"{int(np.isnan(X[ok, j]).sum())} ({100 * np.isnan(X[ok, j]).mean():.1f}%)"))
    D = tb.build(t, y, X, 30)
    A.append(dict(cohort=nm, item="patient-cycles (30-min horizon)", value=len(D["e"])))
    A.append(dict(cohort=nm, item="cycles per patient, median (IQR)", value="%g (%g-%g)" % tuple(np.percentile(D["C"], [50, 25, 75]))))
A.append(dict(cohort="ED", item="missing: EMS CPR duration", value=int(z0.EMS_CPR_duration.isna().sum())))
A.append(dict(cohort="ED", item="missing: number of defibrillations", value=int(z0.Number_of_defibrillations.isna().sum())))
A.append(dict(cohort="ICU", item="non-numeric TIME IN MIN values", value=str(list(x["TIME IN MIN"][pd.to_numeric(x["TIME IN MIN"], errors="coerce").isna()].unique()[:8]))))
A.append(dict(cohort="ICU", item="reasons resuscitation ended", value=str(x["Reason resuscitation ended"].value_counts().to_dict())))
pd.DataFrame(A).to_csv("verify_data_audit.csv", index=False)
print(pd.DataFrame(A).to_string())

# ---------------- B brute-force matched AUROC
Bv = []
for nm, d in COH.items():
    D = tb.build(d["t"], d["y"], d["X"], 30); P = tb.crossfit(D, 0); k = (D["L"] / 2).astype(int)
    for key in ("lm_full", "transfer"):
        s, e = P[key], D["e"]; num = den = 0.0; wa = 0.0
        for kk in np.unique(k):
            m = k == kk; s1, s0 = s[m][e[m] == 1], s[m][e[m] == 0]
            if len(s1) == 0 or len(s0) == 0: continue
            cmp = (s1[:, None] > s0[None, :]).sum() + 0.5 * (s1[:, None] == s0[None, :]).sum()
            num += cmp; den += len(s1) * len(s0); wa += auc(e[m], s[m]) * len(s1) * len(s0)
        Bv.append(dict(cohort=nm, score=key, matched_function=matched_auc(e, s, k), brute_force_pairs=num / den,
                       weighted_per_landmark=wa / den, pairs=int(den), elapsed_time_only=matched_auc(e, -D["L"], k)))
pd.DataFrame(Bv).to_csv("verify_matched.csv", index=False); print(pd.DataFrame(Bv).to_string())


# ---------------- C quartile benchmark under different distributions
def qpu(q1, q0, tail=1.0, lo=0.0, G=801):
    def qf(q):
        a, b, c = q; iqr = c - a
        return np.interp(np.linspace(0, 1, G), [0, .25, .5, .75, 1], [max(lo, a - tail * iqr), a, b, c, c + tail * iqr])
    x1 = np.sort(qf(q1)); x0 = qf(q0)
    lt = np.searchsorted(x1, x0, "left"); le = np.searchsorted(x1, x0, "right")
    return (lt.sum() + 0.5 * (le - lt).sum()) / (G * G)


rng = np.random.default_rng(2026)
FAM = {"log-normal (sd 0.4)": lambda m, n: m * np.exp(rng.normal(0, .4, n)),
       "log-normal (sd 0.8)": lambda m, n: m * np.exp(rng.normal(0, .8, n)),
       "gamma (shape 2)": lambda m, n: rng.gamma(2, m / 2, n),
       "exponential": lambda m, n: rng.exponential(m, n),
       "Weibull (shape 3)": lambda m, n: m * rng.weibull(3, n) / 0.893,
       "uniform": lambda m, n: rng.uniform(0, 2 * m, n),
       "normal truncated at 0": lambda m, n: np.abs(rng.normal(m, m / 3, n)),
       "bimodal mixture": lambda m, n: np.where(rng.random(n) < .5, m * .5, m * 1.5) * np.exp(rng.normal(0, .2, n))}
Cv = []
for fam, gen in FAM.items():
    for ratio in (1.1, 1.5, 2.0, 3.0):
        for n in (60, 200, 1000):
            for rep in range(40):
                d1, d0 = np.ceil(gen(10, n)), np.ceil(gen(10 * ratio, n * 2))   # minutes, recorded as whole minutes
                y = np.r_[np.ones(n), np.zeros(2 * n)]; emp = auc(y, -np.r_[d1, d0])
                Cv.append(dict(family=fam, ratio=ratio, n_rosc=n, emp=emp, **{f"err_tail{t}": qpu(quart(d1), quart(d0), t) - emp for t in (0.5, 1.0, 1.5)}))
c = pd.DataFrame(Cv); c.to_csv("verify_quartile_runs.csv", index=False)
cs = c.groupby("family").agg(emp_auroc_range=("emp", lambda v: f"{v.min():.2f}-{v.max():.2f}"),
                             mean_err=("err_tail1.0", "mean"), mae=("err_tail1.0", lambda v: v.abs().mean()),
                             p95_abs=("err_tail1.0", lambda v: v.abs().quantile(.95)), share_under=("err_tail1.0", lambda v: (v < 0).mean()),
                             mae_tail05=("err_tail0.5", lambda v: v.abs().mean()), mae_tail15=("err_tail1.5", lambda v: v.abs().mean())).round(3)
cs.loc["all"] = [f"{c.emp.min():.2f}-{c.emp.max():.2f}", round(c["err_tail1.0"].mean(), 3), round(c["err_tail1.0"].abs().mean(), 3),
                 round(c["err_tail1.0"].abs().quantile(.95), 3), round((c["err_tail1.0"] < 0).mean(), 3),
                 round(c["err_tail0.5"].abs().mean(), 3), round(c["err_tail1.5"].abs().mean(), 3)]
cs.to_csv("verify_quartile_summary.csv"); print(cs.to_string())

# ---------------- D tail uncertainty for published studies
p = pd.read_csv("pub_bench.csv", dtype={"pmid": str}); Dv = []
for r in p.itertuples():
    try:
        q1 = tuple(float(v) for v in str(r.rosc_q).split("/")); q0 = tuple(float(v) for v in str(r.no_rosc_q).split("/"))
        if len(q1) != 3 or len(q0) != 3: raise ValueError
    except ValueError:
        Dv.append(dict(pmid=r.pmid, note="quartiles not parseable: " + str(r.rosc_q) + " | " + str(r.no_rosc_q))); continue
    Dv.append(dict(pmid=r.pmid, bench_tail05=qpu(q1, q0, .5), bench_tail10=qpu(q1, q0, 1.0), bench_tail15=qpu(q1, q0, 1.5),
                   reported=r.time_only_benchmark))
pd.DataFrame(Dv).round(3).to_csv("verify_pub_tails.csv", index=False); print(pd.DataFrame(Dv).round(3).to_string())

# ---------------- E direct observed remaining chance by 30 min
Ev = []
for nm, d in COH.items():
    t, y = d["t"], d["y"]; ok = np.isfinite(t) & np.isfinite(y) & (t > 0); t, y = t[ok], y[ok]
    for L in (10, 20):
        at = t > L   # still in CPR (no ROSC yet, not stopped) at L
        Ev.append(dict(cohort=nm, landmark=L, n_still_in_cpr=int(at.sum()), observed_rosc_by_30=round(float(((y == 1) & (t <= 30))[at].mean()), 3)))
pd.DataFrame(Ev).to_csv("verify_decision_observed.csv", index=False); print(pd.DataFrame(Ev).to_string())

