"""Open datasets, part 2: duration proxies, legitimately-known durations, and the quartile benchmark."""
import sys, os, numpy as np, pandas as pd, pyreadstat
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rosc_timebench as tb
from data_ihca import load_ihca
from sklearn.linear_model import LogisticRegression as LR
from sim import auc, qpu_time_auc, binormal_time_auc, quart
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
ZSAV, CDTA = tb.download(DATA)
B = 2000


def aucn(y, s):
    f = np.isfinite(s); return auc(y[f], s[f])


def cv(X, y, seed=0):
    X = np.asarray(X, float); p = np.zeros(len(y)); fold = np.random.default_rng(seed).permutation(len(y)) % 10
    for q in range(10):
        tr, te = fold != q, fold == q
        m = np.nanmean(X[tr], 0); s = np.nanstd(X[tr], 0) + 1e-9; f = lambda A: np.nan_to_num((A - m) / s)
        p[te] = LR(C=.3, max_iter=1000).fit(f(X[tr]), y[tr]).predict_proba(f(X[te]))[:, 1]
    return p


def report(name, y, scores, dur):
    n = len(y); r = np.random.default_rng(1); rows = []
    pt = {k: aucn(y, v) for k, v in scores.items()}
    pt["quartile benchmark (time only, from Q1/median/Q3)"] = qpu_time_auc(quart(dur[y == 1]), quart(dur[y == 0]))
    pt["binormal benchmark (time only, from median/IQR)"] = binormal_time_auc(dur[y == 1], dur[y == 0])
    bs = []
    for _ in range(B):
        s = r.integers(0, n, n); yy, dd = y[s], dur[s]
        b = {k: aucn(yy, v[s]) for k, v in scores.items()}
        b["quartile benchmark (time only, from Q1/median/Q3)"] = qpu_time_auc(quart(dd[yy == 1]), quart(dd[yy == 0]))
        b["binormal benchmark (time only, from median/IQR)"] = binormal_time_auc(dd[yy == 1], dd[yy == 0])
        bs.append(b)
    bs = pd.DataFrame(bs)
    for k, v in pt.items():
        rows.append(dict(cohort=name, n=n, rosc=int(y.sum()), metric=k, estimate=round(v, 4),
                         ci_low=round(bs[k].quantile(.025), 4), ci_high=round(bs[k].quantile(.975), 4)))
        print("%-7s %-62s %.3f [%.3f, %.3f]" % (name, k, v, bs[k].quantile(.025), bs[k].quantile(.975)))
    q1, q0 = quart(dur[y == 1]), quart(dur[y == 0])
    print("%-7s duration quartiles ROSC %s / no ROSC %s" % (name, np.round(q1, 1), np.round(q0, 1)))
    rows.append(dict(cohort=name, n=n, rosc=int(y.sum()), metric="duration quartiles ROSC | no ROSC",
                     estimate=np.nan, ci_low=np.nan, ci_high=np.nan, note="%s | %s" % (np.round(q1, 1), np.round(q0, 1))))
    return rows


rows = []
z0, _ = pyreadstat.read_sav(ZSAV); print("Zenodo EMS_CPR_duration missing:", int(z0.EMS_CPR_duration.isna().sum()), "| shocks CAAM missing later")
# Zenodo: ED CPR (outcome-determined) vs EMS CPR (completed before ED arrival); defibrillation count as proxy
z, m = pyreadstat.read_sav(ZSAV)
z = z[z.ED_CPR_duration.notna() & (z.ED_CPR_duration > 0) & z.ROSC.notna()]
y = z.ROSC.values.astype(int); Xb = z[["AGE", "GENDER", "Location", "Bystander_CPR", "Shockable_Rythm", "Etiology_of_arrest"]].values
dur = z.ED_CPR_duration.values.astype(float)
rows += report("Zenodo", y, {
    "ED CPR duration alone (shorter = ROSC)": -dur,
    "EMS CPR duration alone (known at ED arrival)": -z.EMS_CPR_duration.values.astype(float),
    "number of defibrillations alone": z.Number_of_defibrillations.values.astype(float),
    "baseline-only model (CV)": cv(Xb, y),
    "baseline + EMS CPR duration (CV, legitimate at ED arrival)": cv(np.c_[Xb, z.EMS_CPR_duration.values], y),
    "baseline + number of defibrillations (CV, proxy)": cv(np.c_[Xb, z.Number_of_defibrillations.values], y),
    "baseline + ED CPR duration (CV, leaky)": cv(np.c_[Xb, dur / 10, (dur / 10) ** 2], y)}, dur)
# CAAM: shocks as proxy
d = pd.read_stata(CDTA, convert_categoricals=False); d = d[d.id_caam.notna()]
als = (d.stopRCP - d.time_ALS).dt.total_seconds() / 60; rt = (d.firstROSC - d.time_ALS).dt.total_seconds() / 60
als = als.where(als > -600, als + 1440); rt = rt.where(rt > -600, rt + 1440)
y = d.firstROSC.notna().astype(int).values; dur = rt.where(y == 1, als).values.astype(float)
ok = np.isfinite(dur) & (dur > 0); d, y, dur = d[ok], y[ok], dur[ok]
Xb = d[["age", "gender", "witness", "CPRbyWITNESS", "shockable"]].values.astype(float)
rows += report("CAAM", y, {
    "ALS duration alone (shorter = ROSC)": -dur,
    "number of shocks alone": d.number_shocks.values.astype(float),
    "baseline-only model (CV)": cv(Xb, y),
    "baseline + number of shocks (CV, proxy)": cv(np.c_[Xb, d.number_shocks.values], y),
    "baseline + ALS duration (CV, leaky)": cv(np.c_[Xb, dur / 10, (dur / 10) ** 2], y)}, dur)
# IHCA
x = load_ihca(DATA)
t = pd.to_numeric(x["TIME IN MIN"], errors="coerce"); yv = x["Reason resuscitation ended"].astype(str).str.startswith("Survived")
ok = t.notna() & (t > 0); x, t, yv = x[ok], t[ok].values.astype(float), yv[ok].values.astype(int)
rh = x["First documented pulseless rhythm"].astype(str)
Xb = np.c_[x["Age at Event"].astype(float), (x["Gender"] == "Male").astype(float), rh.str.contains("Fibrillation|Tachycardia").astype(float),
           x["Acute Physiology Score (APS)"].astype(float)]
rows += report("IHCA", yv, {"CPR duration alone (shorter = ROSC)": -t, "baseline-only model (CV)": cv(Xb, yv),
                            "baseline + CPR duration (CV, leaky)": cv(np.c_[Xb, t / 10, (t / 10) ** 2], yv)}, t)
pd.DataFrame(rows).to_csv("results/real2.csv", index=False); print("done")
