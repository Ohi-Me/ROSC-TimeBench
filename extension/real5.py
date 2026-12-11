"""Open datasets, part 5: termination-rule criteria and survival, evaluated at landmarks.
 (a) Baseline components of termination-of-resuscitation rules, as far as each dataset records them:
     CAAM: not witnessed, no bystander CPR, non-shockable first rhythm (baseline parts of the ALS rule);
     ED:   no bystander CPR, non-shockable first rhythm (witnessed status not recorded);
     ICU:  non-shockable first rhythm (witnessed status not recorded).
     Among patients still in CPR at 0, 10 and 20 min: ROSC by 30 min and survival, by criteria met or not (Wilson 95% CI).
 (b) Survival among patients flagged by the landmark hazard model (real3/real4 model) at 5% and 10% thresholds.
Shocks delivered during CPR are not used, because their timing is not recorded (route R2).
"""
import sys, os, numpy as np, pandas as pd, pyreadstat
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rosc_timebench as tb
from sklearn.linear_model import LogisticRegression as LR
from scipy.stats import norm
from data_ihca import load_ihca

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
ZP, CP = tb.download(DATA)
GRID = np.arange(0, 30, 2.0)

# ---------------- ED (Zenodo 20162201), same t, y, X as rosc_timebench.load
z, meta = pyreadstat.read_sav(ZP)
ED = dict(t=z.ED_CPR_duration.values.astype(float), y=z.ROSC.values.astype(float),
          X=z[["AGE", "GENDER", "Location", "Bystander_CPR", "Shockable_Rythm", "Etiology_of_arrest"]].values.astype(float),
          crit=((z.Bystander_CPR == 0) & (z.Shockable_Rythm == 0)).values,
          surv=z.Survival_to_hospital_discharge.values.astype(float), surv_label="survival to hospital discharge")

# ---------------- CAAM (Mendeley mbwykx585m), same t, y, X as rosc_timebench.load
d = pd.read_stata(CP, convert_categoricals=False)
d = d[d.id_caam.notna()]
for c in ("Admitted_Alive", "oneMonthFO", "cpc", "rankinscale"):
    print("CAAM", c, d[c].value_counts(dropna=False).to_dict())
print("CAAM date_death missing:", int(d.date_death.isna().sum()), "of", len(d))
als = (d.stopRCP - d.time_ALS).dt.total_seconds() / 60
rt = (d.firstROSC - d.time_ALS).dt.total_seconds() / 60
als = als.where(als > -600, als + 1440); rt = rt.where(rt > -600, rt + 1440)
yC = d.firstROSC.notna().astype(float)
CA = dict(t=rt.where(yC == 1, als).values, y=yC.values,
          X=d[["age", "gender", "witness", "CPRbyWITNESS", "shockable"]].values.astype(float),
          crit=((d.witness == 0) & (d.CPRbyWITNESS == 0) & (d.shockable == 0)).values,
          surv=pd.to_numeric(d.Admitted_Alive, errors="coerce").values.astype(float), surv_label="admitted to hospital alive")

# ---------------- ICU (Zenodo 20578205), same as real4.py
x = load_ihca(DATA)
rh = x["First documented pulseless rhythm"].astype(str)
known = ~rh.str.contains("Unknown|nan")
IC = dict(t=pd.to_numeric(x["TIME IN MIN"], errors="coerce").values.astype(float),
          y=x["Reason resuscitation ended"].astype(str).str.startswith("Survived").astype(float).values,
          X=np.c_[x["Age at Event"].astype(float), (x["Gender"] == "Male").astype(float).where(x["Gender"].notna()),
                  rh.str.contains("Fibrillation|Tachycardia").astype(float), x["Acute Physiology Score (APS)"].astype(float)],
          crit=(known & ~rh.str.contains("Fibrillation|Tachycardia")).values,
          surv=(x["Hospital Discharge Status"] == "Hospital Survivor").astype(float).values, surv_label="survival to hospital discharge")

CRIT = {"ED (Zenodo)": "no bystander CPR and non-shockable rhythm",
        "CAAM": "unwitnessed, no bystander CPR and non-shockable rhythm",
        "ICU": "non-shockable rhythm"}


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n; z_ = norm.ppf(.975); den = 1 + z_ ** 2 / n
    c = (p + z_ ** 2 / (2 * n)) / den; h = z_ * np.sqrt(p * (1 - p) / n + z_ ** 2 / (4 * n ** 2)) / den
    return p, max(0, c - h), min(1, c + h)


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * p:.0f}%, {100 * lo:.0f}–{100 * hi:.0f})" if n else "–"


R, F = [], []
for name, dd in (("ED (Zenodo)", ED), ("CAAM", CA), ("ICU", IC)):
    ok = np.isfinite(dd["t"]) & np.isfinite(dd["y"]) & (dd["t"] > 0)          # same filter as tb.build
    t, y, crit, surv = dd["t"][ok], dd["y"][ok], dd["crit"][ok], dd["surv"][ok]
    rosc30 = (y == 1) & (t <= 30)
    print(name, "n", ok.sum(), "criteria met", int(crit.sum()), "survivors", int(np.nansum(surv)), "missing survival", int(np.isnan(surv).sum()))
    for Lm in (0, 10, 20):
        risk = t > Lm
        for lab, g in (("criteria met", risk & crit), ("criteria not met", risk & ~crit)):
            sv = g & np.isfinite(surv)
            R.append(dict(cohort=name, criteria=CRIT[name], landmark=Lm, group=lab, n_in_cpr=int(g.sum()),
                          rosc_by_30=fmt(int((rosc30 & g).sum()), int(g.sum())),
                          survival=fmt(int(np.nansum(surv[sv])), int(sv.sum())), survival_outcome=dd["surv_label"]))

    # (b) landmark hazard model (as real3/real4), survival among flagged patients
    D = tb.build(dd["t"], dd["y"], dd["X"], 30)
    n, pid, L, X, e, yv, C = D["n"], D["pid"], D["L"], D["X"], D["e"], D["y"], D["C"]
    fold = np.random.default_rng(0).permutation(n) % 10; h = np.zeros((n, len(GRID)))
    for q in range(10):
        te = fold == q; TR = fold[pid] != q
        Xr_tr, Xte = tb.scale(X[pid[TR]], X[te])
        m = LR(C=.3, max_iter=1000).fit(np.c_[Xr_tr, tb.tf(L[TR])], e[TR])
        for j, gq in enumerate(GRID):
            h[te, j] = m.predict_proba(np.c_[Xte, tb.tf(np.full(te.sum(), gq))])[:, 1]
    remain = 1 - np.cumprod((1 - h)[:, ::-1], 1)[:, ::-1]
    for Lm in (10, 20):
        j = Lm // 2; risk = C > j
        for th in (0.05, 0.10):
            fl = risk & (remain[:, j] < th); sv = fl & np.isfinite(surv)
            F.append(dict(cohort=name, landmark=Lm, threshold=th, n_in_cpr=int(risk.sum()), flagged=int(fl.sum()),
                          rosc_by_30_flagged=int(yv[fl].sum()), survivors_flagged=int(np.nansum(surv[sv])),
                          survival_outcome=dd["surv_label"]))

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 100)
r = pd.DataFrame(R); f = pd.DataFrame(F)
r.to_csv(os.path.join(HERE, "results", "tableS19_rules.csv"), index=False); f.to_csv(os.path.join(HERE, "results", "real5_flag_survival.csv"), index=False)
print(r.to_string(index=False)); print(f.to_string(index=False))
