"""Open datasets, part 4:
 (a) end-time grouping (as proposed in the reply to the Correspondence): resuscitations grouped by the 2-min cycle in
     which they ended (ROSC or end of CPR, 30-min horizon), concordance counted only within groups and pooled by pairs
     (time alone = 0.5). Compared with the event-level AUROC and with the landmark-matched AUROC of the landmark model.
     Also with three 10-min end-time bands (0-10, 10-20, 20-30 min) because 2-min groups are sparse.
 (b) decision curve analysis of a futility flag among patients still in CPR at 10 and 20 min: flag if the predicted
     chance of ROSC by 30 min is below a threshold t. Outcome of interest = no ROSC by 30 min.
     Net benefit = TP/n - FP/n * (1 - t)/t, where TP = flagged without ROSC, FP = flagged with ROSC; a missed ROSC
     weighs (1 - t)/t correctly flagged futile resuscitations. Strategies: landmark hazard model, event-level model
     read with elapsed time (naive), flag all, flag none. Thresholds are illustrative, not termination rules.
Patient-level bootstrap (no refitting) for 95% CIs.
"""
import sys, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rosc_timebench as tb
from sim import matched_auc, auc
from sklearn.linear_model import LogisticRegression as LR
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

from data_ihca import load_ihca
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
Z, Cm = tb.load(DATA)
x = load_ihca(DATA)
rh = x["First documented pulseless rhythm"].astype(str)
I = dict(t=pd.to_numeric(x["TIME IN MIN"], errors="coerce").values.astype(float),
         y=x["Reason resuscitation ended"].astype(str).str.startswith("Survived").astype(float).values,
         X=np.c_[x["Age at Event"].astype(float), (x["Gender"] == "Male").astype(float).where(x["Gender"].notna()),
                 rh.str.contains("Fibrillation|Tachycardia").astype(float), x["Acute Physiology Score (APS)"].astype(float)])
GRID = np.arange(0, 30, 2.0)
TH = np.round(np.arange(0.01, 0.2001, 0.01), 2)
B = 2000
ET, DC = [], []


def safe_matched(y, s, g):
    try:
        return matched_auc(y, s, g)
    except Exception:
        return np.nan


def nb(flag, y, t):
    n = len(y)
    return (np.sum(flag & (y == 0)) - np.sum(flag & (y == 1)) * (1 - t) / t) / n


def analyse(name, d, cap=30, seed=0):
    D = tb.build(d["t"], d["y"], d["X"], cap); P = tb.crossfit(D, seed)
    n, pid, L, X, e, yv, C = D["n"], D["pid"], D["L"], D["X"], D["e"], D["y"], D["C"]
    k = (L / 2).astype(int)
    band = np.minimum((C - 1) // 5, 2)                                   # 10-min end-time bands
    both = [g for g in np.unique(C) if 0 < yv[C == g].sum() < (C == g).sum()]
    rng = np.random.default_rng(7)
    rows_by_pid = [np.where(pid == i)[0] for i in range(n)]

    def stats(idx):
        r = np.concatenate([rows_by_pid[i] for i in idx])
        y, c, bd = yv[idx], C[idx], band[idx]
        return dict(
            event_time=auc(y, -C[idx]), event_base=auc(y, P["ev_base"][idx]), event_full=auc(y, P["ev_full"][idx]),
            end2_time=safe_matched(y, -c.astype(float), c), end2_base=safe_matched(y, P["ev_base"][idx], c),
            end2_full=safe_matched(y, P["ev_full"][idx], c),
            end10_base=safe_matched(y, P["ev_base"][idx], bd), end10_full=safe_matched(y, P["ev_full"][idx], bd),
            lmm_landmark=safe_matched(e[r], P["lm_full"][r], k[r]))

    est = stats(np.arange(n)); bs = []
    for _ in range(B):
        s = rng.integers(0, n, n)
        if 0 < yv[s].sum() < n:
            bs.append(stats(s))
    bs = pd.DataFrame(bs)
    for key, v in est.items():
        ET.append(dict(cohort=name, measure=key, auroc=v, ci_low=np.nanquantile(bs[key], .025), ci_high=np.nanquantile(bs[key], .975),
                       n=n, rosc=int(yv.sum()), end_groups=len(np.unique(C)), mixed_groups=len(both),
                       share_in_mixed_groups=np.isin(C, both).mean()))
    print(name, "end-time done", flush=True)

    # (b) decision curves: same models as real3.py (landmark discrete-time hazard; naive event-level model)
    fold = np.random.default_rng(seed).permutation(n) % 10; h = np.zeros((n, len(GRID))); naive = np.zeros((n, len(GRID)))
    Llast = L[D["last"]]
    for q in range(10):
        tr, te = fold != q, fold == q; TR = fold[pid] != q
        Xr_tr, Xte = tb.scale(X[pid[TR]], X[te])
        m = LR(C=.3, max_iter=1000).fit(np.c_[Xr_tr, tb.tf(L[TR])], e[TR])
        a_tr, a_te = tb.scale(X[tr], X[te])
        me = LR(C=.3, max_iter=1000).fit(np.c_[a_tr, tb.tf(Llast[tr])], yv[tr])
        for j, g in enumerate(GRID):
            h[te, j] = m.predict_proba(np.c_[Xte, tb.tf(np.full(te.sum(), g))])[:, 1]
            naive[te, j] = me.predict_proba(np.c_[a_te, tb.tf(np.full(te.sum(), g))])[:, 1]
    remain = 1 - np.cumprod((1 - h)[:, ::-1], 1)[:, ::-1]
    for Lm in (10.0, 20.0):
        j = int(Lm / 2); risk = np.where(C > j)[0]
        yr = yv[risk]; pl = remain[risk, j]; pn = naive[risk, j]; m_ = len(risk)
        for t in TH:
            def all_nb(idx):
                yy = yr[idx]
                return nb(pl[idx] < t, yy, t), nb(pn[idx] < t, yy, t), nb(np.ones(len(yy), bool), yy, t)
            v = all_nb(np.arange(m_))
            bb = np.array([all_nb(rng.integers(0, m_, m_)) for _ in range(500)])
            DC.append(dict(cohort=name, landmark=int(Lm), threshold=t, n_at_risk=m_, rosc_by_30=int(yr.sum()),
                           nb_landmark=v[0], nb_landmark_lo=np.quantile(bb[:, 0], .025), nb_landmark_hi=np.quantile(bb[:, 0], .975),
                           nb_event_naive=v[1], nb_flag_all=v[2], nb_flag_none=0.0,
                           diff_landmark_vs_best_default=v[0] - max(v[2], 0.0),
                           diff_lo=np.quantile(bb[:, 0] - np.maximum(bb[:, 2], 0), .025),
                           diff_hi=np.quantile(bb[:, 0] - np.maximum(bb[:, 2], 0), .975),
                           flagged_landmark=int((pl < t).sum()), rosc_flagged_landmark=int(yr[pl < t].sum()),
                           flagged_event_naive=int((pn < t).sum()), rosc_flagged_event_naive=int(yr[pn < t].sum())))
    print(name, "decision curves done", flush=True)


for nm, d in (("ED (Zenodo)", Z), ("CAAM", Cm), ("ICU", I)):
    analyse(nm, d)

et = pd.DataFrame(ET); dc = pd.DataFrame(DC)
et.to_csv(os.path.join(HERE, "results", "real4_endtime.csv"), index=False); dc.to_csv(os.path.join(HERE, "results", "real4_dca.csv"), index=False)
lab = {"event_time": "Elapsed time alone, event level", "event_base": "Baseline model, event level",
       "event_full": "Baseline + completed duration, event level", "end2_time": "Elapsed time alone, 2-min end-time groups",
       "end2_base": "Baseline model, 2-min end-time groups", "end2_full": "Baseline + completed duration, 2-min end-time groups",
       "end10_base": "Baseline model, 10-min end-time bands", "end10_full": "Baseline + completed duration, 10-min end-time bands",
       "lmm_landmark": "Landmark model, landmark-matched"}
t17 = et.assign(evaluation=et.measure.map(lab), auroc_ci=et.apply(lambda r: f"{r.auroc:.3f} ({r.ci_low:.3f}-{r.ci_high:.3f})", axis=1))
t17 = t17.pivot(index="evaluation", columns="cohort", values="auroc_ci").reindex(list(lab.values()))
t17 = t17[["ED (Zenodo)", "CAAM", "ICU"]].reset_index()
t17.to_csv(os.path.join(HERE, "results", "tableS17_endtime_real.csv"), index=False)
t18 = dc[dc.threshold.isin([0.02, 0.05, 0.10, 0.15])].copy()
t18["nb_landmark_ci"] = t18.apply(lambda r: f"{r.nb_landmark:.3f} ({r.nb_landmark_lo:.3f} to {r.nb_landmark_hi:.3f})", axis=1)
t18 = t18[["cohort", "landmark", "threshold", "n_at_risk", "rosc_by_30", "nb_flag_all", "nb_landmark_ci", "nb_event_naive",
           "flagged_landmark", "rosc_flagged_landmark", "flagged_event_naive", "rosc_flagged_event_naive"]].round(3)
t18.to_csv(os.path.join(HERE, "results", "tableS18_dca.csv"), index=False)

fig, ax = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True)
for c, co in enumerate(["ED (Zenodo)", "CAAM", "ICU"]):
    for r, Lm in enumerate((10, 20)):
        s = dc[(dc.cohort == co) & (dc.landmark == Lm)]; a = ax[r, c]
        a.fill_between(s.threshold, s.nb_landmark_lo, s.nb_landmark_hi, color="0.85", lw=0)
        a.plot(s.threshold, s.nb_landmark, "k-", label="Landmark hazard model")
        a.plot(s.threshold, s.nb_event_naive, "k--", label="Event-level model (elapsed time for duration)")
        a.plot(s.threshold, s.nb_flag_all, "k:", label="Flag all")
        a.axhline(0, color="0.5", lw=0.8, label="Flag none")
        lo = min(-0.05, s[["nb_landmark_lo", "nb_event_naive"]].min().min() - 0.02)
        a.set_ylim(max(lo, -0.4), max(0.05, s[["nb_landmark_hi", "nb_flag_all"]].max().max() + 0.05))
        a.set_title(f"{co.replace(' (Zenodo)', '')}, in CPR at {Lm} min (n = {s.n_at_risk.iloc[0]})", fontsize=9)
        if c == 0: a.set_ylabel("Net benefit")
        if r == 1: a.set_xlabel("Threshold (chance of ROSC by 30 min)")
ax[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
fig.tight_layout(); fig.savefig(os.path.join(HERE, "results", "figS2_dca.png"), dpi=300)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
print(t17.to_string()); print(et.round(3).to_string()); print(t18.to_string())
