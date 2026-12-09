"""Open datasets, part 3:
 (a) calibration by landmark window: landmark hazard model vs event-level model applied at every cycle;
 (b) per-landmark (incident/dynamic) AUROCs and their pair-weighted average (= landmark-matched AUROC);
 (c) decision impact: a futility rule 'stop if predicted chance of ROSC within 30 min < threshold' at 10 and 20 min,
     using (i) the event-level model with completed duration, read with elapsed time in place of duration (naive use),
     (ii) a landmark discrete-time hazard model (remaining chance = 1 - prod(1 - h) over the remaining cycles);
 (d) CAAM minute-level EtCO2: event-level summaries vs the value available at each landmark.
"""
import sys, os, numpy as np, pandas as pd, pyreadstat
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
import rosc_timebench as tb
from sim import matched_auc, auc
from sklearn.linear_model import LogisticRegression as LR
from data_ihca import load_ihca
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
Z, C = tb.load(DATA)
x = load_ihca(DATA)
rh = x["First documented pulseless rhythm"].astype(str)
I = dict(t=pd.to_numeric(x["TIME IN MIN"], errors="coerce").values.astype(float),
         y=x["Reason resuscitation ended"].astype(str).str.startswith("Survived").astype(float).values,
         X=np.c_[x["Age at Event"].astype(float), (x["Gender"] == "Male").astype(float).where(x["Gender"].notna()),
                 rh.str.contains("Fibrillation|Tachycardia").astype(float), x["Acute Physiology Score (APS)"].astype(float)])
rows = []; R = lambda **k: rows.append(k)
GRID = np.arange(0, 30, 2.0)


def analyse(name, d, cap=30, seed=0):
    D = tb.build(d["t"], d["y"], d["X"], cap); P = tb.crossfit(D, seed)
    n, pid, L, X, e, yv, C = D["n"], D["pid"], D["L"], D["X"], D["e"], D["y"], D["C"]
    # (a) calibration
    for lo, hi in ((0, 10), (10, 20), (20, 30)):
        r = (L >= lo) & (L < hi)
        R(cohort=name, part="calibration", group=f"{lo}-{hi} min", n=int(r.sum()), observed=e[r].mean(),
          landmark_model=P["lm_full"][r].mean(), event_model_every_cycle=P["transfer"][r].mean())
    R(cohort=name, part="calibration", group="slope (all cycles)", n=len(L), observed=np.nan,
      landmark_model=tb.cal_slope(P["lm_full"], e), event_model_every_cycle=tb.cal_slope(P["transfer"], e))
    # (b) per-landmark AUROC and the pair-weighted average
    k = (L / 2).astype(int); num = den = 0.0
    for kk in np.unique(k):
        r = k == kk; c1, c0 = int(e[r].sum()), int((1 - e[r]).sum())
        if c1 and c0:
            a = auc(e[r], P["lm_full"][r]); num += a * c1 * c0; den += c1 * c0
            R(cohort=name, part="per-landmark AUROC", group=f"L={2*kk} min", n=int(r.sum()), observed=c1, landmark_model=a, event_model_every_cycle=np.nan)
    R(cohort=name, part="per-landmark AUROC", group="pair-weighted mean", n=len(L), observed=np.nan,
      landmark_model=num / den, event_model_every_cycle=matched_auc(e, P["lm_full"], k))
    # (c) decision impact
    fold = np.random.default_rng(seed).permutation(n) % 10; h = np.zeros((n, len(GRID))); naive = np.zeros((n, len(GRID)))
    Llast = L[D["last"]]
    for q in range(10):
        tr, te = fold != q, fold == q; TR = fold[pid] != q
        Xr_tr, _ = tb.scale(X[pid[TR]], X[te]); _, Xte = tb.scale(X[pid[TR]], X[te])
        m = LR(C=.3, max_iter=1000).fit(np.c_[Xr_tr, tb.tf(L[TR])], e[TR])
        a_tr, a_te = tb.scale(X[tr], X[te])
        me = LR(C=.3, max_iter=1000).fit(np.c_[a_tr, tb.tf(Llast[tr])], yv[tr])
        for j, g in enumerate(GRID):
            h[te, j] = m.predict_proba(np.c_[Xte, tb.tf(np.full(te.sum(), g))])[:, 1]
            naive[te, j] = me.predict_proba(np.c_[a_te, tb.tf(np.full(te.sum(), g))])[:, 1]
    remain = 1 - np.cumprod((1 - h)[:, ::-1], 1)[:, ::-1]          # chance of ROSC from landmark j to 30 min
    for Lm in (10.0, 20.0):
        j = int(Lm / 2); risk = C > j                             # still in CPR at Lm (has a cycle starting at Lm)
        yr = yv[risk]
        for lab, p in (("event model, completed duration (naive)", naive[risk, j]), ("landmark hazard model", remain[risk, j])):
            for th in (0.05, 0.10):
                f = p < th
                R(cohort=name, part="decision", group=f"L={int(Lm)} min | {lab} | stop if < {th:.0%}", n=int(risk.sum()),
                  observed=yr.mean(), landmark_model=p.mean(), event_model_every_cycle=np.nan,
                  flagged=int(f.sum()), rosc_among_flagged=int(yr[f].sum()), auroc=auc(yr, p) if 0 < yr.sum() < len(yr) else np.nan)
    print(name, "done", flush=True)


for nm, d in (("ED (Zenodo)", Z), ("CAAM", C), ("ICU", I)):
    analyse(nm, d)

# (d) CAAM EtCO2
d, _ = pyreadstat.read_dta(os.path.join(DATA, "mbwykx585m_cleandataset_anonymous.dta")); d = d[d.id_caam.notna()].reset_index(drop=True)
et = np.array([[d[f"_etco2{k}"].iloc[i] for k in range(1, 41)] for i in range(len(d))], float)
fix = lambda s: s.where(s > -600, s + 1440)
rt = fix((d.firstROSC - d.time_ALS) / 60000).values; st = fix((d.stopRCP - d.time_ALS) / 60000).values
y = d.firstROSC.notna().values.astype(int); end = np.where(y == 1, rt, st); has = np.isfinite(et).any(1)
mins = np.arange(1, 41)
post = [(np.isfinite(et[i]) & (mins > np.floor(end[i]))).any() for i in range(len(d))]
def lastval(i, upto):
    v = np.where(np.isfinite(et[i]) & (mins <= upto))[0]; return et[i, v[-1]] if len(v) else np.nan
F = {"last value in the whole record": [lastval(i, 40) for i in range(len(d))],
     "maximum over the whole record": [np.nanmax(et[i]) if has[i] else np.nan for i in range(len(d))],
     "mean over the whole record": [np.nanmean(et[i]) if has[i] else np.nan for i in range(len(d))],
     "last value before the outcome minute": [lastval(i, np.floor(end[i]) - 1) for i in range(len(d))],
     "first value": [et[i, np.argmax(np.isfinite(et[i]))] if has[i] else np.nan for i in range(len(d))]}
rng = np.random.default_rng(1); idx = np.where(has)[0]
print("CAAM EtCO2: patients with any value", has.sum(), "| ROSC", int(y[has].sum()), "| with values after the outcome minute", int(np.sum(np.array(post)[has])), "(ROSC:", int(np.sum(np.array(post)[has & (y == 1)])), ")")
for k, v in F.items():
    v = np.array(v, float); ok = idx[np.isfinite(v[idx])]
    est = auc(y[ok], v[ok]); bs = []
    for _ in range(2000):
        s = rng.choice(ok, len(ok));
        if 0 < y[s].sum() < len(s): bs.append(auc(y[s], v[s]))
    R(cohort="CAAM EtCO2", part="EtCO2 event level", group=k, n=len(ok), observed=int(y[ok].sum()), landmark_model=est,
      event_model_every_cycle=np.nan, ci_low=np.quantile(bs, .025), ci_high=np.quantile(bs, .975))
# landmark rows: in CPR at L (end > L), L < 30, value known by minute L, outcome ROSC in (L, L+2]
lr = []
for i in idx:
    for Lm in np.arange(2, 30, 2.0):
        if end[i] > Lm:
            v = lastval(i, Lm)
            if np.isfinite(v): lr.append((i, Lm, v, int(y[i] == 1 and Lm < rt[i] <= Lm + 2)))
lr = np.array(lr); pi, Lm, v, ev = lr[:, 0].astype(int), lr[:, 1], lr[:, 2], lr[:, 3].astype(int)
est = matched_auc(ev, v, (Lm / 2).astype(int)); pooled = auc(ev, v); bs = []
for _ in range(2000):
    s = rng.choice(np.unique(pi), len(np.unique(pi))); r = np.concatenate([np.where(pi == q)[0] for q in s])
    if 0 < ev[r].sum() < len(r):
        try: bs.append(matched_auc(ev[r], v[r], (Lm[r] / 2).astype(int)))
        except Exception: pass
bs = [b for b in bs if np.isfinite(b)]
R(cohort="CAAM EtCO2", part="EtCO2 landmark", group="value available at the landmark (matched)", n=len(ev), observed=int(ev.sum()),
  landmark_model=est, event_model_every_cycle=pooled, ci_low=np.quantile(bs, .025) if bs else np.nan, ci_high=np.quantile(bs, .975) if bs else np.nan)
out = pd.DataFrame(rows); out.to_csv(os.path.join(HERE, "results", "real3.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 200)
print(out.round(3).to_string())
