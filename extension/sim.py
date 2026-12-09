"""Simulation: elapsed-time and stopping-rule leakage in intra-arrest ROSC prediction.

Fifteen 2-min cycles (30-min cap). Each resuscitation has a baseline factor B ~ N(0,1), a latent perfusion
state S (AR(1), rho = 0.85, around a patient mean mu ~ N(0, 0.6^2)) and a monitor reading X = S + N(0, 0.7^2),
read at the end of each cycle (an EtCO2-like signal). In the cycle in which ROSC occurs the reading rises by
`jump` (the abrupt EtCO2 rise at ROSC). ROSC probability in cycle k: logit^-1(a + tslope*t + bB*B + bS*S_k).
Termination policies:
  cap      : always continue to 30 min
  discret  : stop time log-normal (median 20 min), independent of the patient
  tor      : stop at 20 min if B < 0 (like a non-shockable termination rule), else 30 min
  inform   : stop at the first reading below -1 from 10 min on (monitor-driven stopping)
Models (5-fold cross-fitted logistic regressions unless noted), event level (one row per resuscitation):
  time (-duration, no fitting), base (B), proxy (B + cumulative adrenaline count), sig (B + last reading),
  max / mean (B + whole-episode maximum or mean reading), full (B + last reading + duration), oracle (true model).
Landmark level (one row per patient-cycle, reading available at the start of the cycle), and the event model
applied at every cycle (transfer).
Metrics: event AUROC; pooled cycle AUROC; landmark-matched AUROC (concordance only within the same landmark,
so time alone = 0.5); time-only benchmarks from group quartiles (quantile interpolation) and binormal.
Usage: python sim.py [reps] [out.csv]; then python simsum.py out.csv
"""
import numpy as np, pandas as pd, sys, time
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression as LR

K = 15                              # cycles of 2 min -> 30-min cap
TK = 2.0 * np.arange(1, K + 1)      # minute at the end of cycle k


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def matched_auc(y, s, strata):
    """Concordance among pairs at the same landmark, pooled over landmarks (pair-weighted)."""
    num = den = 0.0
    for g in np.unique(strata):
        m = strata == g; yy = y[m].astype(bool); n1, n0 = yy.sum(), (~yy).sum()
        if n1 == 0 or n0 == 0: continue
        r = rankdata(s[m]); num += r[yy].sum() - n1 * (n1 + 1) / 2; den += n1 * n0
    return num / den if den else np.nan


def binormal_time_auc(d1, d0):
    """Time-only event AUROC from group medians and IQRs only (log-normal per group)."""
    def par(d):
        q1, q2, q3 = np.percentile(np.log(d), [25, 50, 75]); return q2, max((q3 - q1) / 1.349, 1e-3)
    m1, s1 = par(d1); m0, s0 = par(d0)
    return norm.cdf((m0 - m1) / np.sqrt(s1 ** 2 + s0 ** 2))


def quart(d):
    return tuple(np.percentile(d, [25, 50, 75]))


def qpu_time_auc(q1, q0, lo=0.0, G=801):
    """Time-only event AUROC from reported quartiles only (Q1, median, Q3 of duration in each group).
    Each group's quantile function is interpolated linearly through (0, Q0), (.25, Q1), (.5, Q2), (.75, Q3),
    (1, Q4) with tails extended by one IQR (Q0 floored at lo). Returns P(D_rosc < D_no) + 0.5 P(tie)."""
    def qf(q):
        a, b, c = q; iqr = c - a
        x = np.array([max(lo, a - iqr), a, b, c, c + iqr])
        return np.interp(np.linspace(0, 1, G), [0, .25, .5, .75, 1], x)
    x1 = np.sort(qf(q1)); x0 = qf(q0)
    lt = np.searchsorted(x1, x0, "left"); le = np.searchsorted(x1, x0, "right")
    return (lt.sum() + 0.5 * (le - lt).sum()) / (G * G)


def simulate(n, policy, bS, tslope, rng, a=-3.3, bB=0.6, rho=0.85, sx=0.7, jump=1.5):
    """States S[:, 0..K]; S[:, 0] is the state before cycle 1. ROSC in cycle k (1..K) depends on S[:, k].
    Monitor reading X[:, k] = S[:, k] + noise, read at the end of cycle k; in the cycle in which ROSC occurs
    the reading rises by `jump` (the abrupt EtCO2 rise at ROSC)."""
    B = rng.normal(size=n); mu = rng.normal(0, 0.6, n)
    S = np.empty((n, K + 1)); e = rng.normal(size=(n, K + 1)); S[:, 0] = mu + e[:, 0]
    for k in range(1, K + 1): S[:, k] = mu + rho * (S[:, k - 1] - mu) + np.sqrt(1 - rho ** 2) * e[:, k]
    X = S + rng.normal(0, sx, (n, K + 1))
    lp = a + tslope * (TK - TK.mean()) + bB * B[:, None] + bS * S[:, 1:]          # cycles 1..K
    rosc = rng.random((n, K)) < 1 / (1 + np.exp(-lp))
    if policy == "cap": stopk = np.full(n, K)
    elif policy == "discret":
        st = np.exp(rng.normal(np.log(20), 0.45, n)); stopk = np.clip(np.ceil(st / 2), 3, K).astype(int)
    elif policy == "tor": stopk = np.where(B < 0, 10, K)
    elif policy == "inform":
        low = (X[:, 1:] < -1) & (np.arange(K)[None, :] >= 4); stopk = np.where(low.any(1), low.argmax(1) + 1, K)
    first = np.where(rosc.any(1), rosc.argmax(1) + 1, K + 1)
    y = first <= stopk; last = np.where(y, first, stopk)   # cycles observed
    X[np.where(y)[0], first[y]] += jump
    return B, X, lp, y, last


def run_rep(n, policy, bS, tslope, seed):
    rng = np.random.default_rng(seed)
    B, X, lp, y, last = simulate(n, policy, bS, tslope, rng)
    D = 2.0 * last; i = np.arange(n)
    Xl = X[i, last]; lpl = lp[i, last - 1]                                  # reading at the end of the last cycle
    obs = np.arange(1, K + 1)[None, :] <= last[:, None]
    Xm = np.where(obs, X[:, 1:], np.nan); Xmax = np.nanmax(Xm, 1); Xmean = np.nanmean(Xm, 1)
    Fev_sig = np.c_[Xl, B]; Fev_full = np.c_[Xl, B, D / 10, (D / 10) ** 2]
    epi = rng.binomial(np.maximum(0, (D // 4).astype(int)), 0.9).astype(float)   # cumulative adrenaline doses
    Fev_base = B[:, None]; Fev_proxy = np.c_[B, epi]; Fev_max = np.c_[Xmax, B]; Fev_mean = np.c_[Xmean, B]
    pid = np.repeat(i, last); k = np.concatenate([np.arange(1, l + 1) for l in last])
    yc = np.zeros(len(pid), bool); ends = np.cumsum(last) - 1; yc[ends[y]] = True
    Xc = X[pid, k - 1]; Bc = B[pid]; Lc = 2.0 * (k - 1); lpc = lp[pid, k - 1]   # landmark: reading at cycle start
    Fc_sig = np.c_[Xc, Bc]; Fc_ev = np.c_[Xc, Bc, (Lc + 2) / 10, ((Lc + 2) / 10) ** 2]
    fold = rng.permutation(n) % 5
    P = {q: np.empty(n) for q in ("base", "proxy", "sig", "full", "max", "mean")}
    p_lm = np.empty(len(pid)); p_tr = np.empty(len(pid))
    F = dict(base=Fev_base, proxy=Fev_proxy, sig=Fev_sig, full=Fev_full, max=Fev_max, mean=Fev_mean)
    for f in range(5):
        tr, te = fold != f, fold == f; trc, tec = tr[pid], te[pid]
        for q, A in F.items():
            m = LR(max_iter=500).fit(A[tr], y[tr]); P[q][te] = m.predict_proba(A[te])[:, 1]
            if q == "full": p_tr[tec] = m.predict_proba(Fc_ev[tec])[:, 1]       # event model at each landmark
        p_lm[tec] = LR(max_iter=500).fit(Fc_sig[trc], yc[trc]).predict_proba(Fc_sig[tec])[:, 1]
    r = dict(policy=policy, bS=bS, tslope=tslope, n=n, seed=seed, rosc_rate=y.mean(), cyc_rate=yc.mean(),
             med_d1=np.median(D[y]) if y.any() else np.nan, med_d0=np.median(D[~y]) if (~y).any() else np.nan)
    ok = 3 < y.sum() < n - 3
    r.update(ev_time=auc(y, -D),
             ev_time_binormal=binormal_time_auc(D[y], D[~y]) if ok else np.nan,
             ev_time_qpu=qpu_time_auc(quart(D[y]), quart(D[~y])) if ok else np.nan,
             ev_base=auc(y, P["base"]), ev_proxy=auc(y, P["proxy"]), ev_max=auc(y, P["max"]), ev_mean=auc(y, P["mean"]),
             ev_sig=auc(y, P["sig"]), ev_full=auc(y, P["full"]), ev_oracle=auc(y, lpl),
             cy_time=auc(yc, -Lc), cy_sig=auc(yc, p_lm), cy_full_transfer=auc(yc, p_tr), cy_oracle=auc(yc, lpc),
             lmm_time=matched_auc(yc, -Lc, k), lmm_sig=matched_auc(yc, p_lm, k),
             lmm_full_transfer=matched_auc(yc, p_tr, k), lmm_oracle=matched_auc(yc, lpc, k),
             tr_mean_pred=p_tr.mean(), cy_obs=yc.mean())
    return r


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    out = sys.argv[2] if len(sys.argv) > 2 else "sim.csv"
    t0 = time.time(); rows = []; s = 0
    for n in [400, 2000]:
        for policy in ["cap", "discret", "tor", "inform"]:
            for bS in [0.0, 0.5, 1.0]:
                for tslope in [0.0, -0.04]:
                    for j in range(reps if n == 400 else max(reps // 4, 20)):
                        s += 1; rows.append(run_rep(n, policy, bS, tslope, 10_000 + s))
            print(n, policy, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); d.to_csv(out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    g = d.groupby(["n", "policy", "bS", "tslope"]).mean(numeric_only=True).drop(columns="seed")
    print(g.round(3).to_string())
    d["rev_event"] = d.ev_time > d.ev_sig; d["rev_lmm"] = d.lmm_time > d.lmm_sig
    print(d[d.bS > 0].groupby(["n", "policy", "bS"])[["rev_event", "rev_lmm"]].mean().round(3).to_string())
    print("binormal benchmark abs error:", (d.ev_time_binormal - d.ev_time).abs().describe().round(3).to_dict())
