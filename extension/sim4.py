"""End-time-stratified evaluation (Huang et al. reply, Resuscitation 2026:111427) versus landmark-matched AUROC.
Events are grouped by the cycle in which they ended (ROSC or termination); within a group all events share the
same elapsed time, so time alone has AUROC 0.5. We ask whether a monitor reading taken one cycle before the end
(so no peri-ROSC rise) discriminates within end-time groups when it has NO effect on ROSC (bS = 0), under each
termination policy, and compare with the landmark-matched AUROC of the same reading among patients still in CPR.
Usage: python sim4.py [reps]  (default 50; seeds 90 000 + run number)."""
import numpy as np, pandas as pd, sys, time
from sim import simulate, matched_auc, K

def rep(n, policy, bS, seed):
    rng = np.random.default_rng(seed)
    B, X, lp, y, last = simulate(n, policy, bS, 0.0, rng)
    i = np.arange(n)
    Xlag = X[i, last - 1]            # reading at the start of the final cycle (before any rise at ROSC)
    Xend = X[i, last]                # reading at the end of the final cycle (includes rise at ROSC)
    lpe = lp[i, last - 1]
    pid = np.repeat(i, last); k = np.concatenate([np.arange(1, l + 1) for l in last])
    yc = np.zeros(len(pid), bool); yc[(np.cumsum(last) - 1)[y]] = True
    Xc = X[pid, k - 1]; lpc = lp[pid, k - 1]
    both = [g for g in np.unique(last) if 0 < y[last == g].sum() < (last == g).sum()]
    return dict(policy=policy, bS=bS, n=n, seed=seed, rosc=y.mean(), strata_with_both=len(both),
                share_events_in_mixed_strata=np.isin(last, both).mean(),
                end_X_lag=matched_auc(y, Xlag, last), end_X_end=matched_auc(y, Xend, last), end_oracle=matched_auc(y, lpe, last),
                lmm_X=matched_auc(yc, Xc, k), lmm_oracle=matched_auc(yc, lpc, k))

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    rows = []; s = 0; t0 = time.time()
    for policy in ["cap", "discret", "tor", "inform"]:
        for bS in [0.0, 0.5, 1.0]:
            for j in range(reps):
                s += 1; rows.append(rep(2000, policy, bS, 90_000 + s))
        print(policy, round(time.time() - t0), flush=True)
    d = pd.DataFrame(rows); d.to_csv("results/sim4_endstrat.csv", index=False)
    g = d.groupby(["policy", "bS"]).agg(['mean', lambda x: np.nanpercentile(x, 2.5), lambda x: np.nanpercentile(x, 97.5)]).drop(columns=["n", "seed"])
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    m = d.groupby(["policy", "bS"]).mean(numeric_only=True).drop(columns=["n", "seed"]).round(3)
    print(m.to_string())
    print("\nshare of runs with end-stratified AUROC of lagged reading > 0.55 when bS=0:")
    print(d[d.bS == 0].groupby("policy").end_X_lag.apply(lambda x: (x > 0.55).mean()).round(2).to_string())
    m.to_csv("results/tableS15_endstrat.csv")
