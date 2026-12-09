"""Simulation extension.
Part 1 (route R5, implicit duration): event-level sequence models that never receive duration as a feature:
  gradient boosting on the reading sequence with missing values after the end (hgb_nan),
  an LSTM on the zero-padded sequence (lstm_pad) and an LSTM run only over the observed steps (lstm_packed).
Part 2: one-at-a-time sensitivity of the main simulation to jump, measurement noise, autocorrelation and ROSC rate.
Usage: python sim3.py seq|sens reps out.csv
"""
import sys, os, time, numpy as np, pandas as pd
from multiprocessing import Pool
from sim import simulate, run_rep, auc, K
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression as LR


def lstm_fit_predict(Xtr, Ltr, ytr, Xte, Lte, packed, seed, epochs=25):
    import torch; torch.set_num_threads(1); torch.manual_seed(seed)
    class Net(torch.nn.Module):
        def __init__(s): super().__init__(); s.l = torch.nn.LSTM(2, 16, batch_first=True); s.o = torch.nn.Linear(16, 1)
        def forward(s, x, L):
            h, _ = s.l(x)
            idx = (L - 1) if packed else torch.full_like(L, x.shape[1] - 1)   # last observed step vs last padded step
            return s.o(h[torch.arange(len(L)), idx]).squeeze(1)
    net = Net(); opt = torch.optim.Adam(net.parameters(), 1e-2); lossf = torch.nn.BCEWithLogitsLoss()
    xt, lt, yt = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Ltr), torch.tensor(ytr, dtype=torch.float32)
    g = np.random.default_rng(seed)
    for _ in range(epochs):
        for b in np.array_split(g.permutation(len(yt)), max(1, len(yt) // 128)):
            opt.zero_grad(); lossf(net(xt[b], lt[b]), yt[b]).backward(); opt.step()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xte, dtype=torch.float32), torch.tensor(Lte))).numpy()


def seq_rep(args):
    n, policy, bS, jump, seed = args
    rng = np.random.default_rng(seed); B, X, lp, y, last = simulate(n, policy, bS, 0.0, rng, jump=jump)
    i = np.arange(n); D = 2.0 * last; obs = np.arange(1, K + 1)[None, :] <= last[:, None]
    Xs = np.where(obs, X[:, 1:], np.nan)                                    # readings of observed cycles only
    F_hgb = np.c_[Xs, B]
    seqpad = np.stack([np.nan_to_num(Xs, nan=0.0), np.repeat(B[:, None], K, 1)], 2)
    fold = rng.permutation(n) % 5; p = {k: np.empty(n) for k in ("hgb_nan", "lstm_pad", "lstm_packed", "base", "sig")}
    for f in range(5):
        tr, te = fold != f, fold == f
        p["hgb_nan"][te] = HGB(max_iter=200, random_state=seed).fit(F_hgb[tr], y[tr]).predict_proba(F_hgb[te])[:, 1]
        p["base"][te] = LR().fit(B[tr, None], y[tr]).predict_proba(B[te, None])[:, 1]
        Fs = np.c_[X[i, last], B]; p["sig"][te] = LR().fit(Fs[tr], y[tr]).predict_proba(Fs[te])[:, 1]
        for packed, k in ((False, "lstm_pad"), (True, "lstm_packed")):
            p[k][te] = lstm_fit_predict(seqpad[tr], last[tr], y[tr], seqpad[te], last[te], packed, seed + f)
    r = dict(policy=policy, bS=bS, jump=jump, n=n, seed=seed, ev_time=auc(y, -D), ev_oracle=auc(y, lp[i, last - 1]))
    r.update({"ev_" + k: auc(y, v) for k, v in p.items()})
    return r


def sens_rep(args):
    policy, bS, par, val, seed = args
    r = run_rep(2000, policy, bS, 0.0, seed, **{par: val}); r.update(par=par, val=val); return r


if __name__ == "__main__":
    mode, reps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    P = ["cap", "discret", "tor", "inform"]
    if mode == "seq":
        jobs = [(1000, pol, bS, j, 50_000 + s) for s, (pol, bS, j, _) in
                enumerate([(pol, bS, j, r) for pol in P for bS in (0.0, 0.5) for j in (0.0, 1.5) for r in range(reps)])]
        f = seq_rep; keys = ["policy", "bS", "jump"]
    else:
        grid = [("jump", v) for v in (0.0, 0.75, 3.0)] + [("sx", v) for v in (0.35, 1.4)] + \
               [("rho", v) for v in (0.6, 0.95)] + [("a", v) for v in (-4.0, -2.6)] + [("base", 0.0)]
        jobs = [(pol, bS, par, val, 70_000 + s) for s, (pol, bS, par, val, _) in
                enumerate([(pol, bS, par, val, r) for pol in P for bS in (0.0, 0.5) for par, val in grid for r in range(reps)])]
        jobs = [(a, b, c, d, e) if c != "base" else (a, b, "jump", 1.5, e) for a, b, c, d, e in jobs]   # base = default settings
        f = sens_rep; keys = ["par", "val", "policy", "bS"]
    t0 = time.time()
    with Pool(int(os.environ.get("NCPUS", 8))) as pool: rows = pool.map(f, jobs, chunksize=1)
    d = pd.DataFrame(rows); d.to_csv(out, index=False); print(mode, len(d), "runs", round(time.time() - t0), "s")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    cols = [c for c in d.columns if c.startswith(("ev_", "lmm_"))]
    print(d.groupby(keys)[cols].mean().round(3).to_string())
    if mode == "seq":
        print("share of runs where model beats oracle at event level:")
        print(d.assign(**{c + "_gt_oracle": d[c] > d.ev_oracle for c in ("ev_hgb_nan", "ev_lstm_pad", "ev_lstm_packed")})
              .groupby(keys)[[c + "_gt_oracle" for c in ("ev_hgb_nan", "ev_lstm_pad", "ev_lstm_packed")]].mean().round(2).to_string())
    else:
        d["full_gt_oracle"] = d.ev_full > d.ev_oracle; d["qpu_err"] = d.ev_time_qpu - d.ev_time
        print(d.groupby(["par", "val", "policy", "bS"])[["full_gt_oracle", "qpu_err"]].mean().round(3).to_string())
