import pandas as pd, sys
d = pd.read_csv(sys.argv[1])
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
cols = ["rosc_rate", "cyc_rate", "med_d1", "med_d0", "ev_time", "ev_time_binormal", "ev_time_qpu", "ev_base", "ev_proxy", "ev_max", "ev_mean", "ev_sig", "ev_full", "ev_oracle",
        "cy_time", "cy_sig", "cy_full_transfer", "cy_oracle", "lmm_time", "lmm_sig", "lmm_full_transfer", "lmm_oracle", "tr_mean_pred", "cy_obs"]
print(d.groupby(["n", "policy", "bS", "tslope"])[cols].mean().round(3).to_string())
d["rev_event"] = d.ev_time > d.ev_sig; d["rev_lmm"] = d.lmm_time > d.lmm_sig
d["full_beats_oracle_event"] = d.ev_full > d.ev_oracle
print(d.groupby(["n", "policy", "bS"])[["rev_event", "rev_lmm", "full_beats_oracle_event"]].mean().round(3).to_string())
e = (d.ev_time_binormal - d.ev_time)
print("binormal benchmark error: mean %.3f, mean abs %.3f, 95%% abs %.3f" % (e.mean(), e.abs().mean(), e.abs().quantile(.95)))
print(d.assign(err=e).groupby("policy").err.agg(["mean", lambda s: s.abs().mean()]).round(3).to_string())
e2 = (d.ev_time_qpu - d.ev_time)
print("quartile benchmark error: mean %.3f, mean abs %.3f, 95%% abs %.3f" % (e2.mean(), e2.abs().mean(), e2.abs().quantile(.95)))
print(d.assign(err=e2).groupby("policy").err.agg(["mean", lambda s: s.abs().mean()]).round(3).to_string())
print("proxy minus baseline (event):", (d.ev_proxy - d.ev_base).groupby(d.policy).mean().round(3).to_dict())
print("stopping-rule leakage, bS=0, event signal minus baseline:", (d.ev_sig - d.ev_base)[d.bS == 0].groupby(d.policy[d.bS == 0]).mean().round(3).to_dict())
print("same at landmark-matched level (lmm_sig) vs 0.5-time:", d[d.bS == 0].groupby("policy").lmm_sig.mean().round(3).to_dict())
print("whole-episode summaries minus last-reading model (event):", d.groupby(["policy", "bS"])[["ev_sig", "ev_max", "ev_mean", "ev_base"]].mean().round(3).to_string())
print("peri-ROSC: event model with last reading at bS=0 vs baseline:", (d.ev_sig - d.ev_base)[d.bS == 0].groupby(d.policy[d.bS == 0]).mean().round(3).to_dict())
