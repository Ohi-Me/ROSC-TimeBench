"""Figure 3 (published benchmark with CIs; calibration by landmark window), Supplementary Fig. S1 (study flow) and supplementary tables."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = pd.read_csv("results/pub_bench.csv", dtype={"pmid": str}); p = p[p.reported_auroc.notna()].reset_index(drop=True)
r3 = pd.read_csv("results/real3.csv")
f, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[1.15, 1]))
y = np.arange(len(p))
a.barh(y + .18, p.reported_auroc, .36, label="Reported AUROC", color="#7f7f7f")
a.barh(y - .18, p.time_only_benchmark, .36, xerr=[p.time_only_benchmark - p.bench_ci_low, p.bench_ci_high - p.time_only_benchmark],
       label="Time-only benchmark (95% CI)", color="#c0504d", error_kw=dict(lw=.8, capsize=2))
a.set_yticks(y); a.set_yticklabels([s.split(" (")[0] for s in p.study], fontsize=7); a.set_xlim(.5, 1); a.set_xlabel("AUROC")
a.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False); a.set_title("A", loc="left", fontweight="bold")
c = r3[(r3.part == "calibration") & r3.group.str.contains("min")]
cols = {"ED (Zenodo)": "#4f81bd", "CAAM": "#9bbb59", "ICU": "#8064a2"}; xs = np.arange(3)
for j, (co, col) in enumerate(cols.items()):
    g = c[c.cohort == co]; off = (j - 1) * 0.26
    b.bar(xs + off, g.event_model_every_cycle, .24, color=col, alpha=.35, edgecolor=col, label=f"{co.split(' ')[0]}: event model at every cycle")
    b.plot(xs + off, g.landmark_model, "o", color=col, ms=5, label=f"{co.split(' ')[0]}: landmark model")
    b.plot(xs + off, g.observed, "k_", ms=12, mew=2)
b.set_xticks(xs); b.set_xticklabels(["0–10 min", "10–20 min", "20–30 min"]); b.set_ylabel("Probability of ROSC in the next cycle")
b.plot([], [], "k_", ms=12, mew=2, label="observed"); b.legend(fontsize=6, ncol=2, loc="upper right", frameon=False); b.set_ylim(0, 0.95)
b.set_title("B", loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig("results/fig3_published_calibration.png", dpi=300); plt.savefig("results/fig3_published_calibration.pdf")
# study flow
fl = plt.figure(figsize=(7, 5)); ax = fl.add_axes([0, 0, 1, 1]); ax.axis("off")
box = lambda x, y, t: ax.text(x, y, t, ha="center", va="center", fontsize=8, bbox=dict(boxstyle="square,pad=0.5", fc="white", ec="black"))
box(.27, .9, "PubMed\n359 records"); box(.73, .9, "Europe PMC\n443 records")
box(.5, .7, "Records screened (titles and abstracts)\n462 (340 Europe PMC records already in PubMed set)")
box(.5, .5, "Assessed for eligibility\nPubMed 50; Europe PMC 24")
box(.85, .5, "Excluded: 10\n(no ROSC or termination outcome,\nnon-intra-arrest information,\nanimal study)")
box(.5, .28, "Included\n64 studies (PubMed 42; Europe PMC 22)")
for (x1, y1, x2, y2) in [(.27, .86, .45, .74), (.73, .86, .55, .74), (.5, .66, .5, .54), (.5, .46, .5, .32), (.62, .5, .73, .5)]:
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->"))
fl.savefig("results/figS1_flow.png", dpi=300)
# tables
s = pd.read_csv("results/sim3_sens.csv"); s["qpu_err"] = s.ev_time_qpu - s.ev_time; s["full_gt_oracle"] = (s.ev_full > s.ev_oracle).astype(float)
t = s.groupby(["par", "val", "policy", "bS"])[["ev_time", "ev_sig", "ev_full", "ev_oracle", "lmm_sig", "lmm_oracle", "full_gt_oracle", "qpu_err"]].mean().round(3).reset_index()
t = t[t.policy.isin(["cap", "inform"])]; t.to_csv("results/tableS6_sensitivity.csv", index=False)
q = pd.read_csv("results/sim3_seq.csv"); q = q.groupby(["policy", "bS", "jump"])[["ev_time", "ev_base", "ev_sig", "ev_hgb_nan", "ev_lstm_pad", "ev_lstm_packed", "ev_oracle"]].mean().round(3).reset_index()
q.to_csv("results/tableS8_sequence.csv", index=False)
k = r3[r3.part.isin(["calibration", "decision"])].copy()
k = k[["cohort", "part", "group", "n", "observed", "landmark_model", "event_model_every_cycle", "flagged", "rosc_among_flagged", "auroc"]]
k.round(3).fillna("").to_csv("results/tableS9_calibration_decision.csv", index=False)
r3[r3.cohort == "CAAM EtCO2"][["group", "n", "observed", "landmark_model", "ci_low", "ci_high"]].round(3).to_csv("results/tableS10_etco2.csv", index=False)
print("figs2 done"); print(t.to_string())
# clearer column names for the supplement
k2 = r3[r3.part.isin(["calibration", "decision"])].copy()
k2 = k2.rename(columns={"landmark_model": "predicted", "event_model_every_cycle": "event_model_at_every_cycle"})
k2 = k2[~k2.group.str.contains("< 5%")]
k2["group"] = k2.group.str.replace(" | stop if < 10%", "; flag if < 10%", regex=False)
k2[["cohort", "part", "group", "n", "observed", "predicted", "event_model_at_every_cycle", "flagged", "rosc_among_flagged", "auroc"]].round(3).fillna("").to_csv("results/tableS9_calibration_decision.csv", index=False)
e = r3[r3.cohort == "CAAM EtCO2"].rename(columns={"group": "summary", "n": "patients_or_rows", "observed": "rosc_events", "landmark_model": "auroc"})
e[["summary", "patients_or_rows", "rosc_events", "auroc", "ci_low", "ci_high"]].round(3).to_csv("results/tableS10_etco2.csv", index=False)
pl = r3[r3.part == "per-landmark AUROC"].rename(columns={"group": "landmark", "observed": "rosc_events", "landmark_model": "auroc_baseline_time_landmark_model", "event_model_every_cycle": "landmark_matched_auroc"})
pl[["cohort", "landmark", "n", "rosc_events", "auroc_baseline_time_landmark_model", "landmark_matched_auroc"]].round(3).fillna("").to_csv("results/tableS11_per_landmark.csv", index=False)
print(pl.round(3).to_string())
