"""Figures 2-3 and Table 2 from results/simulation_runs.csv and results/pub_bench.csv."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv("results/simulation_runs.csv"); d = d[(d.n == 2000) & (d.tslope == 0.0)]
pol = {"cap": "Continue to 30 min", "discret": "Discretionary stop", "tor": "Rule-based stop", "inform": "Monitor-driven stop"}
mods = [("time", "ev_time", "lmm_time", "Elapsed time only"), ("base", "ev_base", None, "Baseline only"),
        ("proxy", "ev_proxy", None, "Baseline + adrenaline count"), ("sig", "ev_sig", "lmm_sig", "Baseline + monitor reading"),
        ("full", "ev_full", "lmm_full_transfer", "Baseline + reading + duration"), ("oracle", "ev_oracle", "lmm_oracle", "True model")]
fig, ax = plt.subplots(2, 4, figsize=(13, 6.5), sharey=True)
for r, bs in enumerate([0.0, 0.5]):
    for c, (p, lab) in enumerate(pol.items()):
        g = d[(d.policy == p) & (d.bS == bs)]; a = ax[r, c]; x = np.arange(len(mods))
        a.bar(x - .2, [g[e].mean() for _, e, _, _ in mods], .4, label="Event level", color="#c0504d")
        a.bar(x + .2, [g[l].mean() if l else np.nan for _, _, l, _ in mods], .4, label="Landmark-matched", color="#4f81bd")
        a.axhline(.5, color="grey", lw=.6, ls="--"); a.set_ylim(.4, 1.0); a.set_xticks(x)
        a.set_xticklabels([m[3] for m in mods], rotation=60, ha="right", fontsize=7)
        a.set_title(f"{lab}\nphysiological effect = {bs}", fontsize=8)
ax[0, 0].set_ylabel("AUROC"); ax[1, 0].set_ylabel("AUROC"); ax[0, 0].legend(fontsize=7)
plt.tight_layout(); plt.savefig("results/fig2_simulation.png", dpi=300); plt.savefig("results/fig2_simulation.pdf")
# table 2
cols = ["ev_time", "ev_base", "ev_proxy", "ev_sig", "ev_max", "ev_mean", "ev_full", "ev_oracle", "cy_time", "cy_sig", "lmm_sig", "lmm_full_transfer", "lmm_oracle"]
d.groupby(["policy", "bS"])[cols].mean().round(3).to_csv("results/table2_simulation.csv")
# fig 3 published
p = pd.read_csv("results/pub_bench.csv"); p = p[p.reported_auroc.notna()]
f, a = plt.subplots(figsize=(6, 3.2)); y = np.arange(len(p))
a.barh(y + .18, p.reported_auroc, .36, label="Reported AUROC", color="#7f7f7f")
a.barh(y - .18, p.time_only_benchmark, .36, label="Time-only benchmark", color="#c0504d")
a.set_yticks(y); a.set_yticklabels([s.split(" (")[0] for s in p.study], fontsize=7); a.set_xlim(.5, 1); a.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
a.set_xlabel("AUROC"); plt.tight_layout(); plt.savefig("results/fig3_published.png", dpi=300); plt.savefig("results/fig3_published.pdf")
print("figs done")
