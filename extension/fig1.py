"""Figure 1: event-level vs landmark evaluation and the four leakage routes (schematic)."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f = plt.figure(figsize=(10, 6.2)); a = f.add_axes([0.06, 0.47, 0.9, 0.48])
pts = [("Patient A", 8, True), ("Patient B", 14, True), ("Patient C", 24, False), ("Patient D", 30, False)]
for j, (lab, end, rosc) in enumerate(pts):
    y = 4 - j; a.plot([0, end], [y, y], color="#4f81bd" if rosc else "#7f7f7f", lw=5, solid_capstyle="butt")
    a.text(-0.6, y, lab, ha="right", va="center", fontsize=9)
    a.plot(end, y, marker="*" if rosc else "X", ms=13, color="#c0504d" if rosc else "black")
    a.text(end + 0.6, y, ("ROSC" if rosc else ("stopped" if end < 30 else "30-min cap reached")) + (f" at {end} min" if end < 30 else ""), va="center", fontsize=8)
for L in range(0, 31, 2):
    a.axvline(L, color="grey", lw=0.3, ls=":")
a.axvspan(10, 12, color="#f2dcdb", alpha=.6)
a.text(11, 4.65, "landmark L = 10 min:\ncompare only B, C, D\n(still in CPR); outcome = ROSC in 10-12 min", ha="center", fontsize=7.5)
a.set_xlim(-0.5, 37); a.set_ylim(0.4, 5.3); a.set_yticks([]); a.set_xlabel("Minutes from start of resuscitation (2-min cycles)")
for s in ["top", "right", "left"]: a.spines[s].set_visible(False)
a.set_title("Event level: one prediction per resuscitation, after it ended (star/cross).  Landmark level: one prediction per patient per cycle, using only data so far.", fontsize=8.5)
R = [("R1 Completed duration", "Elapsed time at the end of the\nresuscitation, or the time of evaluation"),
     ("R2 Duration proxies", "Cumulative adrenaline, number of\nshocks or interventions"),
     ("R3 End or whole-\nepisode summaries","Final, maximum, mean or trend of a\nsignal; includes the rise at ROSC"),
     ("R4 Monitor-driven termination", "Teams stop when readings are low, so\nthe last reading of non-ROSC is low"),
     ("R5 Implicit duration", "Sequence models learn the number\nof steps, even without a duration input")]
for k, (h, t) in enumerate(R):
    b = f.add_axes([0.01 + k * 0.198, 0.04, 0.188, 0.3]); b.axis("off")
    b.add_patch(plt.Rectangle((0, 0), 1, 1, fc="#fbeee6", ec="#c0504d", transform=b.transAxes))
    b.text(0.5, 0.75, h, ha="center", fontsize=7.2, weight="bold", transform=b.transAxes)
    b.text(0.5, 0.32, t, ha="center", fontsize=6.8, transform=b.transAxes)
plt.savefig("results/fig1_design.png", dpi=300); plt.savefig("results/fig1_design.pdf"); print("fig1 done")
