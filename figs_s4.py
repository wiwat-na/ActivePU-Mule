"""Study 2 (protocol v4) figures; (c) learning x selection factorial contrasts.
Study 2 figures: (a) cumulative incidence with external reports as a competing event; (b) paired effects vs standard PU."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rev_analysis import paired
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
DS = ["paysimc", "hic", "lic", "elliptic"]; NM = {"paysimc": "PaySim", "hic": "HI-Small", "lic": "LI-Small", "elliptic": "Elliptic"}
C = pd.read_csv("results/rev4_cif.csv")
fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
for ax, d in zip(axs, DS):
    for ln, col, lab in [("cleared", "#257de0", "Cleared as negatives"), ("pu", "#f47230", "Standard PU")]:
        g = C[(C.data == d) & (C.learner == ln)]; ks = [k for k in range(1, 16) if f"det@{k}" in g]
        ax.plot(ks, [g[f"det@{k}"].mean() * 100 for k in ks], color=col, lw=2, label=f"{lab}: own investigation")
        ax.plot(ks, [g[f"ext@{k}"].mean() * 100 for k in ks], color=col, lw=1.3, ls="--", label=f"{lab}: external report first")
    ax.set_title(NM[d], fontsize=10, loc="left"); ax.set_xlabel("Rounds since mule became active"); ax.grid(axis="y", color="#e6e6e6", lw=0.8)
axs[0].set_ylabel("Cumulative incidence (%)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures_s4_cif.png", dpi=300, bbox_inches="tight")
R = pd.read_csv("results/rev4_runs.csv")
L = [("cleared", "#257de0", "Cleared as negatives (bagging)"), ("nnpu", "#9c9c9c", "nnPU"), ("nnpnu", "#7a5fd1", "nnPNU"), ("nnpnu_noise", "#1baf7a", "Noise-aware nnPNU")]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
for ax, d in zip(axs, DS):
    b = R[(R.tag == f"s4_{d}") & (R.learner == "pu")].set_index("seed").det
    for i, (ln, col, lab) in enumerate(L):
        a = R[(R.tag == f"s4_{d}") & (R.learner == ln)].set_index("seed").det
        if not len(a): continue
        o = paired(a, b, ""); y = len(L) - 1 - i
        ax.plot([o["rel_lo"] * 100, o["rel_hi"] * 100], [y, y], color=col, lw=2); ax.plot(o["rel"] * 100, y, "o", color=col, ms=8, mec="white", mew=2)
    ax.axvline(0, color="#555", lw=0.8); ax.set_title(NM[d], fontsize=10, loc="left"); ax.set_xlabel("Δ detections vs standard PU (%)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
axs[0].set_yticks(range(len(L))); axs[0].set_yticklabels([l[2] for l in L][::-1])
fig.tight_layout(); fig.savefig("figures_s4_effects.png", dpi=300, bbox_inches="tight")
CT = [("cleared_clr", "pu_clr", "#257de0", "D − B: learning, rule in both arms (primary)"), ("cleared", "pu", "#7fb2ec", "C − A: learning, original cool-down"),
      ("pu_clr", "pu", "#f47230", "B − A: rule, standard PU"), ("cleared", "pu_clr", "#9c9c9c", "C − B: learning vs rule")]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.6), sharey=True)
for ax, d in zip(axs, DS):
    for i, (a_, b_, col, lab) in enumerate(CT):
        a = R[(R.tag == f"s4_{d}") & (R.learner == a_)].set_index("seed").det; b = R[(R.tag == f"s4_{d}") & (R.learner == b_)].set_index("seed").det
        if not (len(a) and len(b)): continue
        o = paired(a, b, ""); y = len(CT) - 1 - i
        ax.plot([o["rel_lo"] * 100, o["rel_hi"] * 100], [y, y], color=col, lw=2); ax.plot(o["rel"] * 100, y, "o", color=col, ms=8, mec="white", mew=2)
    ax.axvline(0, color="#555", lw=0.8); ax.set_title(NM[d], fontsize=10, loc="left"); ax.set_xlabel("Δ (%)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
axs[0].set_yticks(range(len(CT))); axs[0].set_yticklabels([c[3] for c in CT][::-1])
fig.supxlabel("Relative difference in first discoveries (%), 95% bootstrap interval", fontsize=10); fig.tight_layout(); fig.savefig("figures_s4_factorial.png", dpi=300, bbox_inches="tight"); print("ok")
