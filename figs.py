import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
COL = {"paxOwn": "#257de0", "risk": "#f47230", "unc": "#00b894", "randrisk": "#f2a600"}
LAB = {"paxOwn": "PAX", "risk": "Risk-only", "unc": "Uncertainty", "randrisk": "Randomized risk"}
LS = {"paxOwn": "-", "risk": "--", "unc": ":", "randrisk": "-."}
DS = [("paysim", "PaySim", 24), ("hi", "AMLworld HI-Small", 12), ("li", "AMLworld LI-Small", 12), ("elliptic", "Elliptic", 336)]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.0))
for ax, (d, title, H) in zip(axs, DS):
    for p in COL:
        curves = [pd.DataFrame(json.load(open(f))["log"]).n_det.values for f in glob.glob(f"results/main/{d}_{p}_s*.json")]
        C = np.array(curves); t = np.arange(1, C.shape[1] + 1)
        m = C.mean(0); lo, hi = np.percentile(C, [10, 90], axis=0)
        ax.fill_between(t, lo, hi, color=COL[p], alpha=0.15, lw=0)
        ax.plot(t, m, color=COL[p], lw=2, ls=LS[p], label=LAB[p])
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("Test round"); ax.grid(axis="y", color="#e6e6e6", lw=0.8)
axs[0].set_ylabel("Mules detected (cumulative)")
axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig1_cumulative_detections_standardPU.png", dpi=200)
# Fig 2: detection vs learning trade-off (legend + markers, no point labels)
R = pd.read_csv("results/main_runs.csv")
MK = {"paxOwn": ("o", COL["paxOwn"], "PAX"), "risk": ("s", COL["risk"], "Risk-only"), "unc": ("^", COL["unc"], "Uncertainty"),
      "randrisk": ("D", COL["randrisk"], "Randomized risk"), "paxTr": ("o", "#9c9c9c", "PAX-transfer"),
      "random": ("x", "#9c9c9c", "Random"), "div": ("v", "#9c9c9c", "Diversity"), "c2al": ("P", "#9c9c9c", "C²AL-style")}
fig, axs = plt.subplots(1, 4, figsize=(12, 3.3))
for ax, (d, title, H) in zip(axs, DS):
    g = R[R.data == d].groupby("policy")[["det", "ap"]].mean(); base = g.loc["risk", "det"]
    for p, (m, c, lab) in MK.items():
        if p not in g.index: continue
        ax.scatter(g.loc[p, "det"] / base, g.loc[p, "ap"], s=55, marker=m, color=c,
                   edgecolor="white" if m not in "xP" else None, lw=1.2, zorder=3, label=lab)
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("Detections relative to risk-only"); ax.grid(color="#eeeeee", lw=0.8)
axs[0].set_ylabel("Hold-out average precision")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig("figures/fig2_detection_vs_learning.png", dpi=200)
print("ok")
