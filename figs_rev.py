"""Revision figures: KM time-to-detection (Fig 3). Ground truth for evaluation only."""
import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
OUT = "figures/"
DS = [("paysim", "PaySim"), ("hi", "AMLworld HI-Small"), ("li", "AMLworld LI-Small"), ("elliptic", "Elliptic")]
SER = [("riskC", ["mainC", "main30"], "#257de0", "-", "Cleared as negatives"), ("risk", ["main", "main30"], "#f47230", "--", "Standard PU")]
_cache = {}
def mr_of(name):
    if name not in _cache:
        _cache[name] = np.load(f"data/{name}/mule_round.npy") if name == "elliptic" else pd.read_parquet(f"data/{name}/acc.parquet").mule_round.values
    return _cache[name]
def km(dur, ev, grid):
    S = []; s = 1.0; ts = np.unique(dur)
    surv = {}
    for t in ts:
        at = (dur >= t).sum(); e = (ev & (dur == t)).sum(); s *= 1 - e / at; surv[t] = s
    out = []; cur = 1.0
    for g in grid:
        for t in ts:
            if t <= g: cur = surv[t]
        out.append(cur)
    return np.array(out)
rows = []
fig, axs = plt.subplots(1, 4, figsize=(12, 3.1))
for ax, (d, title) in zip(axs, DS):
    mr = mr_of(d)
    for pol, tags, c, ls, lab in SER:
        curves = []
        for tg in tags:
            for f in glob.glob(f"results/{tg}/{d}_{pol}_s*.json"):
                r = json.load(open(f)); L = pd.DataFrame(r["log"]); T = int(L.t.max()) + 1
                hold = np.random.default_rng(12345).random(len(mr)) < r["cfg"]["holdout"]
                app = np.flatnonzero((mr >= r["t_start"]) & (mr < T - 1) & ~hold)
                detr = {a: tr for a, m_, tr in r["det"]}
                dur = np.array([detr.get(a, T - 1) - mr[a] for a in app], float); ev = np.array([a in detr for a in app])
                grid = np.arange(0, T - r["t_start"]); curves.append(km(dur, ev, grid))
                rows.append(dict(data=d, policy=pol, seed=r["seed"], n_mules=len(app), detected=int(ev.sum()), share_censored=1 - ev.mean(),
                                 S_end=curves[-1][-1]))
        if not curves: continue
        n = min(map(len, curves)); C = 1 - np.array([cv[:n] for cv in curves])
        lo, hi = np.percentile(C, [10, 90], axis=0); g = np.arange(n)
        ax.fill_between(g, lo, hi, color=c, alpha=0.15, lw=0, step="post"); ax.step(g, C.mean(0), where="post", color=c, lw=2, ls=ls, label=lab)
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("Rounds since mule became active"); ax.grid(axis="y", color="#e6e6e6", lw=0.8)
from matplotlib.ticker import MaxNLocator
for a in axs: a.xaxis.set_major_locator(MaxNLocator(integer=True))
axs[0].set_ylabel("Share detected (1 − KM survival)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(OUT + "fig3_time_to_detection_km.png", dpi=200)
P = pd.DataFrame(rows); P.groupby(["data", "policy"])[["n_mules", "detected", "share_censored", "S_end"]].mean().to_csv("results/rev_km.csv")
print(P.groupby(["data", "policy"])[["n_mules", "detected", "share_censored", "S_end"]].mean().round(3))

# Fig 1 (revised): cumulative detections, with n per line in the legend
S1 = [("riskC", ["mainC", "main30"], "#257de0", "-", "Cleared as negatives"), ("riskRM", ["mech2"], "#7a5fd1", ":", "Risk-matched extra negatives"),
      ("riskRN", ["mech"], "#9c9c9c", "-.", "Random extra negatives"), ("risk", ["main", "main30"], "#f47230", "--", "Standard PU")]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.3))
for ax, (d, title) in zip(axs, DS):
    for p, tags, c, ls, lab in S1:
        F = [f for tg in tags for f in glob.glob(f"results/{tg}/{d}_{p}_s*.json")]
        if not F: continue
        C = np.array([pd.DataFrame(json.load(open(f))["log"]).n_det.values for f in F]); t = np.arange(1, C.shape[1] + 1)
        lo, hi = np.percentile(C, [10, 90], axis=0); ax.fill_between(t, lo, hi, color=c, alpha=0.13, lw=0)
        ax.plot(t, C.mean(0), color=c, lw=2, ls=ls, label=f"{lab} (n = {len(F)} seeds)")
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlabel("Test round"); ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
axs[0].set_ylabel("Mules detected (cumulative)")
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.08, 0.99, 1)); fig.savefig(OUT + "fig1_learner_effect_v3.png", dpi=200)
print("fig1 ok")
