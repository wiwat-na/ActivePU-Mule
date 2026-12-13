"""Summaries + statistics for a results tag. Ground truth used here is evaluation-only."""
import json, glob, sys, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
tag = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "pax"
def km_median(dur, event):
    # Kaplan-Meier median survival time and S(t) helper
    order = np.argsort(dur); d, e = dur[order], event[order]; n = len(d); S = 1.0; med = np.inf; out = []
    for t in np.unique(d):
        m = d == t; at = (d >= t).sum(); ev = (e & m).sum()
        S *= 1 - ev / at; out.append((t, S))
        if S <= 0.5 and med == np.inf: med = t
    return med, out
rows = []
for f in sorted(glob.glob(f"results/{tag}/*.json")):
    r = json.load(open(f)); L = pd.DataFrame(r["log"]); name = r["data"]
    meta = json.load(open(f"data/{name}/meta.json")); H = meta["round_hours"]
    mr = (np.load(f"data/{name}/mule_round.npy") if name == "elliptic" else pd.read_parquet(f"data/{name}/acc.parquet").mule_round.values)
    hold = np.random.default_rng(12345).random(len(mr)) < r["cfg"]["holdout"]
    T = int(L.t.max()) + 1
    app = np.flatnonzero((mr >= 0) & (mr < T - 1) & ~hold)
    detr = {a: tr for a, m_, tr in r["det"]}
    dur = np.array([(detr.get(a, T - 1)) - mr[a] for a in app], float) * H
    ev = np.array([a in detr for a in app])
    med, _ = km_median(dur, ev)
    within = 72 if H <= 24 else 6 * H  # detected within 72h (Elliptic: within 6 time steps)
    pol = re.sub(r"_s\d+\.json", "", f.split("/")[-1]).replace(name + "_", "")
    rows.append(dict(data=name, policy=pol, seed=r["seed"], det=L.n_det.iloc[-1], inv=L.n_inv.iloc[-1],
                     prec=L.n_det.iloc[-1] / L.n_inv.iloc[-1], recall=L.n_det.iloc[-1] / L.appeared.iloc[-1],
                     auc_recall=float((L.n_det / L.appeared).mean()), ap=r["ckpt"][-1][2] if r["ckpt"] else np.nan,
                     ttd_med_h=med, ttd_det_med_h=float(np.median(dur[ev])) if ev.any() else np.nan, det_within=float(((dur <= within) & ev).mean()), fa=L.n_fa.iloc[-1], B=r["B"]))
df = pd.DataFrame(rows); df.to_csv(f"results/{tag}_runs.csv", index=False)
mets = ["det", "prec", "recall", "auc_recall", "ap", "det_within", "ttd_det_med_h"]
summ = df.groupby(["data", "policy"])[mets].agg(["mean", "std"]); summ.to_csv(f"results/{tag}_summary.csv")
pd.set_option("display.width", 250)
print(df.groupby(["data", "policy"])[mets].mean().round(4).to_string())
# paired Wilcoxon (common random numbers => seed-paired), Holm within dataset x metric
out = []
for d, g in df.groupby("data"):
    piv = {m: g.pivot(index="seed", columns="policy", values=m) for m in ["det", "auc_recall", "ap"]}
    for m, pv in piv.items():
        refs = [c for c in pv.columns if c.startswith(ref)]
        for rf in refs:
            ps = []
            for b in [c for c in pv.columns if not c.startswith("pax")]:
                x = pv[[rf, b]].dropna()
                p = wilcoxon(x[rf], x[b]).pvalue if len(x) >= 5 and (x[rf] != x[b]).any() else 1.0
                ps.append([d, m, rf, b, x[rf].mean() - x[b].mean(), p])
            ps.sort(key=lambda z: z[-1]); k = len(ps)
            for i, z in enumerate(ps): z.append(min(1, z[-1] * (k - i)))
            out += ps
W = pd.DataFrame(out, columns=["data", "metric", "pax", "baseline", "diff", "p", "p_holm"]); W.to_csv(f"results/{tag}_wilcoxon.csv", index=False)
print(W.round(4).to_string())
