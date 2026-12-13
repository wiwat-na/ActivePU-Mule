import json, glob, re, numpy as np, pandas as pd
rows = []
for lr, pre in [("Standard PU", "dev"), ("Cleared", "devC")]:
    for d in ["paysim", "hi", "li", "elliptic"]:
        for f in glob.glob(f"results/{pre}_{d}/*.json"):
            r = json.load(open(f)); b = f.split("/")[-1]
            cfg = re.sub(r"_s\d+\.json", "", b).replace(d + "_", "")
            rows.append(dict(learner=lr, data=d, cfg=cfg, seed=r["seed"], det=pd.DataFrame(r["log"]).n_det.sum()))
D = pd.DataFrame(rows)
S = D.groupby(["learner", "data", "cfg"]).det.agg(["mean", "std", "size"]).reset_index()
out = []
for (lr, d), g in S.groupby(["learner", "data"]):
    g = g.sort_values("mean", ascending=False)
    out.append(dict(learner=lr, data=d, n_cfg=len(g), best=g.cfg.iloc[0], best_mean=g["mean"].iloc[0], second=g.cfg.iloc[1], second_mean=g["mean"].iloc[1],
                    risk_mean=float(g[g.cfg.str.contains("risk")]["mean"].iloc[0]) if g.cfg.str.contains("risk").any() else np.nan,
                    worst_mean=g["mean"].iloc[-1], seeds=int(g["size"].max())))
O = pd.DataFrame(out); O.to_csv("results/tuning_surface_summary.csv", index=False); S.to_csv("results/tuning_surface_full.csv", index=False)
print(O.round(1).to_string())
