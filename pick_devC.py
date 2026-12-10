import json, glob, re, pandas as pd, numpy as np
best = {}
for d in ["paysim", "hi", "li", "elliptic"]:
    rows = []
    for f in glob.glob(f"results/devC_{d}/pax_*.json"):
        r = json.load(open(f)); L = pd.DataFrame(r["log"])
        rows.append(dict(cfg=re.sub(r"_s\d+\.json", "", f.split("/")[-1]), auc=L.n_det.sum(), prm=json.dumps(r["prm"])))
    g = pd.DataFrame(rows).groupby(["cfg", "prm"]).auc.mean().sort_values(ascending=False)
    best[d] = json.loads(g.index[0][1]); print(d, g.index[0][0], round(g.iloc[0], 1), "runs", len(rows))
json.dump(best, open("results/devC_winners.json", "w"), indent=1)
