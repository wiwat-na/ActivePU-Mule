import json, glob, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon
rows = []
for f in glob.glob("results/abl/*.json"):
    r = json.load(open(f)); L = pd.DataFrame(r["log"]); nm = re.sub(r"_s\d+\.json", "", f.split("/")[-1])
    d, rest = nm.split("_", 1)
    rows.append(dict(data=d, cfg=rest, seed=r["seed"], det=L.n_det.iloc[-1], ap=r["ckpt"][-1][2] if r["ckpt"] else np.nan,
                     aucr=float((L.n_det / L.appeared).mean())))
# main runs (seeds 0-4) as the default setting
for f in glob.glob("results/main/*.json"):
    r = json.load(open(f))
    if r["seed"] > 4 or r["data"] not in ("hi", "elliptic"): continue
    nm = re.sub(r"_s\d+\.json", "", f.split("/")[-1]); d, rest = nm.split("_", 1)
    if rest not in ("risk", "unc", "paxOwn"): continue
    L = pd.DataFrame(r["log"]); rest = {"paxOwn": "pax"}.get(rest, rest) + "_default"
    rows.append(dict(data=d, cfg=rest, seed=r["seed"], det=L.n_det.iloc[-1], ap=r["ckpt"][-1][2] if r["ckpt"] else np.nan, aucr=float((L.n_det / L.appeared).mean())))
df = pd.DataFrame(rows); df.to_csv("results/abl_runs.csv", index=False)
pd.set_option("display.width", 200)
print(df.groupby(["data", "cfg"])[["det", "ap", "aucr"]].agg(["mean", "count"]).round(3).to_string())
