"""Revision 3: development-window choices (seeds 100-102). Criterion: area under the cumulative first-discovery curve
(sum over development rounds of cumulative detections). Ties -> clearance rule with larger k; nn: v3 default first."""
import json, glob, re, sys, pandas as pd, numpy as np
DS = sys.argv[1:] or ["paysimc", "hic", "lic", "elliptic"]
W = json.load(open("results/dev4_winners.json")) if glob.glob("results/dev4_winners.json") else {}
rows = []
for d in DS:
    for f in glob.glob(f"results/dev4clr_{d}/*.json") + glob.glob(f"results/dev4nn_{d}/*.json") + glob.glob(f"results/devNN_{d}/*.json"):
        r = json.load(open(f)); L = pd.DataFrame(r["log"]); nm = re.sub(r"_s\d+\.json", "", f.split("/")[-1])
        rows.append(dict(data=d, tag=f.split("/")[-2].split("_")[0], name=nm, seed=r["seed"], auc=float(L.n_det.sum()), cfg=json.dumps(r["cfg"])))
D = pd.DataFrame(rows); D.to_csv("results/dev4_all.csv", mode="a" if len(DS) < 4 and glob.glob("results/dev4_all.csv") else "w", index=False, header=not (len(DS) < 4 and glob.glob("results/dev4_all.csv")))
for d in DS:
    w = W.setdefault(d, {})
    G = D[D.data == d].groupby(["tag", "name"]).auc.agg(["mean", "std", "size"]).reset_index()
    c = G[G.tag == "dev4clr"].copy()
    if len(c):
        c["k"] = c.name.map(lambda s: 0 if s == "clr_none" else int(s.split("k")[1])); cr = c[c.k > 0].sort_values(["mean", "k"], ascending=[False, False])
        w["clr_k"] = int(cr.k.iloc[0]); print(d, "clr:", c[["name", "mean", "std", "size"]].round(1).to_string(index=False), "-> k =", w["clr_k"])
    p = G[G.tag == "devNN"]
    if len(p) and d == "paysimc":
        p = p.assign(pr=p.name.str.split("_p").str[1].astype(float)).sort_values("mean", ascending=False); w["prior"] = float(p.pr.iloc[0]); print(d, "prior ->", w["prior"])
    for ln in ["nnpu", "nnpnu", "nnpnu_noise"]:
        q = G[(G.tag == "dev4nn") & G.name.str.match(ln + r"_h")]
        if not len(q): continue
        q = q.assign(default=q.name.str.contains("_h64_e20_lr0.001") & (q.name.str.contains("_eta0.5") | (ln == "nnpu"))).sort_values(["mean", "default"], ascending=[False, False])
        best = q.name.iloc[0]; cfg = json.loads(D[(D.data == d) & (D.name == best)].cfg.iloc[0])
        w[ln] = {k: cfg[k] for k in ["hidden", "epochs", "lr", "eta"] if k in cfg}
        print(d, ln, "->", best, round(q["mean"].iloc[0], 1), "| default", round(q[q.default]["mean"].iloc[0], 1) if q.default.any() else None)
json.dump(W, open("results/dev4_winners.json", "w"), indent=1)
