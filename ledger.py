"""Run ledger (Table S1): every simulated run by purpose, dataset, configuration and seeds."""
import glob, re, collections, pandas as pd
PURPOSE = {"dev_paysim": "Dev tuning (standard PU)", "dev_hi": "Dev tuning (standard PU)", "dev_li": "Dev tuning (standard PU)", "dev_elliptic": "Dev tuning (standard PU)",
           "devC_paysim": "Dev tuning (cleared)", "devC_hi": "Dev tuning (cleared)", "devC_li": "Dev tuning (cleared)", "devC_elliptic": "Dev tuning (cleared)",
           "pilot": "PaySim pilot", "main": "Main policies (standard PU)", "mainC": "Main policies (cleared)", "mainCx": "Exploration policies (cleared)",
           "mainCx2": "C2AL (cleared)", "main30": "Headline extension, seeds 10-19", "abl": "Ablations (HI, Elliptic)", "ablP": "Sensitivity grid (PaySim)",
           "mech": "Mechanism: random negatives, D/beta grid (HI)", "mech2": "Mechanism: verified and risk-matched controls", "base2": "Learner variants (PN, weighted PNU, dedup)",
           "budget": "Fixed budgets B=50,100", "oracle": "Oracle upper bound (diagnostic)", "robust": "Robustness (local features, past-only FX, alpha, expiry)", "hard": "Hardness diagnostic (selection percentiles)"}
rows = []
for tag, purp in PURPOSE.items():
    fs = glob.glob(f"results/{tag}/*.json")
    c = collections.defaultdict(list)
    for f in fs:
        b = f.split("/")[-1]; m = re.match(r"(.+)_s(\d+)\.json", b)
        if not m: continue
        c[m.group(1)].append(int(m.group(2)))
    for k, s in sorted(c.items()):
        s = sorted(s); rng = f"{s[0]}-{s[-1]}" if s == list(range(s[0], s[-1] + 1)) else ",".join(map(str, s))
        rows.append(dict(purpose=purp, tag=tag, run=k, n=len(s), seeds=rng))
L = pd.DataFrame(rows); L.to_csv("results/run_ledger.csv", index=False)
print(L.groupby("purpose").n.sum().to_string()); print("TOTAL", L.n.sum())
