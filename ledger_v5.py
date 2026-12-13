"""Run ledger (Table S1): every simulated run by purpose, dataset, configuration and seeds."""
import glob, re, collections, pandas as pd
PURPOSE = {"dev_paysim": "Dev tuning (standard PU)", "dev_hi": "Dev tuning (standard PU)", "dev_li": "Dev tuning (standard PU)", "dev_elliptic": "Dev tuning (standard PU)",
           "devC_paysim": "Dev tuning (cleared)", "devC_hi": "Dev tuning (cleared)", "devC_li": "Dev tuning (cleared)", "devC_elliptic": "Dev tuning (cleared)",
           "pilot": "PaySim pilot", "main": "Main policies (standard PU)", "mainC": "Main policies (cleared)", "mainCx": "Exploration policies (cleared)",
           "mainCx2": "C2AL (cleared)", "main30": "Headline extension, seeds 10-19", "abl": "Ablations (HI, Elliptic)", "ablP": "Sensitivity grid (PaySim)",
           "mech": "Mechanism: random negatives, D/beta grid (HI)", "mech2": "Mechanism: verified and risk-matched controls", "base2": "Learner variants (PN, weighted PNU, dedup)",
           "budget": "Fixed budgets B=50,100", "oracle": "Oracle-guided reference (diagnostic)", "robust": "Robustness (local features, past-only FX, alpha, expiry)", "hard": "Hardness diagnostic (selection percentiles)",
           "devNN_paysim": "Study 2 / v3: dev tuning of class prior (kept for HI, LI, Elliptic)", "devNN_hic": "Study 2 / v3: dev tuning of class prior (kept for HI, LI, Elliptic)", "devNN_lic": "Study 2 / v3: dev tuning of class prior (kept for HI, LI, Elliptic)", "devNN_elliptic": "Study 2 / v3: dev tuning of class prior (kept for HI, LI, Elliptic)",
           **{f"s2_{d}": "Superseded v3: closed loop" for d in ["paysim", "hic", "lic", "elliptic"]},
           **{f"rp_{d}": "Superseded v3: frozen-log replay" for d in ["paysim", "hic", "lic", "elliptic"]},
           **{f"grid_{d}": "Superseded v3: beta x B grid" for d in ["paysim", "hic"]},
           **{f"scen_{d}": "Superseded v3: scenarios" for d in ["paysim", "hic", "lic", "elliptic"]},
           "fx_hi": "Superseded v3: FX isolation", "fx_hicfull": "Superseded v3: full horizon"}

D4 = ["paysimc", "hic", "lic", "elliptic"]
PURPOSE.update({"devNN_paysimc": "Study 2: dev tuning of class prior (PaySim rebuilt)",
                **{f"dev4clr_{d}": "Study 2: dev choice of clearance-aware k" for d in D4},
                **{f"dev4nn_{d}": "Study 2: dev sensitivity of risk-estimator learners" for d in D4},
                **{f"s4_{d}": "Study 2: closed loop and factorial" for d in D4},
                **{f"rp4_{d}": "Study 2: frozen-log replay" for d in D4},
                **{f"rp4chk_{d}": "Study 2: replay reuse check" for d in D4},
                **{f"s4grid_{d}": "Study 2: beta x B grid" for d in ["paysimc", "hic"]},
                **{f"s4scen_{d}": "Study 2: scenarios" for d in D4},
                "s4fx_hicfx11": "Study 2: exchange-rate isolation", "s4fx_hicfull": "Study 2: full 18-day horizon (HI-Small)"})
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
        rows.append(dict(study="Study 2" if purp.startswith("Study 2") else ("Superseded (protocol v3)" if purp.startswith("Superseded") else "Study 1"), purpose=purp, tag=tag, run=k, n=len(s), seeds=rng))
L = pd.DataFrame(rows); L.to_csv("results/run_ledger_v5.csv", index=False)
print(L.groupby("purpose").n.sum().to_string()); print("TOTAL", L.n.sum())
