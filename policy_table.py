import pandas as pd, numpy as np
from rev_analysis import paired
R = pd.read_csv("results/rev_runs.csv")
def S(tags, d, p, m="det"):
    g = R[R.tag.isin(tags) & (R.data == d) & (R.policy == p) & (R.seed < 10)]; return g.set_index("seed")[m]
rows = []
for d in ["paysim", "hi", "li", "elliptic"]:
    for lr, ref, items in [("Standard PU", S(["main"], d, "risk"), [("PAX (dev-tuned)", ["main"], "paxOwn"), ("PAX-transfer", ["main"], "paxTr"), ("Uncertainty", ["main"], "unc"),
                                                                     ("Randomized risk", ["main"], "randrisk"), ("C²AL-style", ["main"], "c2al"), ("Diversity", ["main"], "div"), ("Random", ["main"], "random")]),
                           ("Cleared", S(["mainC"], d, "riskC"), [("PAX (dev-tuned)", ["mainC"], "paxC"), ("Uncertainty", ["mainCx"], "uncC"), ("Randomized risk", ["mainCx"], "randriskC"),
                                                                 ("C²AL-style", ["mainCx2"], "c2alC"), ("Diversity†", ["main"], "div"), ("Random†", ["main"], "random")])]:
        apr = R[R.tag.isin(["main"] if lr == "Standard PU" else ["mainC"]) & (R.data == d) & (R.policy == ("risk" if lr == "Standard PU" else "riskC")) & (R.seed < 10)].ap.mean()
        rows.append(dict(data=d, learner=lr, policy="Risk-only", n=len(ref), det=ref.mean(), sd=ref.std(), rel=np.nan, lo=np.nan, hi=np.nan, wl="", ap=apr))
        for lab, tg, p in items:
            a = S(tg, d, p)
            if len(a) == 0: continue
            if d == "paysim" and lr == "Cleared" and p == "paxC": continue
            o = paired(a, ref, lab)
            ap = R[R.tag.isin(tg) & (R.data == d) & (R.policy == p) & (R.seed < 10)].ap.mean()
            rows.append(dict(data=d, learner=lr, policy=lab, n=o["n"], det=a.mean(), sd=a.std(), rel=o["rel"], lo=o["rel_lo"], hi=o["rel_hi"], wl=f'{o["wins"]}/{o["losses"]}', p=o["p_perm"], ap=ap))
T = pd.DataFrame(rows); T.to_csv("results/rev_policy_table.csv", index=False)
print(T.round(3).to_string())
