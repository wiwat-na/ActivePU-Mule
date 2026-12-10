import pandas as pd, numpy as np
from rev_analysis import paired, fmt_p
R = pd.read_csv("results/rev_runs.csv"); F = pd.read_csv("results/rev_stats.csv")
NM = {"paysim": "PaySim", "hi": "HI-Small", "li": "LI-Small", "elliptic": "Elliptic", "hialt": "HI-Small-alt"}
def _m(s): return s.replace("-", "−")
def pct(x): return _m(f"{x*100:+.0f}%" if abs(x) >= 0.05 else f"{x*100:+.1f}%")
def ci(lo, hi): return _m(f"[{lo*100:+.0f}, {hi*100:+.0f}]" if max(abs(lo), abs(hi)) >= 0.05 else f"[{lo*100:+.1f}, {hi*100:+.1f}]")
out = {}
# Table 4
rows = ["| Dataset | Learner | Mules detected | Δ detections [95% CI] | W/L | p (raw / Holm) | Yield | AUC-R | AP (Δ) | False conf. | Pending |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for d in ["paysim", "hi", "li", "elliptic"]:
    for lr, tags, p in [("Standard PU", ["main", "main30"], "risk"), ("Cleared as negatives", ["mainC", "main30"], "riskC")]:
        g = R[R.tag.isin(tags) & (R.data == d) & (R.policy == p)]
        if p == "risk":
            rows.append(f"| {NM[d]} | {lr} | {g.det.mean():,.1f} ± {g.det.std():.1f} | – | – | – | {g.prec.mean():.3f} | {g.auc_recall.mean():.4f} | {g.ap.mean():.3f} | {g.n_fa.mean():.1f} | {g.pending_final.mean():.0f} |")
        else:
            h = F[(F.family == "headline") & (F.data == d)].set_index("metric")
            a = h.loc["det"]; ap = h.loc["ap"]
            rows.append(f"| {NM[d]} | {lr} | {g.det.mean():,.1f} ± {g.det.std():.1f} | {pct(a.rel)} {ci(a.rel_lo, a.rel_hi)} | {int(a.wins)}/{int(a.losses)} | {fmt_p(a.p_perm)} / {fmt_p(a.p_holm)} | {g.prec.mean():.3f} | {g.auc_recall.mean():.4f} | {g.ap.mean():.3f} ({pct(ap.rel)}) | {g.n_fa.mean():.1f} | {g.pending_final.mean():.0f} |")
out["TABLE4"] = "\n".join(rows)
# Table 5
rows = ["| Setting | " + " | ".join(NM[d] for d in ["paysim", "hi", "li", "elliptic"]) + " |", "|---|---|---|---|---|"]
def cell(fam, d, comp):
    x = F[(F.family == fam) & (F.data == d) & (F.comparison == comp)]
    if not len(x): return "–"
    x = x.iloc[0]; return f"{x.mean_b:,.0f} → {x.mean_a:,.0f}; {pct(x.rel)} {ci(x.rel_lo, x.rel_hi)}; {int(x.wins)}/{int(x.losses)}"
for lab, fam, comp in [("Fixed budget B = 50", "budget", "riskC vs risk (B=50)"), ("Fixed budget B = 100", "budget", "riskC vs risk (B=100)"),
                       ("False-alarm rate α = 0.02", "robust", "riskC vs risk (alpha=0.02)")]:
    rows.append(f"| {lab} | " + " | ".join(cell(fam, d, comp) for d in ["paysim", "hi", "li", "elliptic"]) + " |")
rows.append("| Elliptic, 93 local features only | – | – | – | " + cell("robust", "elliptic", "riskC vs risk (local-only features)") + " |")
rows.append("| HI-Small-alt: past-only FX, days 1–18 | – | " + cell("robust", "hialt", "riskC vs risk (past-only FX, full range)") + " | – | – |")
for lab, comp in [("PN-only learner vs standard PU", "riskPN vs risk"), ("Weighted PNU (η = 0.5) vs standard PU", "riskPNUw vs risk"),
                  ("Deduplicated cleared vs standard PU", "riskCdedup vs risk"), ("PN-only vs cleared", "riskPN vs riskC"), ("Weighted PNU vs cleared", "riskPNUw vs riskC"),
                  ("Deduplicated vs cleared", "riskCdedup vs riskC")]:
    rows.append(f"| {lab} | " + " | ".join(cell("learner_variants", d, comp) for d in ["paysim", "hi", "li", "elliptic"]) + " |")
rows.append("| Clearances expire after E = 5 rounds vs no expiry | " + " | ".join(cell("robust", d, "riskC expiry E=5 vs riskC") for d in ["paysim", "hi", "li", "elliptic"]) + " |")
out["TABLE5"] = "\n".join(rows)
# Contamination table
C = pd.read_csv("results/rev_contam.csv"); C = C[C.policy == "riskC"].set_index("data")
g = R[(R.tag == "main30") & (R.policy == "riskC")].groupby("data")
rows = ["| Dataset | Cleared accounts in N (end) | N-contamination | P-false | False confirmations | Pending at horizon |", "|---|---|---|---|---|---|"]
for d in ["paysim", "hi", "li", "elliptic"]:
    rows.append(f"| {NM[d]} | {C.loc[d,'nN_final']:.0f} | {C.loc[d,'N_contam']*100:.1f}% | {C.loc[d,'P_false']*100:.2f}% | {g.n_fa.mean()[d]:.1f} | {C.loc[d,'pending_final']:.0f} |")
out["CONTAMTABLE"] = "\n".join(rows)
# Policy table (summary)
P = pd.read_csv("results/rev_policy_table.csv")
pols = ["Risk-only", "PAX (dev-tuned)", "PAX-transfer", "Uncertainty", "Randomized risk", "C²AL-style", "Diversity", "Random", "Diversity†", "Random†"]
rows = ["| Learner | Policy | " + " | ".join(NM[d] for d in ["paysim", "hi", "li", "elliptic"]) + " |", "|---|---|---|---|---|---|"]
for lr in ["Standard PU", "Cleared"]:
    for p in pols:
        cells = []
        for d in ["paysim", "hi", "li", "elliptic"]:
            x = P[(P.learner == lr) & (P.policy == p) & (P.data == d)]
            if not len(x): cells.append("= risk-only" if (lr == "Cleared" and p == "PAX (dev-tuned)" and d == "paysim") else "–"); continue
            x = x.iloc[0]
            cells.append(f"{x.det:,.1f}" if p == "Risk-only" else f"{pct(x.rel)} ({x.wl})")
        if all(c == "–" for c in cells): continue
        rows.append(f"| {'Cleared as negatives' if lr == 'Cleared' else lr} | {p} | " + " | ".join(cells) + " |")
out["TABLE8"] = "\n".join(rows)
import json; json.dump(out, open("results/tables_v3.json", "w"), indent=1)
for k, v in out.items(): print(k); print(v); print()

# Table 9: sensitivity grid with CIs
def ser(tag, d, p):
    g = R[(R.tag == tag) & (R.data == d) & (R.policy == p) & (R.seed < 5)]; return g.set_index("seed").det
ED = {"0": "1", "1": "1.58", "3": "3.53", "7": "7.51"}
rows = ["| Setting | E[d] | PaySim standard PU | PaySim cleared | PaySim ratio [95% CI] | HI-Small standard PU | HI-Small cleared | HI-Small ratio [95% CI] |", "|---|---|---|---|---|---|---|---|"]
def rc(a, b):
    o = paired(a, b, ""); return f"{o['mean_b']:,.1f}", f"{o['mean_a']:,.1f}", f"{1+o['rel']:.2f} [{1+o['rel_lo']:.2f}, {1+o['rel_hi']:.2f}]"
grid = [("Default (D = 3, β = 0.1, κ = 0.5)", "3", None), ("Next-round feedback (D = 0)", "0", "D0"), ("Delay D = 1", "1", "D1"), ("Delay D = 7", "7", "D7"),
        ("Miss rate β = 0", "3", "beta0.0"), ("Miss rate β = 0.3", "3", "beta0.3"), ("Budget κ = 0.25", "3", "kappa0.25"), ("Budget κ = 1", "3", "kappa1.0"), ("Budget κ = 2", "3", "kappa2.0")]
for lab, dd, k in grid:
    if k is None:
        p = rc(ser("mainC", "paysim", "riskC"), ser("main", "paysim", "risk")); h = rc(ser("mainC", "hi", "riskC"), ser("main", "hi", "risk"))
    else:
        p = rc(ser("ablP", "paysim", f"riskC_{k}"), ser("ablP", "paysim", f"risk_{k}"))
        hc = ser("mech", "hi", f"riskC_{k}")
        h = rc(hc, ser("abl", "hi", f"risk_{k}")) if len(hc) else ("–", "–", "–")
    rows.append(f"| {lab} | {ED[dd]} | {p[0]} | {p[1]} | {p[2]} | {h[0]} | {h[1]} | {h[2]} |")
out["TABLE9"] = "\n".join(rows)
json.dump(out, open("results/tables_v3.json", "w"), indent=1)
print(out["TABLE9"])
