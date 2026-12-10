"""Revision analysis. Ground truth (mule labels, nN_mule, nP_false) is used ONLY here, for evaluation.
Outputs: results/rev_*.csv and results/rev_report.txt"""
import json, glob, re, itertools, numpy as np, pandas as pd
from scipy.stats import binomtest, t as tdist

DS = ["paysim", "hi", "li", "elliptic"]
_meta = {}

def load(tag):
    rows = []
    for f in sorted(glob.glob(f"results/{tag}/*.json")):
        r = json.load(open(f)); L = pd.DataFrame(r["log"]); name = r["data"]
        pol = re.sub(r"_s\d+\.json", "", f.split("/")[-1])[len(name) + 1:]
        nN = L.get("nN", pd.Series([np.nan])); nNm = L.get("nN_mule", pd.Series([np.nan])); nPf = L.get("nP_false", pd.Series([np.nan]))
        cont = float((nNm.sum() / nN.sum())) if nN.sum() > 0 else np.nan
        pfalse = float(nPf.sum() / L.nP.sum()) if "nP" in L and L.nP.sum() > 0 else np.nan
        rows.append(dict(tag=tag, data=name, policy=pol, seed=int(r["seed"]), det=int(L.n_det.iloc[-1]), inv=int(L.n_inv.iloc[-1]),
                         auc_recall=float((L.n_det / L.appeared).mean()), recall=float(L.n_det.iloc[-1] / L.appeared.iloc[-1]),
                         ap=r["ckpt"][-1][2] if r["ckpt"] else np.nan, B=r["B"], M=r["M"], nN_final=float(nN.iloc[-1]),
                         N_contam=cont, P_false=pfalse, pending_final=float(L.pending.iloc[-1]) if "pending" in L else np.nan,
                         prec=float(L.n_det.iloc[-1] / max(1, L.n_inv.iloc[-1])), n_fa=int(L.n_fa.iloc[-1]), file=f))
    return pd.DataFrame(rows)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (k - i) * p[j])); adj[j] = run
    return adj

def perm_p(d):
    """exact two-sided sign-flip permutation test on paired differences (enumerated for n<=20, else 200k MC)."""
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= 20:
        S = np.array(list(itertools.product([1, -1], repeat=n)), dtype=np.int8)
        stats = np.abs((S * d).mean(1))
    else:
        S = np.random.default_rng(0).choice([1, -1], size=(200000, n)); stats = np.abs((S * d).mean(1))
    return float((stats >= obs - 1e-12).mean())

def paired(a, b, label, margin=None):
    """a: treatment, b: control (Series indexed by seed)."""
    x = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna(); n = len(x)
    d = (x.a - x.b).values; md = d.mean(); se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    q = tdist.ppf(0.975, n - 1) if n > 1 else np.nan
    rng = np.random.default_rng(1); idx = rng.integers(0, n, (10000, n))
    ratios = x.a.values[idx].mean(1) / np.maximum(x.b.values[idx].mean(1), 1e-12)
    npos, nneg = int((d > 0).sum()), int((d < 0).sum())
    out = dict(comparison=label, n=n, mean_a=x.a.mean(), mean_b=x.b.mean(), rel=x.a.mean() / x.b.mean() - 1 if x.b.mean() else np.nan,
               rel_lo=np.percentile(ratios, 2.5) - 1, rel_hi=np.percentile(ratios, 97.5) - 1, diff=md, diff_lo=md - q * se, diff_hi=md + q * se,
               wins=npos, losses=nneg, p_perm=perm_p(d) if n >= 2 else np.nan,
               p_sign=binomtest(npos, npos + nneg).pvalue if npos + nneg > 0 else 1.0)
    if margin is not None:  # TOST equivalence on relative scale: 90% CI of diff within +-margin*mean_b
        q90 = tdist.ppf(0.95, n - 1); m = margin * x.b.mean()
        out.update(eq_margin=margin, eq_lo=md - q90 * se, eq_hi=md + q90 * se, equivalent=bool((md - q90 * se > -m) and (md + q90 * se < m)))
    return out

def fmt_p(p):
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"

if __name__ == "__main__":
    tags = ["main", "mainC", "main30", "base2", "mech", "mech2", "budget", "mainCx", "mainCx2", "oracle", "robust", "ablP", "abl"]
    R = pd.concat([load(t) for t in tags if glob.glob(f"results/{t}/*.json")], ignore_index=True)
    R.to_csv("results/rev_runs.csv", index=False)
    def S(tag, data, pol, metric="det"):
        g = R[(R.tag.isin(tag if isinstance(tag, list) else [tag])) & (R.data == data) & (R.policy == pol)]
        return g.set_index("seed")[metric]
    rep = []
    # 1. headline: riskC vs risk, seeds 0-9 (main/mainC) + 10-19 (main30)
    fam = []
    for d in DS:
        for m in ["det", "auc_recall", "ap"]:
            a = S(["mainC", "main30"], d, "riskC", m); b = S(["main", "main30"], d, "risk", m)
            fam.append(dict(family="headline", data=d, metric=m, **paired(a, b, "riskC vs risk", margin=0.05 if d == "elliptic" else None)))
    # 2. alternatives to the cleared learner (all vs standard PU risk, and vs riskC)
    for d in DS:
        for pol, tag in [("riskPN", "base2"), ("riskPNUw", "base2"), ("riskCdedup", "base2"), ("riskRNv", "mech2"), ("riskRM", "mech2"), ("riskRMv", "mech2"), ("riskRN", "mech")]:
            a = S(tag, d, pol)
            if len(a) == 0: continue
            fam.append(dict(family="learner_variants", data=d, metric="det", **paired(a, S("main", d, "risk"), f"{pol} vs risk")))
            fam.append(dict(family="learner_variants", data=d, metric="det", **paired(a, S("mainC", d, "riskC"), f"{pol} vs riskC")))
    # 3. budget not tied to M
    for d in DS:
        for B in [50, 100]:
            a = S("budget", d, f"riskC_B{B}"); b = S("budget", d, f"risk_B{B}")
            if len(a): fam.append(dict(family="budget", data=d, metric="det", **paired(a, b, f"riskC vs risk (B={B})")))
    # 4. exploration policies under cleared learner
    for d in DS:
        for pol, tag in [("uncC", "mainCx"), ("randriskC", "mainCx"), ("c2alC", "mainCx2")]:
            a = S(tag, d, pol)
            if len(a): fam.append(dict(family="policies_cleared", data=d, metric="det", **paired(a, S("mainC", d, "riskC"), f"{pol} vs riskC")))
        for pol in ["c2al", "unc", "randrisk"]:
            a = {"c2al": S("mainCx2", d, "c2alC"), "unc": S("mainCx", d, "uncC"), "randrisk": S("mainCx", d, "randriskC")}[pol]
            if len(a): fam.append(dict(family="policies_cleared", data=d, metric="det", **paired(a, S("main", d, pol), f"{pol}C vs {pol}")))
    # 5. robustness
    for lab, d, a_, b_ in [("local-only features", "elliptic", "riskC_local", "risk_local"), ("past-only FX, full range", "hialt", "riskC", "risk"),
                           ("alpha=0.02", "paysim", "riskC_a02", "risk_a02"), ("alpha=0.02", "hi", "riskC_a02", "risk_a02")]:
        a = S("robust", d, a_); b = S("robust", d, b_)
        if len(a): fam.append(dict(family="robust", data=d, metric="det", **paired(a, b, f"riskC vs risk ({lab})")))
    for d in DS:
        a = S("robust", d, "riskC_exp5")
        if len(a): fam.append(dict(family="robust", data=d, metric="det", **paired(a, S("mainC", d, "riskC"), "riskC expiry E=5 vs riskC")))
    F = pd.DataFrame(fam)
    F["p_holm"] = np.nan
    for fm, g in F.groupby("family"):
        F.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    F.to_csv("results/rev_stats.csv", index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_rows", 500)
    cols = ["family", "data", "metric", "comparison", "n", "mean_a", "mean_b", "rel", "rel_lo", "rel_hi", "wins", "losses", "p_perm", "p_sign", "p_holm"]
    txt = F[cols].round(4).to_string()
    # 6. oracle headroom and contamination
    O = []
    for d in DS:
        o = S("oracle", d, "oracle")
        if len(o): O.append(dict(data=d, oracle=o.mean(), risk=S("main", d, "risk").mean(), riskC=S("mainC", d, "riskC").mean(), B=R[(R.tag == "oracle") & (R.data == d)].B.iloc[0]))
    O = pd.DataFrame(O)
    if len(O): O["riskC_share_of_oracle"] = O.riskC / O.oracle; O["risk_share_of_oracle"] = O.risk / O.oracle
    O.to_csv("results/rev_oracle.csv", index=False)
    C = R[R.policy.isin(["riskC", "riskCdedup", "riskRNv", "riskRM", "riskRMv", "riskPN", "riskPNUw", "riskC_exp5"]) & R.tag.isin(["main30", "base2", "mech2", "robust"])]
    C = C.groupby(["data", "policy"])[["N_contam", "P_false", "nN_final", "pending_final"]].mean()
    C.to_csv("results/rev_contam.csv")
    with open("results/rev_report.txt", "w") as fh:
        fh.write(txt + "\n\nORACLE\n" + O.round(3).to_string() + "\n\nCONTAMINATION\n" + C.round(4).to_string() + "\n")
    print(txt); print(O.round(3).to_string()); print(C.round(4).to_string())
