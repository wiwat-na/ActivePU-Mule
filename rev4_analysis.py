"""Revision 3 analysis (Study 2, protocol v4) -- ONE script for every Study-2 number in the paper.
Ground truth (mule labels, nN_mule, clr_active, sel_true, ckpt AP) is used ONLY here, for evaluation.
Inputs : results/s4_<ds>, rp4_<ds>, s4grid_<ds>, s4scen_<ds>, s4fx_* (raw per-run JSON with event ledger)
Outputs: results/rev4_runs.csv, rev4_stats.csv, rev4_tables.json (markdown tables), rev4_report.txt"""
import json, glob, re, os, numpy as np, pandas as pd
from rev_analysis import paired, holm, fmt_p
import sim

DS = ["paysimc", "hic", "lic", "elliptic"]
NM = {"paysimc": "PaySim", "hic_fx11": "HI-Small (all-days FX)", "paysim": "PaySim", "hic": "HI-Small", "lic": "LI-Small", "elliptic": "Elliptic", "hi": "HI-Small (all-days FX)",
      "hicfull": "HI-Small full horizon"}
LN = {"pu": "Standard PU (bagging)", "cleared": "Cleared as negatives (bagging)", "nnpu": "nnPU", "nnpnu": "nnPNU (with N)",
      "nnpnu_noise": "Noise-aware nnPNU (with N)", "oracle_cleared": "Oracle-guided reference", "rn": "Random negatives",
      "rnv": "Random negatives, verified†", "rm": "Risk-matched negatives", "rmv": "Risk-matched, verified†",
      "pnuw25": "Weighted PNU η=0.25", "pnuw50": "Weighted PNU η=0.5", "pnuw75": "Weighted PNU η=0.75", "nnpu_oraclepi": "nnPU, oracle prior†", "pu_clr": "Standard PU + clearance-aware rule", "cleared_clr": "Cleared as negatives + clearance-aware rule"}


_MR = {}
def mrule(d):
    if d not in _MR: _MR[d] = sim.load(d)._mule_round
    return _MR[d]


def ledger_metrics(r, L):
    """Event-ledger metrics (evaluation only). Cleared-outcome cohort: investigations selected after the cold start whose
    outcome (a clearance) arrived within the horizon."""
    if "ledger" not in r: return {}
    inv = np.array(r["ledger"]["inv"], dtype=np.int64).reshape(-1, 6)
    if not len(inv): return {}
    i_, ts, ta, ob, act, cr = inv.T; mr = mrule(r["data"])[i_]
    cold = set(L.t[L.cold].tolist()) if "cold" in L else set()
    warm = ~np.isin(ts, list(cold))
    clr = warm & (ob == 0)
    sel_q = float(act[warm].mean()) if warm.any() else np.nan            # share active at selection (precision of selected set)
    return dict(q_led=sel_q, n_clr=int(clr.sum()),
                c_sel=float(act[clr].mean()) if clr.any() else np.nan,                         # active mule at selection
                c_arr=float(((mr[clr] >= 0) & (mr[clr] < ta[clr])).mean()) if clr.any() else np.nan,   # active by arrival
                c_fut=float((mr[clr] >= ta[clr]).mean()) if clr.any() else np.nan,              # onset after arrival
                n_reports=len(r["ledger"]["rep"]), false_conf=int(((ob == 1) & (act == 0)).sum()),
                miss_real=float((ob[act == 1] == 0).mean()) if (act == 1).any() else np.nan)


def load(tag):
    rows = []
    for f in sorted(glob.glob(f"results/{tag}/*.json")):
        r = json.load(open(f)); L = pd.DataFrame(r["log"]); name = re.sub(r"_s\d+\.json$", "", os.path.basename(f))
        ck = r["ckpt"]; warm = L[~L.cold] if "cold" in L else L
        ckd = pd.DataFrame(ck, columns=["t", "n_inv", "ap", "prev", "precB"][: len(ck[0])]) if ck else pd.DataFrame()
        nN = L.nN.sum()
        tr = r.get("transitions", {}); lm = ledger_metrics(r, L)
        rows.append(dict(tag=tag, data=r["data"], learner=name, seed=int(r["seed"]), det=int(L.n_det.iloc[-1]), inv=int(L.n_inv.iloc[-1]),
                         det_op=int(L.n_det_op.iloc[-1]) if "n_det_op" in L else np.nan, n_unique=int(L.n_unique.iloc[-1]) if "n_unique" in L else np.nan,
                         reinv_share=float(tr.get("reinvestigated", 0) / max(1, L.n_inv.iloc[-1])), own_after_report=int(tr.get("own_after_report", 0)), **lm,
                         yld=float(L.n_det.iloc[-1] / max(1, L.n_inv.iloc[-1])), auc_recall=float((L.n_det / L.appeared.clip(lower=1)).mean()),
                         ap_final=float(ckd.ap.iloc[-1]) if len(ckd) else np.nan, ap_mean=float(ckd.ap.mean()) if len(ckd) else np.nan,
                         precB_mean=float(ckd.precB.mean()) if "precB" in ckd else np.nan,
                         lift_mean=float((ckd.precB / ckd.prev).mean()) if "precB" in ckd else np.nan,
                         n_fa=int(L.n_fa.iloc[-1]), pending=float(L.pending.iloc[-1]), pending_mean=float(L.pending.mean()), secs=float(r["secs"]),
                         sel_prec=float(warm.sel_true.sum() / max(1, warm.n_sel.sum())) if "sel_true" in L else np.nan,
                         clr_arr=float(L.clr_arr.sum()) if "clr_arr" in L else np.nan,
                         clr_active=float(L.clr_active.sum() / max(1, L.clr_arr.sum())) if "clr_arr" in L else np.nan,
                         clr_future=float(L.clr_future.sum() / max(1, L.clr_arr.sum())) if "clr_arr" in L else np.nan,
                         N_contam=float(L.nN_mule.sum() / nN) if nN > 0 else np.nan,
                         N_future=float(L.nN_future.sum() / nN) if nN > 0 and "nN_future" in L else np.nan,
                         nN_final=float(L.nN.iloc[-1]), xdel_mean=float(L.xdel.mean()) if "xdel" in L else 0.0,
                         pend_before_mean=float((L.pending - L.n_sel)[~L.cold].mean()) if "n_sel" in L else np.nan,
                         pend_before_max=float((L.pending - L.n_sel)[~L.cold].max()) if "n_sel" in L else np.nan,
                         n_trig=int((L.xdel > 0).sum()) if "xdel" in L else 0,
                         beta_real=float(L.sel_beta.mean()) if "sel_beta" in L else np.nan, B=r["B"], cfg=json.dumps(r["cfg"]), file=f))
    return pd.DataFrame(rows)


def S(R, tag, ln, m="det"):
    g = R[(R.tag == tag) & (R.learner == ln)]
    return g.set_index("seed")[m]


def pct(x): return (f"{x*100:+.0f}%" if abs(x) >= 0.05 else f"{x*100:+.1f}%").replace("-", "−")
def ci(lo, hi): return (f"[{lo*100:+.0f}, {hi*100:+.0f}]" if max(abs(lo), abs(hi)) >= 0.05 else f"[{lo*100:+.1f}, {hi*100:+.1f}]").replace("-", "−")
def wlt(o): return f"{o['wins']}/{o['losses']}/{o['n']-o['wins']-o['losses']}"


def cif(runs_dir, d, ln, seeds, horizon_pts=tuple(range(1, 16))):
    """Aalen-Johansen cumulative incidence: event 1 = detection by the bank's own investigation, event 2 = external report
    (competing), administrative censoring at the horizon. Time origin = round of onset (first illicit receipt)."""
    data = sim.load(d); mr = data._mule_round; n = len(mr); hold = np.random.default_rng(12345).random(n) < 0.2
    out = []
    for s in seeds:
        f = f"results/{runs_dir}/{ln}_s{s}.json"
        if not os.path.exists(f): continue
        r = json.load(open(f)); cfg = r["cfg"]; T = r["log"][-1]["t"] + 1; t0 = r["t_start"]
        subj = np.flatnonzero((mr >= t0 - 1) & (mr < T - 1) & ~hold)
        td = np.full(n, 10 ** 6); det = np.array(r["det"]) if r["det"] else np.zeros((0, 3), int)
        if len(det): td[det[:, 0]] = det[:, 2]
        te = np.full(n, 10 ** 6)
        for i, t in r["ledger"]["rep"]: te[i] = t
        a = td[subj]; b = te[subj]; c = (T - 1) - mr[subj]   # follow-up available
        tt = np.minimum(a, b) - mr[subj]; typ = np.where(a <= b, 1, 2)   # same-round tie: own discovery (outcomes processed before reports)
        ev = tt <= c; tt = np.where(ev, tt, c); typ = np.where(ev, typ, 0)
        S_, F1, F2, res = 1.0, 0.0, 0.0, {}
        for k in range(1, max(horizon_pts) + 1):
            atrisk = (tt >= k).sum()
            if atrisk == 0: break
            d1 = ((tt == k) & (typ == 1)).sum(); d2 = ((tt == k) & (typ == 2)).sum()
            F1 += S_ * d1 / atrisk; F2 += S_ * d2 / atrisk; S_ *= 1 - (d1 + d2) / atrisk
            if k in horizon_pts: res[k] = (F1, F2)
        out.append(dict(data=d, learner=ln, seed=s, **{f"det@{k}": v[0] for k, v in res.items()}, **{f"ext@{k}": v[1] for k, v in res.items()}))
    return pd.DataFrame(out)


if __name__ == "__main__":
    tags = [f"{p}_{d}" for p in ["s4", "rp4", "s4grid", "s4scen"] for d in DS] + ["s4fx_hicfx11", "s4fx_hicfull"]
    R = pd.concat([load(t) for t in tags if glob.glob(f"results/{t}/*.json")], ignore_index=True)
    R.to_csv("results/rev4_runs.csv", index=False)
    seeds = list(range(20, 40)); fam = []; out = {}
    # ---------------- closed loop (Study 2, confirmatory) ----------------
    F_ = [("primary", "cleared", "pu"),
          ("N_effect", "nnpnu", "nnpu"), ("N_effect", "nnpnu_noise", "nnpu"),
          ("strong_baselines", "nnpu", "cleared"), ("strong_baselines", "nnpnu", "cleared"), ("strong_baselines", "nnpnu_noise", "cleared"),
          ("strong_baselines", "nnpu", "pu")]
    for d in DS:
        for famname, a, b in F_:
            for m in (["det", "auc_recall", "ap_final"] if famname == "primary" else ["det"]):
                A, Bs = S(R, f"s4_{d}", a, m), S(R, f"s4_{d}", b, m)
                if len(A) and len(Bs):
                    fam.append(dict(family=famname if m == "det" else f"{famname}_{m}", data=d, metric=m,
                                    **paired(A, Bs, f"{a} vs {b}", margin=0.05 if (d == "elliptic" and famname == "primary") else None)))
        # replication halves of the primary contrast
        for lo, hi in [(20, 29), (30, 39)]:
            A, Bs = S(R, f"s4_{d}", "cleared", "det"), S(R, f"s4_{d}", "pu", "det")
            A, Bs = A[(A.index >= lo) & (A.index <= hi)], Bs[(Bs.index >= lo) & (Bs.index <= hi)]
            if len(A): fam.append(dict(family=f"primary_half_{lo}", data=d, metric="det", **paired(A, Bs, "cleared vs pu")))
    # ---------------- frozen-log replay ----------------
    for d in DS:
        for ln in ["cleared", "rn", "rnv", "rm", "rmv", "pnuw25", "pnuw50", "pnuw75", "nnpu", "nnpnu", "nnpnu_noise"]:
            for m in ["ap_mean", "precB_mean"]:
                A, Bs = S(R, f"rp4_{d}", ln, m), S(R, f"rp4_{d}", "pu", m)
                if len(A) and len(Bs): fam.append(dict(family=f"replay_{m}", data=d, metric=m, **paired(A, Bs, f"{ln} vs pu (replay)")))
    F = pd.DataFrame(fam); F["p_holm"] = np.nan
    for fm, g in F.groupby("family"): F.loc[g.index, "p_holm"] = holm(g.p_perm.values)
    F.to_csv("results/rev4_stats.csv", index=False)

    # Table A: closed loop, all learners
    rows = ["| Dataset | Learner | Mules detected (mean ± SD) | Δ vs standard PU [95% CI] | W/L/T | p perm. (Holm) | Yield | AUC-R | Hold-out AP | Runtime (s) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DS:
        for ln in ["pu", "cleared", "nnpu", "nnpnu", "nnpnu_noise"]:
            g = R[(R.tag == f"s4_{d}") & (R.learner == ln)]
            if not len(g): continue
            if ln == "pu": cell = "– | – | –"
            else:
                o = paired(S(R, f"s4_{d}", ln), S(R, f"s4_{d}", "pu"), "")
                x = F[(F.data == d) & (F.comparison == f"{ln} vs pu") & (F.metric == "det")]
                ph = f" ({fmt_p(x.p_holm.iloc[0])})" if len(x) else ""
                cell = f"{pct(o['rel'])} {ci(o['rel_lo'], o['rel_hi'])} | {wlt(o)} | {fmt_p(o['p_perm'])}{ph}"
            out_ln = LN[ln]
            rows.append(f"| {NM[d]} | {out_ln} | {g.det.mean():,.1f} ± {g.det.std():.1f} | {cell} | {g.yld.mean():.3f} | {g.auc_recall.mean():.4f} | {g.ap_final.mean():.3f} | {g.secs.mean():.0f} |")
    out["S2_MAIN"] = "\n".join(rows)
    # Table B: with vs without N inside each learner family
    rows = ["| Contrast | " + " | ".join(NM[d] for d in DS) + " |", "|---|---|---|---|---|"]
    for lab, a, b in [("Bagging PU: cleared N vs none (primary)", "cleared", "pu"), ("nnPNU vs nnPU", "nnpnu", "nnpu"),
                      ("Noise-aware nnPNU vs nnPU", "nnpnu_noise", "nnpu"), ("nnPU vs cleared-as-negatives", "nnpu", "cleared"),
                      ("nnPNU vs cleared-as-negatives", "nnpnu", "cleared"), ("Noise-aware nnPNU vs cleared-as-negatives", "nnpnu_noise", "cleared")]:
        cells = []
        for d in DS:
            A, Bs = S(R, f"s4_{d}", a), S(R, f"s4_{d}", b)
            if not (len(A) and len(Bs)): cells.append("–"); continue
            o = paired(A, Bs, ""); x = F[(F.data == d) & (F.comparison == f"{a} vs {b}") & (F.metric == "det")]
            ph = f"; Holm p {fmt_p(x.p_holm.iloc[0])}" if len(x) else ""
            cells.append(f"{o['mean_b']:,.0f} → {o['mean_a']:,.0f}; {pct(o['rel'])} {ci(o['rel_lo'], o['rel_hi'])}; {wlt(o)}{ph}")
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    out["S2_NEFFECT"] = "\n".join(rows)
    # oracle-guided reference: paired per-seed ratios
    rows = ["| Dataset | Oracle-guided reference (detections) | Standard PU / reference [95% CI] | Cleared / reference [95% CI] | nnPU, dev prior | nnPU, oracle prior† (seeds 20–24) |", "|---|---|---|---|---|---|"]
    for d in DS:
        o = S(R, f"s4_{d}", "oracle_cleared")
        if not len(o): continue
        cells = []
        for ln in ["pu", "cleared"]:
            x = pd.concat([S(R, f"s4_{d}", ln), o], axis=1, keys=["a", "o"]).dropna()
            rr = x.a / x.o; bs = np.random.default_rng(1).integers(0, len(x), (5000, len(x)))
            b = (x.a.values[bs].mean(1) / x.o.values[bs].mean(1))
            cells.append(f"{x.a.mean()/x.o.mean():.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}] (n={len(x)})")
        a5 = S(R, f"s4_{d}", "nnpu"); a5 = a5[a5.index < 25]; op = S(R, f"s4_{d}", "nnpu_oraclepi")
        rows.append(f"| {NM[d]} | {o.mean():,.1f} | {cells[0]} | {cells[1]} | {a5.mean():,.1f} | {op.mean():,.1f} |" if len(op) else f"| {NM[d]} | {o.mean():,.1f} | {cells[0]} | {cells[1]} | – | – |")
    out["S2_ORACLE"] = "\n".join(rows)
    # replay tables: AP and precision@B (absolute, with paired relative CI), lift@B separately
    for key, m, lab in [("S2_REPLAY", "ap_mean", "AP"), ("S2_REPLAY_PB", "precB_mean", "precision@B")]:
        rows = ["| Learner trained on the frozen log | " + " | ".join(f"{NM[d]} {lab}" for d in DS) + " |", "|---|" + "---|" * len(DS)]
        for ln in ["pu", "cleared", "rn", "rnv", "rm", "rmv", "pnuw25", "pnuw50", "pnuw75", "nnpu", "nnpnu", "nnpnu_noise"]:
            cells = []
            for d in DS:
                g = R[(R.tag == f"rp4_{d}") & (R.learner == ln)]
                if not len(g): cells.append("–"); continue
                if ln == "pu": cells.append(f"{g[m].mean():.3f}"); continue
                o = paired(S(R, f"rp4_{d}", ln, m), S(R, f"rp4_{d}", "pu", m), "")
                cells.append(f"{g[m].mean():.3f} ({pct(o['rel'])} {ci(o['rel_lo'], o['rel_hi'])}; {wlt(o)})")
            rows.append(f"| {LN[ln]} | " + " | ".join(cells) + " |")
        out[key] = "\n".join(rows)
    rows = ["| Learner | " + " | ".join(f"{NM[d]} lift@B" for d in DS) + " |", "|---|" + "---|" * len(DS)]
    for ln in ["pu", "cleared", "rm", "rmv", "nnpu", "nnpnu", "nnpnu_noise"]:
        rows.append(f"| {LN[ln]} | " + " | ".join((f"{R[(R.tag == f'rp4_{d}') & (R.learner == ln)].lift_mean.mean():.1f}" if len(R[(R.tag == f'rp4_{d}') & (R.learner == ln)]) else "–") for d in DS) + " |")
    out["S2_REPLAY_LIFT"] = "\n".join(rows)
    # replay sanity: identical selections => identical detections
    _X = R[R.tag.str.startswith("rp4_")].copy(); _X["src"] = _X.det_op.isna(); chk = _X.groupby(["data", "seed", "src"]).det.nunique()   # operational yield: reused v3 replays report it as det
    out["REPLAY_CHECK"] = f"distinct detection counts per (dataset, seed) across replay learners: max {chk.max() if len(chk) else 'NA'} (1 = trajectory frozen; all replays run under protocol v4)"
    # contamination: one cohort (cleared outcomes of post-cold-start selections), three time points
    a_, b_ = sim.BASE_CFG["alpha"], sim.BASE_CFG["beta"]
    rows = ["| Dataset | q: active share of selected accounts | Predicted P(active mule ∣ clear) = βq/[βq+(1−α)(1−q)] | Observed: active at selection | Observed: active by outcome arrival | Observed: onset after arrival | N at retraining: mule (any time) | Δ cleared vs PU |", "|---|---|---|---|---|---|---|---|"]
    for d in DS:
        g = R[(R.tag == f"s4_{d}") & (R.learner == "cleared")]
        if not len(g): continue
        q = g.q_led.mean(); pred = b_ * q / (b_ * q + (1 - a_) * (1 - q))
        o = paired(S(R, f"s4_{d}", "cleared"), S(R, f"s4_{d}", "pu"), "")
        rows.append(f"| {NM[d]} | {q:.3f} | {pred*100:.1f}% | {g.c_sel.mean()*100:.1f}% | {g.c_arr.mean()*100:.1f}% | {g.c_fut.mean()*100:.1f}% | {g.N_contam.mean()*100:.1f}% | {pct(o['rel'])} |")
    out["S2_CONTAM"] = "\n".join(rows)
    # beta x B grid
    rows = ["| Dataset | β | B | Standard PU | Cleared | Ratio [95% CI] | W/L/T | q | Observed P(mule∣clear) | Predicted |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d in ["paysimc", "hic"]:
        for be in [0, 0.1, 0.3]:
            for Bb in [50, 100]:
                if be == 0.1 and Bb == 100:
                    A, Bs, gc = S(R, f"s4_{d}", "cleared"), S(R, f"s4_{d}", "pu"), R[(R.tag == f"s4_{d}") & (R.learner == "cleared") & (R.seed < 25)]
                    A, Bs = A[A.index < 25], Bs[Bs.index < 25]
                else:
                    A, Bs = S(R, f"s4grid_{d}", f"cleared_b{be}_B{Bb}"), S(R, f"s4grid_{d}", f"pu_b{be}_B{Bb}")
                    gc = R[(R.tag == f"s4grid_{d}") & (R.learner == f"cleared_b{be}_B{Bb}")]
                if not (len(A) and len(Bs)): continue
                o = paired(A, Bs, ""); q = gc.q_led.mean(); pr = be * q / (be * q + (1 - a_) * (1 - q)) if be > 0 else 0
                rows.append(f"| {NM[d]} | {be} | {Bb} | {o['mean_b']:,.1f} | {o['mean_a']:,.1f} | {1+o['rel']:.2f} [{1+o['rel_lo']:.2f}, {1+o['rel_hi']:.2f}] | {wlt(o)} | {q:.3f} | {gc.c_sel.mean()*100:.1f}% | {pr*100:.1f}% |")
    out["S2_GRID"] = "\n".join(rows)
    # realism scenarios
    rows = ["| Dataset | Scenario | Standard PU | Cleared | Ratio [95% CI] | W/L/T | Realised miss rate | Open jobs before selection, mean / max | Rounds with added delay | Added delay per new job (rounds) | False confirmations |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in DS:
        for sc, lab in [("default", "Default (β = 0.1, D = 3)"), ("bhet", "Complexity-dependent miss rate"), ("work", "Workload-dependent delay"), ("work1", "Workload-dependent delay, threshold B (exploratory)")]:
            if sc == "default":
                A, Bs = S(R, f"s4_{d}", "cleared"), S(R, f"s4_{d}", "pu"); A, Bs = A[A.index < 25], Bs[Bs.index < 25]
                gc = R[(R.tag == f"s4_{d}") & (R.learner == "cleared") & (R.seed < 25)]
            else:
                A, Bs = S(R, f"s4scen_{d}", f"cleared_{sc}"), S(R, f"s4scen_{d}", f"pu_{sc}"); gc = R[(R.tag == f"s4scen_{d}") & (R.learner == f"cleared_{sc}")]
            if not (len(A) and len(Bs)): continue
            o = paired(A, Bs, "")
            rows.append(f"| {NM[d]} | {lab} | {o['mean_b']:,.1f} | {o['mean_a']:,.1f} | {1+o['rel']:.2f} [{1+o['rel_lo']:.2f}, {1+o['rel_hi']:.2f}] | {wlt(o)} | {gc.miss_real.mean():.3f} | {gc.pend_before_mean.mean():.0f} / {gc.pend_before_max.mean():.0f} | {gc.n_trig.mean():.1f} | {gc.xdel_mean.mean():.2f} | {gc.n_fa.mean():.1f} |")
    out["S2_SCEN"] = "\n".join(rows)
    # FX / horizon
    rows = ["| Dataset version | FX rates from | Horizon | Standard PU | Cleared | Ratio [95% CI] | W/L/T (n) |", "|---|---|---|---|---|---|---|"]
    for tag, lab, fx, hz in [("s4_hic", "HI-Small (main, causal)", "days 1–4 (development only)", "days 1–11"), ("s4fx_hicfx11", "HI-Small (Study 1 FX)", "days 1–11", "days 1–11"),
                             ("s4fx_hicfull", "HI-Small full horizon", "days 1–4 (development only)", "days 1–18")]:
        d = "hic" if tag == "s4_hic" else tag[3:]
        A, Bs = S(R, tag, "cleared"), S(R, tag, "pu"); A, Bs = A[A.index < 30], Bs[Bs.index < 30]
        if not (len(A) and len(Bs)): continue
        o = paired(A, Bs, "")
        rows.append(f"| {lab} | {fx} | {hz} | {o['mean_b']:,.1f} | {o['mean_a']:,.1f} | {1+o['rel']:.2f} [{1+o['rel_lo']:.2f}, {1+o['rel_hi']:.2f}] | {wlt(o)} ({o['n']}) |")
    out["S2_FX"] = "\n".join(rows)
    # cumulative incidence
    C = pd.concat([cif(f"s4_{d}", d, ln, seeds) for d in DS for ln in ["pu", "cleared"]], ignore_index=True)
    C.to_csv("results/rev4_cif.csv", index=False)
    rows = ["| Dataset | Learner | Own detection by 2 rounds | by 5 | by 10 | External report by 5 | by 10 |", "|---|---|---|---|---|---|---|"]
    for d in DS:
        for ln in ["pu", "cleared"]:
            g = C[(C.data == d) & (C.learner == ln)]
            if not len(g): continue
            f_ = lambda c: f"{g[c].mean()*100:.1f}%" if c in g else "–"
            rows.append(f"| {NM[d]} | {LN[ln]} | {f_('det@2')} | {f_('det@5')} | {f_('det@10')} | {f_('ext@5')} | {f_('ext@10')} |")
    out["S2_CIF"] = "\n".join(rows)
    # F05: reconcile the CIF cohort with the primary first-discovery count
    rec = []
    for d in DS:
        data = sim.load(d); mr = data._mule_round; n = len(mr); hold = np.random.default_rng(12345).random(n) < 0.2
        for ln in ["pu", "cleared"]:
            for sd in seeds:
                f = f"results/s4_{d}/{ln}_s{sd}.json"
                if not os.path.exists(f): continue
                r = json.load(open(f)); T = r["log"][-1]["t"] + 1; t0 = r["t_start"]
                det = np.array(r["det"]) if r["det"] else np.zeros((0, 3), int)
                coh = (mr >= t0 - 1) & (mr < T - 1) & ~hold; pre = (mr >= 0) & (mr < t0 - 1) & ~hold
                ids = det[:, 0] if len(det) else np.array([], int)
                rec.append(dict(data=d, learner=ln, seed=sd, credited=len(ids), in_cohort=int(coh[ids].sum()), onset_before_test=int(pre[ids].sum()),
                                other=int(len(ids) - coh[ids].sum() - pre[ids].sum()), cohort=int(coh.sum()), crude=float(coh[ids].sum() / max(1, coh.sum()))))
    RC = pd.DataFrame(rec); RC.to_csv("results/rev4_cif_reconciliation.csv", index=False)
    lastk = 10
    rows = ["| Dataset | Learner | First discoveries (primary count) | of which onset in test window (CIF cohort) | of which onset before the test window | Other | CIF cohort size | Crude share of cohort discovered by the horizon | Aalen–Johansen own-discovery incidence at " + str(lastk) + " rounds since onset |", "|---|---|---|---|---|---|---|---|---|"]
    for d in DS:
        for ln in ["pu", "cleared"]:
            g = RC[(RC.data == d) & (RC.learner == ln)]; c = C[(C.data == d) & (C.learner == ln)]
            if not len(g): continue
            aj = f"{c[f'det@{lastk}'].mean()*100:.1f}%" if f"det@{lastk}" in c and c[f"det@{lastk}"].notna().any() else "–"
            rows.append(f"| {NM[d]} | {LN[ln]} | {g.credited.mean():,.1f} | {g.in_cohort.mean():,.1f} | {g.onset_before_test.mean():,.1f} | {g.other.mean():.1f} | {g.cohort.mean():,.0f} | {g.crude.mean()*100:.1f}% | {aj} |")
    out["S2_CIFREC"] = "\n".join(rows)
    # ---------------- learning x policy factorial (revision 3, A04) ----------------
    fac = []
    rows = ["| Dataset | A: PU | B: PU + rule | C: cleared | D: cleared + rule | D − B (primary) [95% CI]; W/L/T; Holm p | Equivalent (±5%)? | B − A [95% CI] | C − B [95% CI] | Interaction (D−B)−(C−A), detections [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DS:
        g = {k: S(R, f"s4_{d}", k) for k in ["pu", "pu_clr", "cleared", "cleared_clr"]}
        if not all(len(v) for v in g.values()): continue
        X = pd.concat(g, axis=1).dropna(); A_, B_, C_, D_ = X.pu, X.pu_clr, X.cleared, X.cleared_clr
        oDB = paired(D_, B_, "cleared_clr vs pu_clr", margin=0.05); oBA = paired(B_, A_, "pu_clr vs pu"); oCB = paired(C_, B_, "cleared vs pu_clr")
        oCA = paired(C_, A_, "cleared vs pu"); oDC = paired(D_, C_, "cleared_clr vs cleared")
        for fm, o in [("factorial_primary", oDB), ("factorial_secondary", oBA), ("factorial_secondary", oCB), ("factorial_secondary", oDC)]:
            fac.append(dict(family=fm, data=d, metric="det", **o))
        it = (D_ - B_) - (C_ - A_); bs = np.random.default_rng(2).integers(0, len(it), (10000, len(it))); ib = it.values[bs].mean(1)
        fac.append(dict(family="factorial_interaction", data=d, metric="det", comparison="(D-B)-(C-A)", n=len(it), mean_a=float(it.mean()), mean_b=0.0,
                        rel=np.nan, rel_lo=float(np.percentile(ib, 2.5)), rel_hi=float(np.percentile(ib, 97.5)), wins=int((it > 0).sum()), losses=int((it < 0).sum()),
                        p_perm=np.nan, p_sign=np.nan))
        out.setdefault("_fac", {})[d] = dict(DB=oDB, BA=oBA, CB=oCB, CA=oCA, DC=oDC, it=(float(it.mean()), float(np.percentile(ib, 2.5)), float(np.percentile(ib, 97.5))))
    FF = pd.DataFrame(fac)
    if len(FF):
        FF["p_holm"] = np.nan
        for fm, gg in FF.groupby("family"):
            if gg.p_perm.notna().all(): FF.loc[gg.index, "p_holm"] = holm(gg.p_perm.values)
        F = pd.concat([F, FF], ignore_index=True); F.to_csv("results/rev4_stats.csv", index=False)
    for d, z in out.pop("_fac", {}).items():
        o = z["DB"]; ph = F[(F.family == "factorial_primary") & (F.data == d)].p_holm.iloc[0]
        eq = "yes" if o.get("equivalent") else "no"
        m = lambda k: f"{S(R, f's4_{d}', k).mean():,.1f}"
        rows.append(f"| {NM[d]} | {m('pu')} | {m('pu_clr')} | {m('cleared')} | {m('cleared_clr')} | {pct(o['rel'])} {ci(o['rel_lo'], o['rel_hi'])}; {wlt(o)}; {fmt_p(ph)} | {eq} | "
                    f"{pct(z['BA']['rel'])} {ci(z['BA']['rel_lo'], z['BA']['rel_hi'])} | {pct(z['CB']['rel'])} {ci(z['CB']['rel_lo'], z['CB']['rel_hi'])} | " +
                    (f"{z['it'][0]:+,.1f} [{z['it'][1]:+,.1f}, {z['it'][2]:+,.1f}] |").replace("-", "−"))
    out["S3_FACTORIAL"] = "\n".join(rows)
    rows = ["| Dataset | Arm | First discoveries | Operational yield | Detections per investigation | Share of budget on cleared accounts | Distinct accounts investigated | False confirmations | Mean open jobs | Active share of selected (q) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for d in DS:
        for k, lab in [("pu", "A: PU"), ("pu_clr", "B: PU + rule"), ("cleared", "C: cleared"), ("cleared_clr", "D: cleared + rule")]:
            g = R[(R.tag == f"s4_{d}") & (R.learner == k)]
            if not len(g): continue
            rows.append(f"| {NM[d]} | {lab} | {g.det.mean():,.1f} | {g.det_op.mean():,.1f} | {g.yld.mean():.3f} | {g.reinv_share.mean()*100:.1f}% | {g.n_unique.mean():,.0f} | {g.false_conf.mean():.1f} | {g.pending_mean.mean():.0f} | {g.q_led.mean():.3f} |")
    out["S3_FAC_OUTCOMES"] = "\n".join(rows)
    rows = ["| Dataset | B: PU + rule (k = 3) | D: cleared + rule (k = 3) | D − B [95% CI]; W/L/T | Share on cleared accounts, B / D |", "|---|---|---|---|---|"]
    for d in DS:
        A3, B3 = S(R, f"s4_{d}", "cleared_clr3"), S(R, f"s4_{d}", "pu_clr3")
        if not (len(A3) and len(B3)): continue
        o = paired(A3, B3, ""); gB = R[(R.tag == f"s4_{d}") & (R.learner == "pu_clr3")]; gD = R[(R.tag == f"s4_{d}") & (R.learner == "cleared_clr3")]
        rows.append(f"| {NM[d]} | {o['mean_b']:,.1f} | {o['mean_a']:,.1f} | {pct(o['rel'])} {ci(o['rel_lo'], o['rel_hi'])}; {wlt(o)} | {gB.reinv_share.mean()*100:.1f}% / {gD.reinv_share.mean()*100:.1f}% |")
    out["S3_K3"] = "\n".join(rows)
    # event order (A02): first discovery vs own confirmation after an external report
    rows = ["| Dataset | Learner | First discoveries (primary) | Own confirmations after a report | Operational yield | External reports of mules (any) |", "|---|---|---|---|---|---|"]
    for d in DS:
        for k in ["pu", "cleared"]:
            g = R[(R.tag == f"s4_{d}") & (R.learner == k)]
            if not len(g): continue
            rows.append(f"| {NM[d]} | {LN[k]} | {g.det.mean():,.1f} | {(g.det_op - g.det).mean():.1f} | {g.det_op.mean():,.1f} | {g.n_reports.mean():,.1f} |")
    out["S3_EVENTS"] = "\n".join(rows)
    # per-seed table (supplement)
    P = R[R.tag.str.startswith("s4_")].pivot_table(index=["data", "seed"], columns="learner", values="det").reset_index()
    P.to_csv("results/rev4_perseed_closedloop.csv", index=False)
    json.dump(out, open("results/rev4_tables.json", "w"), indent=1)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
    cols = ["family", "data", "metric", "comparison", "n", "mean_a", "mean_b", "rel", "rel_lo", "rel_hi", "wins", "losses", "p_perm", "p_sign", "p_holm"]
    with open("results/rev4_report.txt", "w") as fh:
        fh.write(F[cols].round(4).to_string() + "\n\n" + "\n\n".join(f"{k}\n{v}" for k, v in out.items()))
    for k, v in out.items(): print(k); print(v); print()
