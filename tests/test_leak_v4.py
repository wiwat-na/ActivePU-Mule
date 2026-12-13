"""Leakage audit v4 (revision 3, protocol v4: fixed B, causal FX, prefix-stable account index).
[label]   counterfactual labels: rewrite ground truth of every never-investigated account (hold-out included);
          external-report stream held fixed -> every selection identical. Learners: PU, cleared, nnPU, nnPNU,
          noise-aware nnPNU, and frozen-log replay.
[hold]    hold-out label perturbation: scramble only hold-out labels (oracle AND external stream) -> selections
          identical while hold-out AP changes (shows the hold-out is read only by evaluation).
[prefix]  raw-preprocessing prefix: dataset rebuilt from raw CSV rows before round 12 only (FX, index, categories
          recomputed) -> identical selections in rounds 8..11 as the full-horizon dataset.
[budget]  fixed budget: B identical under label perturbation (B=100); the earlier kappa rule is label-dependent.
[assert]  v3 invariants (cand, P, U, N exclude hold-out / pending) asserted every round inside sim.simulate."""
import sys, os, json, hashlib, tempfile, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sim
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
cfg0 = {**sim.BASE_CFG, "v3": True, "v4": True, "B": 100}
LEARN = {"PU": {}, "cleared": {"use_cleared": True}, "nnPU": {"learner": "nnpu", "prior": 0.01},
         "nnPNU": {"use_cleared": True, "learner": "nnpnu", "prior": 0.01},
         "nnPNU-noise": {"use_cleared": True, "learner": "nnpnu_noise", "prior": 0.01},
         "PU+rule": {"clr_aware": {"k": 1000000}}, "cleared+rule": {"use_cleared": True, "clr_aware": {"k": 1000000}}}
ONLY = sys.argv[1].split(",") if len(sys.argv) > 1 else ["lic", "hic"]
NR = int(os.environ.get("LEAK_ROUNDS", 3))
res = []
def rec(kind, ds, ln, ok, extra=""):
    res.append(dict(test=kind, data=ds, learner=ln, result="PASS" if ok else "FAIL", note=extra))
    print(f"[{kind}] {ds:6s} {ln:12s}", "PASS" if ok else "FAIL", extra, flush=True)
def same(a, b): return len(a["sels"]) == len(b["sels"]) and all(np.array_equal(x, y) for x, y in zip(a["sels"], b["sels"]))
for ds in ONLY:
    data = sim.load(ds); t0 = data.meta["eval_start"]; T = t0 + NR
    hold = np.random.default_rng(12345).random(data.n) < cfg0["holdout"]
    for ln, lc in LEARN.items():
        cfg = {**cfg0, **lc}
        a = sim.simulate(ds, "risk", 3, cfg, t_start=t0, t_end=T, data=sim.load(ds), record_selections=True)
        inv = np.unique(np.concatenate(a["sels"]))
        mr = data._mule_round.copy(); other = np.setdiff1d(np.arange(len(mr)), inv)
        rng = np.random.default_rng(1); mr[other] = np.where(rng.random(len(other)) < 0.5, -1, rng.integers(0, T, len(other)))
        b = sim.simulate(ds, "risk", 3, cfg, t_start=t0, t_end=T, data=sim.load(ds), record_selections=True,
                         oracle_override=mr, exo_override=data._mule_round)
        rec("label", ds, ln, same(a, b), f"labels changed: {int((mr != data._mule_round).sum())}")
        if ln == "PU":   # budget check, and a log for the replay test
            rec("budget", ds, "fixed B=100", a["B"] == b["B"] == 100, f"B={a['B']},{b['B']}")
            Mk = sim.simulate  # kappa rule: B depends on the number of true mules (documented, not used in Study 2)
            mr_e = data._mule_round; Mt = int(((mr_e >= t0 - 1) & (mr_e < T - 1) & ~hold).sum()); Mp = int(((mr >= t0 - 1) & (mr < T - 1) & ~hold).sum())
            rec("budget", ds, "kappa rule", Mt != Mp, f"kappa-B would change: M={Mt} vs {Mp} (label-dependent, retired)")
            fn = os.path.join(tempfile.gettempdir(), f"replaylog_{ds}.json")
            json.dump({"sels_by_t": {str(k): np.asarray(v).tolist() for k, v in a["sels_by_t"].items()},
                       "rm_by_t": {str(k): np.asarray(v).tolist() for k, v in a["rm_by_t"].items()}}, open(fn, "w"))
            for rl, rc in [("replay-cleared", {"use_cleared": True}), ("replay-nnPNU-noise", LEARN["nnPNU-noise"])]:
                c2 = {**cfg0, **rc, "replay_file": fn}
                ra = sim.simulate(ds, "replay", 3, c2, t_start=t0, t_end=T, data=sim.load(ds), record_selections=True)
                rb = sim.simulate(ds, "replay", 3, c2, t_start=t0, t_end=T, data=sim.load(ds), record_selections=True,
                                  oracle_override=mr, exo_override=data._mule_round)
                rec("label", ds, rl, same(ra, rb) and same(ra, a), "replay selections == logged selections")
        if ln in ("PU", "cleared"):   # hold-out-only perturbation, checkpoint inside the window
            mh = data._mule_round.copy(); hi_ = np.flatnonzero(hold); r2 = np.random.default_rng(2)
            mh[hi_] = np.where(r2.random(len(hi_)) < 0.5, -1, r2.integers(0, T, len(hi_)))
            c = sim.simulate(ds, "risk", 3, cfg, t_start=t0, t_end=T, data=sim.load(ds), record_selections=True,
                             oracle_override=mh, exo_override=mh)
            apa = [x[2] for x in a["ckpt"]]; apc = [x[2] for x in c["ckpt"]]
            rec("hold", ds, ln, same(a, c) and apa != apc, f"AP orig {np.round(apa,4).tolist()} vs perturbed {np.round(apc,4).tolist()}")
if "hic" in ONLY and os.path.exists(os.path.join(ROOT, "data", "hic_t12")):
    for ln in ["PU", "cleared"]:
        cfg = {**cfg0, **LEARN[ln]}
        a = sim.simulate("hic", "risk", 3, cfg, t_start=8, t_end=12, data=sim.load("hic"), record_selections=True)
        b = sim.simulate("hic_t12", "risk", 3, cfg, t_start=8, t_end=12, data=sim.load("hic_t12"), record_selections=True)
        rec("prefix", "hic", ln, same(a, b), "raw rows >= round 12 removed before preprocessing")
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
H = {f: sha(os.path.join(ROOT, f)) for f in ["sim.py", "prep_tx.py", "tests/test_leak_v4.py"]}
for d in ONLY + (["hic_t12"] if "hic" in ONLY else []):
    for f in sorted(os.listdir(os.path.join(ROOT, "data", d))): H[f"data/{d}/{f}"] = sha(os.path.join(ROOT, "data", d, f))
out = os.path.join(ROOT, "results", "leak_v4_" + "_".join(ONLY) + ".json")
json.dump(dict(results=res, sha256_16=H, assertions="v3 invariants asserted every round (sim.simulate, strict=True)"), open(out, "w"), indent=1)
print(f"{sum(r['result']=='PASS' for r in res)}/{len(res)} PASS")
