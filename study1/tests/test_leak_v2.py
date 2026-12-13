"""Leakage audit v2.
(1) Counterfactual label test: rewrite the ground truth of every account a run never investigated; with the observable
    event log held fixed (budget B, external report stream, hold-out set, candidate eligibility), every selection
    must be identical. Default analyst error, false alarms and external reports are ON. Both learners.
(2) Prefix invariance: selections in rounds < T1 must not depend on transactions or labels from rounds >= T1."""
import sys, os, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sim
cfg0 = dict(sim.BASE_CFG)
LEARN = {"PU": {}, "cleared": {"use_cleared": True}}
ONLY = sys.argv[1].split(",") if len(sys.argv) > 1 else None   # optional: datasets to run
NR = int(os.environ.get("LEAK_ROUNDS", 3))                       # test rounds per counterfactual check
_part1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "leak_test_v2_part1.txt")
DONE = {tuple(l.split()[1:4]) for l in open(_part1) if l.startswith("[label]") and "PASS" in l} if os.path.exists(_part1) else set()
PLAN = {"hi": ["risk", "pax", "c2al", "div", "unc", "randrisk", "random"], "elliptic": ["risk", "pax", "c2al", "div", "unc", "randrisk", "random"],
        "li": ["risk", "pax", "unc"], "paysim": ["risk", "pax", "unc"]}
n_pass = n_all = 0
for name, pols in PLAN.items():
    if ONLY and name not in ONLY: continue
    data = sim.load(name); t0 = data.meta["eval_start"]; T = t0 + NR
    for ln, lc in LEARN.items():
        for pol in pols:
            if (name, ln, pol) in DONE: continue
            cfg = {**cfg0, **lc}
            a = sim.simulate(name, pol, 3, cfg, t_start=t0, t_end=T, data=sim.load(name), record_selections=True)
            inv = np.unique(np.concatenate(a["sels"]))
            mr = data._mule_round.copy(); other = np.setdiff1d(np.arange(len(mr)), inv)
            rng = np.random.default_rng(1); mr[other] = np.where(rng.random(len(other)) < 0.5, -1, rng.integers(0, T, len(other)))
            b = sim.simulate(name, pol, 3, {**cfg, "B": a["B"]}, t_start=t0, t_end=T, data=sim.load(name), record_selections=True,
                             oracle_override=mr, exo_override=data._mule_round)
            same = all(np.array_equal(x, y) for x, y in zip(a["sels"], b["sels"]))
            n_all += 1; n_pass += same
            print(f"[label] {name:8s} {ln:8s} {pol:8s}", "PASS" if same else "FAIL", "labels changed:", int((mr != data._mule_round).sum()), flush=True)
    for pol in ["risk", "pax"]:
        cfg = {**cfg0, "use_cleared": True}
        a = sim.simulate(name, pol, 3, cfg, t_start=t0, t_end=t0 + 3, data=sim.load(name), record_selections=True)
        b = sim.simulate(name, pol, 3, {**cfg, "B": a["B"]}, t_start=t0, t_end=t0 + 6, data=sim.load(name), record_selections=True)
        a2 = sim.simulate(name, pol, 3, {**cfg, "B": a["B"]}, t_start=t0, t_end=t0 + 3, data=sim.load(name), record_selections=True)
        same = all(np.array_equal(x, y) for x, y in zip(a2["sels"], b["sels"][: len(a2["sels"])]))
        n_all += 1; n_pass += same
        print(f"[prefix] {name:8s} cleared  {pol:8s}", "PASS" if same else "FAIL", flush=True)
print(f"{n_pass}/{n_all} PASS")
