"""Counterfactual leakage test: changing the ground truth of accounts that were never investigated must not change
any selection. If a policy or learner peeked at labels, the selections would differ."""
import sys, numpy as np; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sim
cfg = {**sim.BASE_CFG, "alpha": 0.0, "beta": 0.0, "rho": 0.0}
for name, T in [("hi", 9), ("elliptic", 14)]:
    data = sim.load(name)
    for pol in ["risk", "pax", "c2al", "div", "unc", "randrisk", "random"]:
        a = sim.simulate(name, pol, 3, cfg, t_end=T, data=sim.load(name), record_selections=True)
        inv = np.unique(np.concatenate(a["sels"]))
        mr = data._mule_round.copy(); other = np.setdiff1d(np.arange(len(mr)), inv)
        rng = np.random.default_rng(1); mr[other] = np.where(rng.random(len(other)) < 0.5, -1, rng.integers(0, T, len(other)))
        b = sim.simulate(name, pol, 3, {**cfg, "B": a["B"]}, t_end=T, data=sim.load(name), record_selections=True, oracle_override=mr)
        same = all(np.array_equal(x, y) for x, y in zip(a["sels"], b["sels"]))
        print(name, pol, "PASS" if same else "FAIL", "labels changed:", int((mr != data._mule_round).sum()), flush=True)
        assert same
