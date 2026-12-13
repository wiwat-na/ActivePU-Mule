"""Revision 3, A01/A02: event-ledger tests for protocol v4.
Runs short v4 simulations with settings that force every event type (reports during pending investigations,
reports after clearance, clearances after a report, re-investigations, false confirmations before onset,
outcome and report in the same round) and re-derives detection credit from the ledger alone, independently of
the simulator's own bookkeeping. Credit definition (primary, first discovery): an own investigation whose outcome
is a confirmation, of an account that was an active mule at its selection round, arriving no later than any
external report of that account (outcomes of round t are processed before reports of round t), counted once per
account. Secondary (operational yield): the same without the report condition."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sim

ds = sys.argv[1] if len(sys.argv) > 1 else "lic"
res, ok_all = [], True
U = {}
for name, extra in [("standard PU", {}), ("cleared", {"use_cleared": True}),
                    ("cleared + clearance-aware", {"use_cleared": True, "clr_aware": {"k": 3}}),
                    ("false-alarm stress", {"alpha": 0.3, "D": 10}),
                    ("pre-onset stress (synthetic onsets)", {"alpha": 0.3, "D": 10, "_onset": True})]:
    cfg = {**sim.BASE_CFG, "v3": True, "v4": True, "B": 100, "rho": 0.9, "beta": 0.5, "alpha": 0.05, "D": 6, "cooldown": 2, **extra}
    data = sim.load(ds); t0 = data.meta["eval_start"]; mr = data._mule_round.copy(); ov = None
    if cfg.pop("_onset", False):   # synthetic labels for this test only: 30% of non-mules start illicit activity at t0 + 3
        g = np.random.default_rng(99); new = (mr < 0) & (g.random(len(mr)) < 0.3); mr[new] = t0 + 3; ov = mr
    r = sim.simulate(ds, "risk", 7, cfg, t_start=t0, t_end=t0 + 12, data=data, oracle_override=ov)
    hold = np.random.default_rng(12345).random(data.n) < cfg["holdout"]
    inv = np.array(r["ledger"]["inv"], dtype=np.int64).reshape(-1, 6); rep = dict((i, t) for i, t in r["ledger"]["rep"])
    i_, ts, ta, ob, act, cr = inv.T
    checks = {}
    # 1. active-at-selection flag equals the oracle's definition
    checks["active flag = (0 <= m_a < t_sel)"] = bool(np.array_equal(act, ((mr[i_] >= 0) & (mr[i_] < ts)).astype(int)))
    # 2. independent re-derivation of primary credit (process arrivals in order of arrival round)
    credited, mine = set(), np.zeros(len(inv), int)
    for k in np.lexsort((np.arange(len(inv)), ta)):
        a = int(i_[k]); first = (a not in rep) or (rep[a] > ta[k])
        if ob[k] and act[k] and first and a not in credited: credited.add(a); mine[k] = 1
    checks["ledger credit = re-derived credit"] = bool(np.array_equal(mine, cr))
    checks["credit count = reported detections"] = int(cr.sum()) == r["log"][-1]["n_det"]
    # 3. no credit for false confirmations or future onset; no duplicate credit
    checks["no credit for accounts inactive at selection"] = bool(not (cr & (act == 0)).any())
    checks["no duplicate credit"] = len(set(i_[cr == 1].tolist())) == int(cr.sum())
    checks["no credit after an earlier external report"] = all(not (a in rep and rep[a] < t) for a, t in zip(i_[cr == 1], ta[cr == 1]))
    # 4. hold-out never investigated or reported
    checks["hold-out never investigated"] = bool(not hold[i_].any())
    checks["hold-out never reported"] = all(not hold[a] for a in rep)
    # 5. event order table (A02)
    ev = dict(own_before_report=0, report_before_own=0, same_round=0, own_only=0)
    for a in set(i_[(ob == 1) & (act == 1)].tolist()):
        t_own = int(ta[(i_ == a) & (ob == 1) & (act == 1)].min())
        if a not in rep: ev["own_only"] += 1
        elif t_own < rep[a]: ev["own_before_report"] += 1
        elif t_own == rep[a]: ev["same_round"] += 1
        else: ev["report_before_own"] += 1
    # 6. every event type exercised
    tr = r["transitions"]
    occ = dict(report_pending=tr["report_pending"], report_cleared=tr["report_cleared"], clear_after_P=tr["clear_after_P"],
               reinvestigated=tr["reinvestigated"], false_conf_preonset=tr.get("false_conf_preonset", 0),
               own_after_report=tr.get("own_after_report", 0), false_confirmations=int(((ob == 1) & (act == 0)).sum()),
               same_round=ev["same_round"])
    for k, v in occ.items(): U[k] = U.get(k, 0) + v
    ok = all(checks.values()); ok_all &= ok
    res.append(dict(config=name, checks=checks, event_order=ev, occurrences=occ, n_investigations=len(inv), n_reports=len(rep)))
    print(name, "PASS" if ok else "FAIL", checks if not ok else "", ev, occ, flush=True)
need = ["report_pending", "report_cleared", "clear_after_P", "reinvestigated", "false_conf_preonset", "own_after_report", "false_confirmations"]
cov = all(U[k] > 0 for k in need)
print("union of occurrences:", U, "coverage", "PASS" if cov else "FAIL (some event type not exercised)")
print("ALL", "PASS" if ok_all and cov else "FAIL")
json.dump(dict(runs=res, union=U, all_pass=bool(ok_all and cov)), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", f"credit_v4_{ds}.json"), "w"), indent=1)
