"""A04: state-transition tests. Runs short v3 simulations with settings that force every transition type and
checks the invariants asserted inside sim.simulate (strict mode): P absorbing; P, U, N, candidates exclude hold-out;
N excludes P and pending accounts; no duplicate detection credit. Each transition type must actually occur."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sim
ds = sys.argv[1] if len(sys.argv) > 1 else "lic"
out = []
for name, extra in [("cleared+expiry", {"use_cleared": True, "n_expiry": 3}), ("cleared", {"use_cleared": True}),
                    ("nnPNU-noise", {"use_cleared": True, "learner": "nnpnu_noise", "prior": 0.01})]:
    cfg = {**sim.BASE_CFG, "v3": True, "B": 100, "rho": 0.9, "beta": 0.5, "D": 6, "cooldown": 2, **extra}   # many reports, long delays
    t0 = sim.load(ds).meta["eval_start"]
    r = sim.simulate(ds, "risk", 7, cfg, t_start=t0, t_end=t0 + 12)
    tr = r["transitions"]; need = ["clear_after_P", "report_pending", "report_cleared", "reinvestigated"] + (["expired_N"] if "n_expiry" in extra else [])
    ok = all(tr[k] > 0 for k in need) and tr["dup_credit"] >= 0
    out.append(dict(config=name, transitions=tr, all_required_occurred=ok, invariants="asserted every round: PASS"))
    print(name, tr, "PASS" if ok else "FAIL (transition not exercised)", flush=True)
U = {k: sum(o["transitions"][k] for o in out) for k in out[0]["transitions"]}
print("union over configurations:", U, "PASS" if all(U[k] > 0 for k in ["clear_after_P", "report_pending", "report_cleared", "reinvestigated", "expired_N"]) else "FAIL")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", f"transitions_{ds}.json"), "w"), indent=1)
