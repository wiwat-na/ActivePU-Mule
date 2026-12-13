"""Revision 3, A03: raw-preprocessing prefix tests at several cut-offs (protocol v4).
For each cut-off c, the dataset is rebuilt from the raw file with every raw row from round c on removed
(prep_tx.py with TRUNC_ROUND=c). The test checks (i) data level: transactions, labels (mule_round) and account
keys restricted to rounds < c are identical, and (ii) run level: selections and the event ledger of rounds < c are
identical between the full and the truncated dataset, for standard PU and cleared-as-negative learners."""
import sys, os, json, hashlib, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
import sim

CASES = [("paysimc", 15), ("paysimc", 20), ("hic", 10), ("hic", 12), ("hic", 16), ("lic", 10), ("lic", 14)]
only = sys.argv[1:] or None
LEARN = {"PU": {}, "cleared": {"use_cleared": True}}
res = []

def keys(d):
    p = os.path.join(ROOT, "data", d, "acc_keys.parquet")
    return pd.read_parquet(p).key.values if os.path.exists(p) else None

for full, c in CASES:
    if only and full not in only: continue
    tr = f"{full}_t{c}"
    A = pd.read_parquet(os.path.join(ROOT, "data", full, "tx.parquet")); Bt = pd.read_parquet(os.path.join(ROOT, "data", tr, "tx.parquet"))
    A = A[A.r < c].reset_index(drop=True); Bt = Bt[Bt.r < c].reset_index(drop=True)
    ka, kb = keys(full), keys(tr); n = len(kb)
    ma = pd.read_parquet(os.path.join(ROOT, "data", full, "acc.parquet")).mule_round.values[:n]
    mb = pd.read_parquet(os.path.join(ROOT, "data", tr, "acc.parquet")).mule_round.values
    ma_c = np.where(ma < c, ma, -1); mb_c = np.where(mb < c, mb, -1)
    data_ok = A.equals(Bt) and np.array_equal(ka[:n], kb) and np.array_equal(ma_c, mb_c)
    res.append(dict(test="data", data=full, cutoff=c, learner="-", passed=bool(data_ok),
                    note="tx, keys and labels of rounds < cutoff identical"))
    print(full, c, "data", data_ok, flush=True)
    t0 = sim.load(full).meta["eval_start"]
    for ln, ex in LEARN.items():
        cfg = {**sim.BASE_CFG, "v3": True, "v4": True, "B": 100, **ex}
        a = sim.simulate(full, "risk", 3, cfg, t_start=t0, t_end=c, data=sim.load(full), record_selections=True)
        b = sim.simulate(tr, "risk", 3, cfg, t_start=t0, t_end=c, data=sim.load(tr), record_selections=True)
        sel_ok = a["sels_by_t"] == b["sels_by_t"]
        la = [x for x in a["ledger"]["inv"]]; lb = [x for x in b["ledger"]["inv"]]
        led_ok = la == lb and a["ledger"]["rep"] == b["ledger"]["rep"]
        res.append(dict(test="run", data=full, cutoff=c, learner=ln, passed=bool(sel_ok and led_ok),
                        note=f"rounds {t0}-{c - 1}: selections equal {sel_ok}, ledger equal {led_ok}, {len(la)} investigations"))
        print(full, c, ln, sel_ok, led_ok, flush=True)

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
H = {f: sha(os.path.join(ROOT, f)) for f in ["sim.py", "prep_tx.py", "tests/test_prefix_v4.py"]}
for full, c in CASES:
    if only and full not in only: continue
    for d in [full, f"{full}_t{c}"]:
        for f in sorted(os.listdir(os.path.join(ROOT, "data", d))): H[f"data/{d}/{f}"] = sha(os.path.join(ROOT, "data", d, f))
tag = "_".join(only) if only else "all"
json.dump(dict(results=res, sha256_16=H), open(os.path.join(ROOT, "results", f"prefix_v4_{tag}.json"), "w"), indent=1)
print("ALL", "PASS" if all(r["passed"] for r in res) else "FAIL")
