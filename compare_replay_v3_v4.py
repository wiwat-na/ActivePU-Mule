"""Compare v4 re-runs of the bagging-learner replays with the protocol-v3 (v3) replays of the same logs, per dataset/seed/learner:
logged selections, and hold-out AP and precision@B at every checkpoint."""
import json, glob, os, numpy as np
n = same_sel = same_m = 0; maxd = 0.0; rows = []
for d in ["hic", "lic", "elliptic"]:
    for f in sorted(glob.glob(f"results/rp4_{d}/*.json")):
        b = os.path.basename(f)
        if b.startswith("nnp"): continue
        g = f"results/_superseded_rp_v3copies/{d}/{b}"
        if not os.path.exists(g): continue
        a, c = json.load(open(f)), json.load(open(g)); n += 1
        sa = a.get("sels_by_t") or a.get("sels"); sc = c.get("sels_by_t") or c.get("sels")
        same_sel += int(sa == sc) if sa is not None else 0
        ka = [tuple(x[2:]) for x in a["ckpt"]]; kc = [tuple(x[2:]) for x in c["ckpt"]]
        if len(ka) == len(kc) and len(ka):
            dd = max(abs((p or 0) - (q or 0)) for u, v in zip(ka, kc) for p, q in zip(u, v)); maxd = max(maxd, dd); same_m += int(dd < 1e-12)
msg = f"{same_m}/{n} replay runs reproduce the protocol-v3 checkpoint AP and precision@B exactly (largest absolute difference {maxd:.2e})"
open("results/replay_v3_v4_compare.txt", "w").write(msg + "\n"); print(msg)
