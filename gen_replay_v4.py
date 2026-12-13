"""Replay jobs under v4. paysimc: all learners (new dataset). hic/lic/elliptic: only the risk-estimator learners (new
development choices) plus a verification sample; other learners reuse the v3 replay results, whose logged selections are
identical under v4 (verified by tests in rev4 notes)."""
import json
W = json.load(open("results/dev4_winners.json")); PR = json.load(open("results/devNN_winners.json"))
src = [l.strip() for l in open("jobs_rp_a.txt")] + [l.strip() for l in open("jobs_rp_b.txt")]
J = []
for l in src:
    d = l.split("--data ")[1].split()[0]; nm = l.split("--name ")[1].split()[0]
    dn = "paysimc" if d == "paysim" else d
    if dn != "paysimc" and nm not in ("nnpu", "nnpnu", "nnpnu_noise") and not (nm in ("cleared", "rm") and " --seed 20 " in l): continue
    cfg = json.loads(l.split("--cfg '")[1].split("'")[0]); cfg["v4"] = True
    cfg["replay_file"] = cfg["replay_file"].replace(f"/s2_{d}/", f"/s4_{dn}/")
    if nm in ("nnpu", "nnpnu", "nnpnu_noise"): cfg.update(W[dn][nm]); cfg["prior"] = W[dn].get("prior", PR.get(dn))
    tag = f"rp4_{dn}" if not (dn != "paysimc" and nm in ("cleared", "rm")) else f"rp4chk_{dn}"
    pre = l.split("--tag")[0].replace(f"--data {d} ", f"--data {dn} ")
    J.append(f"{pre}--tag {tag} --name {nm} --cfg '{json.dumps(cfg)}' > /dev/null 2>&1")
open("jobs_rp4.txt", "w").write("\n".join(J) + "\n"); print(len(J))
