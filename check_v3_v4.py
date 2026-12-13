"""Checks that v4 changes are evaluation-only where the data did not change: standard-PU selections under v3 (revision 2)
and v4 (revision 3) for HI-Small, LI-Small and Elliptic, every seed 20-39; and replay reuse (rp4chk vs revision-2 replay)."""
import json, os, glob
n = same = 0; diff = []
for d in ["hic", "lic", "elliptic"]:
    for s in range(20, 40):
        a, b = f"results/s2_{d}/pu_s{s}.json", f"results/s4_{d}/pu_s{s}.json"
        if not (os.path.exists(a) and os.path.exists(b)): continue
        n += 1; x = json.load(open(a))["sels_by_t"]; y = json.load(open(b))["sels_by_t"]
        if x == y: same += 1
        else: diff.append(f"{d}:{s}")
open("results/sel_identity_v3_v4.txt", "w").write(f"{same}/{n} runs identical" + (f"; differing: {', '.join(diff)}" if diff else ""))
m = ok = 0
for f in glob.glob("results/rp4chk_*/*.json"):
    d = f.split("rp4chk_")[1].split("/")[0]; g = f.replace(f"rp4chk_{d}", f"rp_{d}")
    if not os.path.exists(g): continue
    m += 1; ok += json.load(open(f))["ckpt"] == json.load(open(g))["ckpt"]
open("results/replay_reuse_check.txt", "w").write(f"{ok}/{m} re-run replays (cleared and risk-matched learners, seed 20) reproduce the revision-2 checkpoint AP and precision@B exactly")
print(open("results/sel_identity_v3_v4.txt").read()); print(open("results/replay_reuse_check.txt").read())
