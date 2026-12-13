"""Re-hash every file listed in the protocol manifest (and its PaySim addendum) and compare; report the earliest
modification time of any Study 2 test-window result file. File times are local evidence only, not a third-party timestamp."""
import json, hashlib, os, glob, datetime as dt
M = json.load(open("results/protocol_v4_manifest.json")); L = []
def chk(block, label):
    for f, h in block.items():
        cur = hashlib.sha256(open(f, "rb").read()).hexdigest() if os.path.exists(f) else "missing"
        L.append(f"{label:9s} {'MATCH' if cur == h else 'SUPERSEDED' if os.path.exists(f) else 'MISSING':10s} {f}")
chk(M["sha256"], "freeze"); chk(M["addendum_paysimc"]["sha256"], "addendum")
fs = [f for p in ("s4_", "s4grid_", "s4scen_", "s4fx_", "rp4_") for f in glob.glob(f"results/{p}*/*.json")]
t0 = min(os.path.getmtime(f) for f in fs)
L.append(f"freeze at {M['frozen_at_utc']} UTC; addendum at {M['addendum_paysimc']['at_utc']}; earliest Study 2 test-window result file written {dt.datetime.utcfromtimestamp(t0).isoformat(timespec='seconds')} UTC ({len(fs)} files)")
L.append("A file marked SUPERSEDED in the freeze block must MATCH in the addendum block (the addendum replaced it before any PaySim run).")
open("results/manifest_verification.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
