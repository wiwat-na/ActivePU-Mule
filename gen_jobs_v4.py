"""Revision 3 job files (protocol v4). Reads development choices from results/dev4_winners.json and devNN_winners.json."""
import json, sys
W = json.load(open("results/dev4_winners.json")); PR = json.load(open("results/devNN_winners.json"))
DS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["paysimc", "hic", "lic", "elliptic"]
prior = lambda d: W[d].get("prior", PR.get(d))
def job(d, seed, tag, name, cfg, extra=""):
    c = {"v3": True, "v4": True, "B": 100, **cfg}
    return f"python3 sim.py --data {d} --policy risk --seed {seed} --tag {tag} --name {name} --cfg '{json.dumps(c)}'{extra} > /dev/null 2>&1"
main, grid, scen, fx = [], [], [], []
for d in DS:
    clr = {"clr_aware": {"k": W[d]["clr_k"]}}
    for s in range(20, 40):
        main += [job(d, s, f"s4_{d}", "pu", {}, " --log_sels"), job(d, s, f"s4_{d}", "pu_clr", clr),
                 job(d, s, f"s4_{d}", "cleared", {"use_cleared": True}), job(d, s, f"s4_{d}", "cleared_clr", {"use_cleared": True, **clr})]
    for s in range(20, 40):
        for ln in ["nnpu", "nnpnu", "nnpnu_noise"]:
            main.append(job(d, s, f"s4_{d}", ln, {"learner": ln, "prior": prior(d), **W[d][ln], **({"use_cleared": True} if ln != "nnpu" else {})}))
        main.append(job(d, s, f"s4_{d}", "oracle_cleared", {"use_cleared": True}).replace("--policy risk", "--policy oracle"))
    for s in range(20, 25):
        main.append(job(d, s, f"s4_{d}", "nnpu_oraclepi", {"learner": "nnpu", "prior": {"paysimc": 0.00171, "hic": 0.00887, "lic": 0.00561, "elliptic": 0.0223}[d], **W[d]["nnpu"]}))
        main += [job(d, s, f"s4_{d}", "pu_clr3", {"clr_aware": {"k": 3}}), job(d, s, f"s4_{d}", "cleared_clr3", {"use_cleared": True, "clr_aware": {"k": 3}})]
        for nm, c in [("bhet", {"beta_het": [0.05, 0.25]}), ("work", {"workload": True}), ("work1", {"workload": True, "workload_k": 1})]:
            scen += [job(d, s, f"s4scen_{d}", f"pu_{nm}", c), job(d, s, f"s4scen_{d}", f"cleared_{nm}", {**c, "use_cleared": True})]
        if d in ("paysimc", "hic"):
            for b in [0, 0.1, 0.3]:
                for B in [50, 100]:
                    if b == 0.1 and B == 100: continue
                    grid += [job(d, s, f"s4grid_{d}", f"pu_b{b}_B{B}", {"B": B, "beta": b}), job(d, s, f"s4grid_{d}", f"cleared_b{b}_B{B}", {"B": B, "beta": b, "use_cleared": True})]
if "hic" in DS:
    for s in range(20, 30):
        for dd, tg in [("hic_fx11", "s4fx_hicfx11"), ("hicfull", "s4fx_hicfull")]:
            fx += [job(dd, s, tg, "pu", {}), job(dd, s, tg, "cleared", {"use_cleared": True})]
suf = "_".join(DS) if len(sys.argv) > 1 else "all"
for nm, J in [("main", main), ("rest", grid + scen + fx)]:
    open(f"jobs_s4{nm}_{suf}.txt", "w").write("\n".join(J) + "\n"); print(nm, len(J))
