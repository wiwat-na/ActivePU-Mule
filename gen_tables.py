import pandas as pd, numpy as np, json, glob, re
from scipy.stats import wilcoxon, ttest_rel
DN={"paysim":"PaySim","hi":"HI-Small","li":"LI-Small","elliptic":"Elliptic"}
a=pd.read_csv("results/main_runs.csv"); b=pd.read_csv("results/mainC_full_runs.csv")
try: c=pd.read_csv("results/mainCx_runs.csv")
except Exception: c=pd.DataFrame(columns=a.columns)
D=pd.concat([a,b,c]); T={}
def f(x,d=1): return f"{x:,.{d}f}"
# Table 4
rows=["| Dataset | Learner | Policy | Mules detected | Δ vs standard PU risk-only | Precision | AUC-R | AP | TTD (h) |","|---|---|---|---|---|---|---|---|---|"]
for d in DN:
    g=D[D.data==d]; base=g[g.policy=="risk"].set_index("seed").det.astype(float)
    for lp,lab,pol in [("risk","Standard PU","Risk-only"),("riskC","Cleared as negatives","Risk-only"),("paxOwn","Standard PU","PAX (dev-tuned)"),("paxC","Cleared as negatives","PAX (dev-tuned)")]:
        x=g[g.policy==lp]
        if d=="paysim" and lp=="paxC": x=g[g.policy=="riskC"]
        if x.empty: continue
        xs=x.set_index("seed").det.astype(float); 
        if lp=="risk": dl="–"
        else:
            p=wilcoxon(xs,base.loc[xs.index]).pvalue if (xs!=base.loc[xs.index]).any() else 1
            dl=f"{100*(xs.mean()/base.mean()-1):+.0f}% (p = {p:.3f})"
        pol2=pol+(" = risk-only" if d=="paysim" and lp=="paxC" else "")
        rows.append(f"| {DN[d]} | {lab} | {pol2} | {f(xs.mean())} ± {f(xs.std())} | {dl} | {x.prec.mean():.3f} | {x.auc_recall.mean():.3f} | {x.ap.mean():.3f} | {x.ttd_det_med_h.mean():,.0f} |")
T[4]="\n".join(rows)
# Table 5 and 6 from mech_report
W=pd.read_csv("results/mech_report.csv")
rows=["| Dataset | Standard PU | Random extra negatives | Cleared as negatives | Random vs PU | Cleared vs random |","|---|---|---|---|---|---|"]
for d in ["paysim","hi","li"]:
    w=W[(W.exp=="RN")&(W.data==d)&(W.metric=="det")]
    r1=w[(w.A=="riskRN")&(w.B=="risk")]; r2=w[(w.A=="riskC")&(w.B=="riskRN")]
    if r1.empty: continue
    r1=r1.iloc[0]; r2=r2.iloc[0]
    wa=W[(W.exp=="RN")&(W.data==d)&(W.metric=="ap")]; a1=wa[(wa.A=="riskRN")&(wa.B=="risk")].iloc[0]; a2=wa[(wa.A=="riskC")&(wa.B=="riskRN")].iloc[0]
    rows.append(f"| {DN[d]} | {f(r1.meanB)} (AP {a1.meanB:.3f}) | {f(r1.meanA)} (AP {a1.meanA:.3f}) | {f(r2.meanA)} (AP {a2.meanA:.3f}) | {r1['diff%']:+.0f}% (p = {r1.p_t:.3f}) | {r2['diff%']:+.0f}% (p = {r2.p_t:.4f}) |")
T[5]="\n".join(rows)
G=W[W.exp=="grid"].copy(); G["s"]=G.A.map(lambda a:"default" if a=="riskC" else a.split("_",1)[1])
lab={"default":"Default (D = 3, β = 0.1, κ = 0.5)","D0":"Delay D = 0","D1":"Delay D = 1","D7":"Delay D = 7","beta0.0":"Miss rate β = 0","beta0.3":"Miss rate β = 0.3","kappa0.25":"Budget κ = 0.25","kappa1.0":"Budget κ = 1","kappa2.0":"Budget κ = 2"}
rows=["| Setting | PaySim standard PU | PaySim cleared | Ratio | HI-Small standard PU | HI-Small cleared | Ratio |","|---|---|---|---|---|---|---|"]
for s,l in lab.items():
    cells=[]
    for d in ["paysim","hi"]:
        r=G[(G.data==d)&(G.s==s)]
        cells+= [f(r.meanB.iloc[0]),f(r.meanA.iloc[0]),f"{r.meanA.iloc[0]/r.meanB.iloc[0]:.2f}{'*' if r.p_t.iloc[0]<0.05 else ''}"] if len(r) else ["–","–","–"]
    rows.append(f"| {l} | "+" | ".join(cells)+" |")
T[6]="\n".join(rows)
# Table 7: acquisition policies
PL=[("risk","Risk-only","Standard PU"),("paxOwn","PAX (dev-tuned)","Standard PU"),("paxTr","PAX-transfer (PaySim config)","Standard PU"),("unc","Uncertainty","Standard PU"),("randrisk","Randomized risk","Standard PU"),("div","Diversity","Standard PU"),("c2al","C²AL-style","Standard PU"),("random","Random","Standard PU"),
    ("riskC","Risk-only","Cleared"),("paxC","PAX (dev-tuned)","Cleared"),("uncC","Uncertainty","Cleared"),("randriskC","Randomized risk","Cleared")]
rows=["| Dataset | Learner | Policy | Seeds | Mules detected | Precision | AP | TTD (h) |","|---|---|---|---|---|---|---|---|"]
for d in DN:
    g=D[D.data==d]
    for p,l,ln in PL:
        x=g[g.policy==p]
        if x.empty: continue
        rows.append(f"| {DN[d]} | {ln} | {l} | {len(x)} | {f(x.det.mean())} ± {f(x.det.std())} | {x.prec.mean():.3f} | {x.ap.mean():.3f} | {x.ttd_det_med_h.mean():,.0f} |")
T[7]="\n".join(rows)
json.dump(T,open("results/tables_v2.json","w")); print(T[4]); print(T[5]); print(T[6])
