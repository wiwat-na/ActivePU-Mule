import json, glob, re, numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon
def load(tag):
    R=[]
    for f in glob.glob(f"results/{tag}/*.json"):
        r=json.load(open(f)); L=pd.DataFrame(r["log"]); nm=re.sub(r"_s\d+\.json","",f.split("/")[-1]); d,p=nm.split("_",1)
        R.append(dict(data=d,pol=p,seed=r["seed"],det=L.n_det.iloc[-1],ap=r["ckpt"][-1][2] if r["ckpt"] else np.nan))
    return pd.DataFrame(R)
df=pd.concat([load(t) for t in ["main","mainC","mech","abl","ablP"]]); df=df[df.seed<5]
out=[]
# (a) random-negative control
for d in ["hi","li","paysim"]:
    g=df[df.data==d]
    for m in ["det","ap"]:
        P=g.pivot_table(index="seed",columns="pol",values=m)
        for a,b in [("riskRN","risk"),("riskC","riskRN"),("riskC","risk")]:
            if a in P and b in P:
                x=P[[a,b]].dropna()
                if len(x)<2: continue
                out.append(["RN",d,m,a,b,len(x),x[a].mean(),x[b].mean(),100*(x[a].mean()/x[b].mean()-1),ttest_rel(x[a],x[b]).pvalue])
# (b) delay / miss grid: ratio riskC/risk
for d in ["hi","paysim"]:
    g=df[df.data==d]; P=g.pivot_table(index="seed",columns="pol",values="det")
    for s in ["default","D0","D1","D7","beta0.0","beta0.3","kappa0.25","kappa1.0","kappa2.0"]:
        a,b=("riskC","risk") if s=="default" else (f"riskC_{s}",f"risk_{s}")
        if a in P and b in P:
            x=P[[a,b]].dropna()
            if len(x)<2: continue
            out.append(["grid",d,"det",a,b,len(x),x[a].mean(),x[b].mean(),100*(x[a].mean()/x[b].mean()-1),ttest_rel(x[a],x[b]).pvalue])
W=pd.DataFrame(out,columns=["exp","data","metric","A","B","n","meanA","meanB","diff%","p_t"]).round(4)
W.to_csv("results/mech_report.csv",index=False); print(W.to_string())
