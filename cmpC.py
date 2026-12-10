import json, glob, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon
def load(tag):
    R=[]
    for f in glob.glob(f"results/{tag}/*.json"):
        r=json.load(open(f)); L=pd.DataFrame(r["log"]); nm=re.sub(r"_s\d+\.json","",f.split("/")[-1]); d,p=nm.split("_",1)
        R.append(dict(data=d,pol=p,seed=r["seed"],det=L.n_det.iloc[-1],ap=r["ckpt"][-1][2] if r["ckpt"] else np.nan,aucr=float((L.n_det/L.appeared).mean())))
    return pd.DataFrame(R)
df=pd.concat([load("main"),load("mainC")])
pv=df[df.data=="paysim"]; 
if "riskC" in set(pv.pol):  # PaySim: dev chose eps=0, lam=0 -> paxC is identical to riskC by construction
    x=pv[pv.pol=="riskC"].copy(); x["pol"]="paxC"; df=pd.concat([df,x])
df.to_csv("results/mainC_runs.csv",index=False)
out=[]
for d,g in df.groupby("data"):
    for m in ["det","ap","aucr"]:
        P=g.pivot(index="seed",columns="pol",values=m)
        for a,b in [("paxC","riskC"),("paxC","risk"),("riskC","risk"),("paxC","paxOwn")]:
            if a in P and b in P:
                x=P[[a,b]].dropna(); p=wilcoxon(x[a],x[b]).pvalue if (x[a]!=x[b]).any() else 1.0
                out.append([d,m,a,b,round(x[a].mean(),4),round(x[b].mean(),4),round(100*(x[a].mean()/x[b].mean()-1),1),int((x[a]>x[b]).sum()),len(x),round(p,4)])
W=pd.DataFrame(out,columns=["data","metric","A","B","meanA","meanB","diff%","A>B","n","p"])
W.to_csv("results/mainC_compare.csv",index=False); print(W.to_string())
