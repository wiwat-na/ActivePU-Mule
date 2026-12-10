import json, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                     "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
OUT="figures/"
DS = [("paysim", "PaySim"), ("hi", "AMLworld HI-Small"), ("li", "AMLworld LI-Small"), ("elliptic", "Elliptic")]
S = [("riskC","mainC","#257de0","-","Cleared as negatives"),("riskRN","mech","#9c9c9c","-.","Random extra negatives (5 seeds)"),("risk","main","#f47230","--","Standard PU (cleared stay unlabeled)")]
fig, axs = plt.subplots(1, 4, figsize=(12, 3.1))
for ax,(d,title) in zip(axs,DS):
    for p,tag,c,ls,lab in S:
        F=glob.glob(f"results/{tag}/{d}_{p}_s*.json")
        if not F: continue
        C=np.array([pd.DataFrame(json.load(open(f))["log"]).n_det.values for f in F]); t=np.arange(1,C.shape[1]+1)
        lo,hi=np.percentile(C,[10,90],axis=0); ax.fill_between(t,lo,hi,color=c,alpha=0.15,lw=0)
        ax.plot(t,C.mean(0),color=c,lw=2,ls=ls,label=lab)
    ax.set_title(title,fontsize=10,loc="left"); ax.set_xlabel("Test round"); ax.grid(axis="y",color="#e6e6e6",lw=0.8)
axs[0].set_ylabel("Mules detected (cumulative)")
h,l=axs[1].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=8.5)
fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig(OUT+"fig1_learner_effect.png",dpi=200)
# Fig 2: gain from cleared negatives vs delay / miss rate / budget
W=pd.read_csv("results/mech_report.csv"); W=W[W.exp=="grid"]
def key(a): return "default" if a=="riskC" else a.split("_",1)[1]
W["s"]=W.A.map(key); W["ratio"]=W.meanA/W.meanB
panels=[("Delay scale D (rounds; 0 = next-round feedback)",[("D0",0),("D1",1),("default",3),("D7",7)]),
        ("Analyst miss rate β",[("beta0.0",0),("default",0.1),("beta0.3",0.3)]),
        ("Budget ratio κ",[("kappa0.25",0.25),("default",0.5),("kappa1.0",1),("kappa2.0",2)])]
DC={"paysim":("#257de0","o","PaySim"),"hi":("#f47230","s","AMLworld HI-Small")}
fig,axs=plt.subplots(1,3,figsize=(10,3.0),sharey=True)
for ax,(xl,pts) in zip(axs,panels):
    for d,(c,m,lab) in DC.items():
        g=W[W.data==d].set_index("s"); xs=[x for k,x in pts if k in g.index]; ys=[g.loc[k,"ratio"] for k,x in pts if k in g.index]
        if xs: ax.plot(xs,ys,color=c,marker=m,ms=7,lw=2,mec="white",mew=1.2,label=lab)
    ax.axhline(1,color="#9c9c9c",lw=1,ls=":"); ax.set_xlabel(xl); ax.grid(axis="y",color="#e6e6e6",lw=0.8)
    if "κ" in xl: ax.set_xscale("log",base=2); ax.set_xticks([0.25,0.5,1,2]); ax.set_xticklabels(["0.25","0.5","1","2"])
axs[0].set_ylabel("Detections, cleared ÷ standard PU"); axs[0].set_ylim(0.8,2.2)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8.5)
fig.tight_layout(rect=(0,0.09,1,1)); fig.savefig(OUT+"fig2_mechanism_sensitivity.png",dpi=200)
print("ok")
