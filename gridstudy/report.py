"""Scenario-cluster bootstrap, conditional on the evaluated grids."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    df=pd.read_csv("results/scenarios.csv")
    rng=np.random.default_rng(42)
    rows=[]
    for (grid,model,regime),g in df.groupby(["grid","model","regime"]):
        for metric in ["f1","ap","fpr","recall","precision","auc"]:
            a=g.groupby("scenario")[metric].mean().dropna().to_numpy()
            if not len(a):
                continue
            b=rng.choice(a,(2000,len(a)),replace=True).mean(axis=1)
            rows.append((grid,model,regime,metric,a.mean(),*np.quantile(b,[.025,.975]),len(a)))
    out=pd.DataFrame(rows,columns=["grid","model","regime","metric","mean","lower","upper","scenarios"])
    out.to_csv("results/summary.csv",index=False)
    f=out[out.metric=="f1"]
    f.pivot(index=["grid","regime"],columns="model",values="mean").plot.bar(rot=0)
    plt.ylabel("Scenario mean F1")
    plt.tight_layout()
    plt.savefig("results/f1.png",dpi=200)
if __name__=="__main__":
    main()
