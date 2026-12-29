"""Reproducible AC power-flow voltage sensor benchmark."""
from pathlib import Path
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

def generate():
    rows=[]
    for k,(name,factory) in enumerate([("ieee33",pn.case33bw),("cigre_mv",pn.create_cigre_network_mv),("cigre_lv",pn.create_cigre_network_lv)]):
        net=factory()
        base=net.load[["p_mw","q_mvar"]].copy()
        rng=np.random.default_rng(2026+k)
        for scenario in range(24):
            for step in range(40):
                net.load[["p_mw","q_mvar"]]=base*rng.uniform(.75,1.15,len(base))[:,None]
                pp.runpp(net,init="auto")
                v=net.res_bus.vm_pu.to_numpy()
                if not net.converged or not np.isfinite(v).all():
                    raise RuntimeError("Invalid power flow")
                for regime in ("sparse","dense"):
                    labels=rng.random(len(v))<(.1 if regime=="sparse" else .3)
                    observed=v+rng.normal(0,.001,len(v))+labels*rng.choice([-1,1],len(v))*rng.uniform(.005,.03,len(v))
                    for i,value in enumerate(observed):
                        peers=np.delete(observed,i)
                        med=np.median(peers)
                        mad=np.median(np.abs(peers-med))
                        rows.append((name,scenario,step,i,regime,int(labels[i]),value,value-med,med,abs(value-med)/max(mad,.001)))
    return pd.DataFrame(rows,columns=["grid","scenario","step","bus","regime","label","voltage","peer_residual","peer_median","robust_residual"])

if __name__=="__main__":
    Path("data").mkdir(exist_ok=True)
    generate().to_csv("data/benchmark.csv",index=False)
