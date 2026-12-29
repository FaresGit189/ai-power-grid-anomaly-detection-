"""Generate benchmark measurements using pandapower's packaged IEEE feeders."""
from pathlib import Path
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.networks as pn

def generate():
    rows=[]
    for name,factory in [("ieee33",pn.case33bw),("ieee14",pn.case14)]:
        net=factory()
        base=net.load[["p_mw","q_mvar"]].copy()
        rng=np.random.default_rng(2026)
        for scenario in range(24):
            for step in range(40):
                scale=rng.uniform(.75,1.15)
                net.load[["p_mw","q_mvar"]]=base*scale
                pp.runpp(net,init="auto")
                if not net.converged:
                    raise RuntimeError("Power flow did not converge")
                v=net.res_bus.vm_pu.to_numpy()
                for i,value in enumerate(v):
                    label=int(rng.random()<.1)
                    observed=value+rng.normal(0,.001)
                    if label:
                        observed+=rng.choice([-1,1])*rng.uniform(.005,.03)
                    peers=np.delete(v,i)
                    rows.append((name,scenario,label,observed,observed-np.median(peers),np.median(peers)))
    return pd.DataFrame(rows,columns=["grid","scenario","label","voltage","peer_residual","peer_median"])

if __name__=="__main__":
    Path("data").mkdir(exist_ok=True)
    generate().to_csv("data/benchmark.csv",index=False)
