"""Grouped external-benchmark evaluation; no operational deployment."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score, roc_auc_score

def validate(df, features):
    required = {"grid", "scenario", "label", *features}
    if not required <= set(df):
        raise ValueError("Missing required columns")
    if not features or set(features) & {"grid", "scenario", "label", "step", "bus", "regime"}:
        raise ValueError("Invalid features")
    if df[["grid","scenario","label"]].isna().any().any():
        raise ValueError("Missing metadata")
    if set(df.label.unique()) != {0,1} or df.grid.nunique() < 2:
        raise ValueError("Need binary labels and multiple grids")
    if np.isinf(df[features].to_numpy(dtype=float)).any():
        raise ValueError("Infinite features")

def evaluate(df, features, seed=42):
    validate(df, features)
    rows=[]
    for grid in sorted(df.grid.unique()):
        train=df[df.grid != grid]
        test=df[df.grid == grid]
        if train.label.nunique()!=2 or test.label.nunique()!=2:
            raise ValueError("Each fold must contain both classes")
        groups=train[["grid","scenario"]].drop_duplicates().sample(frac=1,random_state=seed)
        n=max(1,len(groups)//4)
        if len(groups)<4:
            raise ValueError("Need at least four training scenarios")
        cal=train.merge(groups.iloc[:n],on=["grid","scenario"])
        fit=train.merge(groups.iloc[n:],on=["grid","scenario"])
        if fit.label.nunique()!=2 or cal.label.nunique()!=2:
            raise ValueError("Calibration and training require both classes")
        models={
            "logistic":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced",random_state=seed)),
            "boosting":make_pipeline(SimpleImputer(strategy="median"),HistGradientBoostingClassifier(random_state=seed)),
            "isolation":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),IsolationForest(random_state=seed,n_jobs=1))}
        if "robust_residual" in features:
            models["robust_hybrid"]=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced",random_state=seed))
            models["robust_ablation"]=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced",random_state=seed))
        for name,model in models.items():
            selected = [x for x in features if x!="robust_residual"] if name!="robust_hybrid" else features
            if name=="robust_ablation":
                selected=["voltage"]
            if not selected:
                selected=features
            if name=="isolation":
                model.fit(fit.loc[fit.label==0,selected])
                score=lambda x: -model.score_samples(x)
            else:
                model.fit(fit[selected],fit.label)
                score=lambda x: model.predict_proba(x)[:,1]
            threshold=float(np.quantile(score(cal.loc[cal.label==0,selected]),.95,method="higher"))
            scores=score(test[selected])
            pred=(scores>threshold).astype(int)
            for (scenario,regime),group in test.assign(score=scores,pred=pred,regime=test["regime"] if "regime" in test else "default").groupby(["scenario","regime"]):
                y=group.label
                p=group.pred
                rows.append(dict(grid=grid,scenario=scenario,regime=regime,seed=seed,model=name,n=len(y),positives=int(y.sum()),threshold=threshold,precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0),f1=f1_score(y,p,zero_division=0),fpr=float(p[y==0].mean()) if (y==0).any() else np.nan,ap=average_precision_score(y,group.score) if y.nunique()==2 else np.nan,auc=roc_auc_score(y,group.score) if y.nunique()==2 else np.nan))
    return pd.DataFrame(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--features",nargs="+",required=True)
    p.add_argument("--out",default="results/scenarios.csv")
    args=p.parse_args()
    df=pd.read_csv(args.csv)
    results=pd.concat([evaluate(df,args.features,s) for s in (11,23,42,71,97)],ignore_index=True)
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    results.to_csv(out,index=False)
if __name__=="__main__":
    main()
