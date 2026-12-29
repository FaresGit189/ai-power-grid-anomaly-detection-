"""Cross-feeder voltage measurement detection and normal-only threshold adaptation."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ORIGINAL = ('ieee33', 'cigre_mv', 'cigre_lv')
EXTERNAL = ('rural_lv', 'oberrhein_mv')
REGIMES = (0., .01, .05, .10, .30)
BUDGETS = (1, 4, 16, 48)
ALPHAS = (.01, .05)
STEPS = 8
ROLES = {'fit': range(12), 'source_cal': range(12,18),
         'target_cal': range(18,24), 'test': range(24,36)}
FEATURES = {
    'voltage': ['voltage'],
    'global': ['voltage','global_residual','global_median'],
    'robust': ['voltage','global_residual','global_median','global_mad_score'],
    'local': ['voltage','global_residual','global_median','global_mad_score',
              'local_residual','local_median','local_mad_score'],
}


def context(values, peers):
    """Leave-one-out observed peer features; no labels or true voltages."""
    med = np.median(peers)
    residual = values - med
    return residual, med, abs(residual) / max(np.median(abs(peers-med)), .001)


def generate():
    import pandapower as pp
    import pandapower.networks as pn
    import pandapower.topology as pt
    factories = dict(ieee33=pn.case33bw, cigre_mv=pn.create_cigre_network_mv,
                     cigre_lv=pn.create_cigre_network_lv,
                     rural_lv=lambda: pn.create_synthetic_voltage_control_lv_network('rural_1'),
                     oberrhein_mv=pn.mv_oberrhein)
    rows = []
    for i, (grid, factory) in enumerate(factories.items()):
        net = factory()
        graph = pt.create_nxgraph(net, respect_switches=True)
        base = net.load[['p_mw','q_mvar']].copy()
        generation = net.sgen[['p_mw','q_mvar']].copy()
        slack = net.ext_grid.vm_pu.copy()
        pp.runpp(net, init='auto', numba=False)
        buses = net.res_bus.index[np.isfinite(net.res_bus.vm_pu)].tolist()
        if len(buses) < 2:
            raise RuntimeError(f'{grid}: insufficient energized buses')
        peers = [np.array([j for j,b in enumerate(buses) if b != bus and graph.has_edge(bus,b)], dtype=int) for bus in buses]
        other = [np.delete(np.arange(len(buses)), j) for j in range(len(buses))]
        rng = np.random.default_rng(9100+i)
        for role, scenarios in ROLES.items():
            for scenario in scenarios:
                condition = 'shifted' if role == 'test' and scenario >= 30 else 'nominal'
                for step in range(STEPS):
                    shifted = condition == 'shifted'
                    # Correlated system-wide load change plus local diversity; bounded
                    # normal operating variation, not an injected measurement error.
                    factor = rng.uniform(.65,1.10) if shifted else rng.uniform(.85,1.05)
                    net.load[['p_mw','q_mvar']] = base * (factor*rng.uniform(.9,1.1,len(base)))[:,None]
                    net.sgen[['p_mw','q_mvar']] = generation * rng.uniform(.5,1.0) if shifted else generation
                    net.ext_grid.vm_pu = slack + (rng.uniform(-.015,.015) if shifted else 0.)
                    pp.runpp(net, init='auto', numba=False)
                    v = net.res_bus.loc[buses,'vm_pu'].to_numpy()
                    if not net.converged or not np.isfinite(v).all():
                        raise RuntimeError(f'Invalid power flow: {grid}/{scenario}/{step}')
                    noise = rng.normal(0,.001,len(v))
                    u = rng.random(len(v))
                    error = rng.choice([-1.,1.],len(v))*rng.uniform(.005,.03,len(v))
                    regimes = REGIMES if role == 'test' else ((0.,.10,.30) if role == 'fit' else (0.,))
                    for regime in regimes:
                        labels = u < regime
                        obs = v + noise + labels*error
                        for j, bus in enumerate(buses):
                            g = context(obs[j],obs[other[j]])
                            local = context(obs[j],obs[peers[j]]) if len(peers[j]) else g
                            rows.append((grid,role,scenario,step,condition,regime,bus,int(labels[j]),obs[j],*g,*local))
        print(f'Generated {grid}: {len(buses)} energized buses',flush=True)
    return pd.DataFrame(rows,columns=['grid','role','scenario','step','condition','regime','bus','label','voltage','global_residual','global_median','global_mad_score','local_residual','local_median','local_mad_score'])


def select_snapshots(frame, budget, seed):
    """Sample complete operating points, independent of test data and scores."""
    keys = ['grid','scenario','step']
    pool = frame[keys].drop_duplicates().sort_values(keys)
    if len(pool) < budget:
        raise ValueError('Insufficient calibration/training snapshots')
    chosen = pool.sample(n=budget,random_state=seed)
    return frame.merge(chosen,on=keys,validate='many_to_one')


def matched_pool(df, grids, role, budget, seed):
    if budget % len(grids):
        raise ValueError('Budget must divide evenly across source grids')
    return pd.concat([select_snapshots(df[(df.grid==g)&(df.role==role)],budget//len(grids),seed) for g in grids],ignore_index=True)


def threshold(scores, alpha):
    scores = np.asarray(scores)
    if not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError('Invalid calibration scores or alarm budget')
    return float(np.quantile(scores,1-alpha,method='higher'))


def metrics(y, score, cut):
    y = np.asarray(y); score = np.asarray(score); pred = score > cut
    normal = y == 0; fault = y == 1
    fp = int(pred[normal].sum()); tp = int(pred[fault].sum())
    n0 = int(normal.sum()); n1 = int(fault.sum())
    return dict(n_normal=n0,n_anomaly=n1,fp=fp,tp=tp,
                fpr=fp/n0 if n0 else np.nan,recall=tp/n1 if n1 else np.nan,
                precision=tp/(tp+fp) if tp+fp else np.nan,
                ap=average_precision_score(y,score) if n0 and n1 else np.nan,
                auc=roc_auc_score(y,score) if n0 and n1 else np.nan)


def detectors(fit, seed):
    # Direct robust scores are unsupervised comparators; matched logistic
    # configurations isolate feature effects. Local model has topology access.
    for name, features in FEATURES.items():
        model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed))
        model.fit(fit[features],fit.label)
        yield 'lr_'+name, lambda frame,m=model,f=features: m.predict_proba(frame[f])[:,1]
    model = HistGradientBoostingClassifier(max_iter=100,random_state=seed)
    model.fit(fit[FEATURES['global']],fit.label)
    yield 'boost_global', lambda frame: model.predict_proba(frame[FEATURES['global']])[:,1]
    for name in ('global_mad_score','local_mad_score'):
        yield name, lambda frame,f=name: frame[f].to_numpy()


def evaluate(df, seeds=(11,23,42)):
    rows=[]
    for target in ORIGINAL+EXTERNAL:
        test = df[(df.grid==target)&(df.role=='test')].copy()
        commissioning = df[(df.grid==target)&(df.role=='target_cal')].copy()
        assert set(commissioning.label)=={0}
        for mode, sources in [('within',(target,)),('transfer',tuple(g for g in ORIGINAL if g!=target))]:
            for seed in seeds:
                fit=matched_pool(df,sources,'fit',96,seed)
                cal=matched_pool(df,sources,'source_cal',48,seed)
                assert set(cal.label)=={0}
                assert not set(zip(fit.grid,fit.scenario)) & set(zip(test.grid,test.scenario))
                assert not set(zip(cal.grid,cal.scenario)) & set(zip(test.grid,test.scenario))
                if mode=='transfer':
                    assert target not in set(fit.grid) | set(cal.grid)
                # Nested commissioning budgets, independent of the test set.
                key=['grid','scenario','step']
                order=commissioning[key].drop_duplicates().sort_values(key).sample(frac=1,random_state=seed)
                target_sets={b:commissioning.merge(order.iloc[:b],on=key,validate='many_to_one') for b in BUDGETS}
                for model, score in detectors(fit,seed):
                    source_scores=score(cal)
                    target_scores={b:score(f) for b,f in target_sets.items()} if mode=='transfer' else {}
                    cuts={(alpha,b):(threshold(cs,alpha),len(cs)) for alpha in ALPHAS for b,cs in {0:source_scores,**target_scores}.items()}
                    scored=test.assign(score=score(test))
                    # Compute ranking once per test scenario/regime. Thresholds never
                    # change ranking, and test truth is used only for evaluation.
                    for (scenario,condition,regime), group in scored.groupby(['scenario','condition','regime']):
                        y=group.label.to_numpy(); s=group.score.to_numpy()
                        rank=metrics(y,s,np.inf)
                        for alpha in ALPHAS:
                            for b in (0,*target_scores):
                                cut,n_calibration=cuts[alpha,b]
                                normal=y==0; pos=y==1; pred=s>cut
                                fp=int(pred[normal].sum()); tp=int(pred[pos].sum())
                                n0=rank['n_normal']; n1=rank['n_anomaly']
                                rows.append(dict(grid=target,mode=mode,seed=seed,model=model,scenario=scenario,condition=condition,regime=regime,alpha=alpha,budget=b,n_calibration=n_calibration,threshold=cut,n_normal=n0,n_anomaly=n1,fp=fp,tp=tp,fpr=fp/n0 if n0 else np.nan,recall=tp/n1 if n1 else np.nan,precision=tp/(tp+fp) if tp+fp else np.nan,ap=rank['ap'],auc=rank['auc']))
                print(f'Evaluated {target} / {mode} / {seed}',flush=True)
    return pd.DataFrame(rows)


def summarize(results, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys=['grid','mode','model','condition','regime','alpha','budget']
    metrics_cols=['fpr','recall','precision','ap','auc']
    rng=np.random.default_rng(614)
    rows=[]
    for k,g in results.groupby(keys):
        # Average repetitions within each scenario before resampling clusters.
        a=g.groupby('scenario')[metrics_cols].mean()
        draw=rng.integers(0,len(a),(1000,len(a)))
        for metric in metrics_cols:
            x=a[metric].dropna().to_numpy()
            if len(x)==0: continue
            boot=x[draw].mean(axis=1) if len(x)==len(a) else x[rng.integers(0,len(x),(1000,len(x)))].mean(axis=1)
            rows.append(dict(zip(keys,k),metric=metric,mean=x.mean(),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975),scenarios=len(x)))
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'summary.csv',index=False)
    # Paired contrasts on identical test scenarios and seeds: no comparisons of
    # AP across different prevalence regimes, and no pooling across feeders.
    join=['grid','model','condition','regime','alpha','seed','scenario']
    source=results[(results['mode']=='transfer')&(results.budget==0)]
    within=results[(results['mode']=='within')&(results.budget==0)]
    paired=source.merge(within,on=join,suffixes=('_transfer','_within'),validate='one_to_one')
    for metric in ('ap','auc','fpr','recall'):
        paired[metric+'_delta']=paired[metric+'_transfer']-paired[metric+'_within']
    paired[join+[m+'_delta' for m in ('ap','auc','fpr','recall')]].to_csv(out/'transfer_contrasts.csv',index=False)
    adapted=results[(results['mode']=='transfer')&(results.budget>0)].merge(source,on=join,suffixes=('_adapted','_source'),validate='many_to_one')
    for metric in ('fpr','recall'):
        adapted[metric+'_delta']=adapted[metric+'_adapted']-adapted[metric+'_source']
    adapted['alarm_error_delta']=abs(adapted.fpr_adapted-adapted.alpha)-abs(adapted.fpr_source-adapted.alpha)
    adapted[join+['budget_adapted','fpr_delta','recall_delta','alarm_error_delta']].to_csv(out/'calibration_contrasts.csv',index=False)
    # Feature comparisons use identical test rows and fitted classifier family.
    feature_keys=['grid','mode','condition','regime','alpha','budget','seed','scenario']
    feature_parts=[]
    for base,added in [('lr_global','lr_robust'),('lr_robust','lr_local')]:
        left=results[results.model==added]; right=results[results.model==base]
        contrast=left.merge(right,on=feature_keys,suffixes=('_added','_base'),validate='one_to_one')
        contrast['comparison']=added+' minus '+base
        for metric in ('ap','auc','fpr','recall'):
            contrast[metric+'_delta']=contrast[metric+'_added']-contrast[metric+'_base']
        feature_parts.append(contrast[feature_keys+['comparison']+[m+'_delta' for m in ('ap','auc','fpr','recall')]])
    pd.concat(feature_parts,ignore_index=True).to_csv(out/'feature_contrasts.csv',index=False)
    # Prespecified primary illustration; full table contains all conditions/models.
    fig,ax=plt.subplots(figsize=(9,5))
    s=summary[(summary['mode']=='transfer')&(summary.model=='boost_global')&(summary.condition=='nominal')&(summary.regime==.10)&(summary.alpha==.05)&(summary.metric=='fpr')]
    for grid,g in s.groupby('grid'):
        g=g.sort_values('budget'); ax.plot(g.budget,g['mean'],marker='o',label=grid)
    ax.axhline(.05,color='black',linestyle='--',label='nominal budget')
    ax.set(xlabel='Verified normal target snapshots (0 = source-only)',ylabel='Scenario mean false-positive rate',xticks=[0,1,4,16,48]);ax.legend();fig.tight_layout();fig.savefig(out/'calibration.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/transfer');p.add_argument('--data',help='Reuse a generated transfer benchmark CSV');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(a.data) if a.data else generate()
    data.to_csv(out/'benchmark.csv',index=False)
    results=evaluate(data);results.to_csv(out/'scenarios.csv',index=False)
    summarize(results,out)
    (out/'protocol.json').write_text(json.dumps(dict(original=ORIGINAL,external=EXTERNAL,regimes=REGIMES,budgets=BUDGETS,alphas=ALPHAS,seeds=[11,23,42],roles={k:list(v) for k,v in ROLES.items()},steps=STEPS),indent=2)+'\n')

if __name__=='__main__': main()
