"""Rebuild Fig. S2 PCA coordinates and retained variance from frozen Stage-1 z-scores."""
from pathlib import Path
import argparse,numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
def prepare(out):
    out=out.resolve()
    if ROOT==out or ROOT in out.parents or out.exists():raise ValueError("New external output required")
    out.mkdir(parents=True)
    ref=pd.read_csv(ROOT/'data/03_AUTHORITY_CONTRACTS/PCA_frozen_orientation_reference.csv')
    base=ROOT/'results/03_STAGE1_MODULES'
    paths={'landscape':'landscape/landscape_minmax_direction_zscore.csv','ecology':'ecology/ecology_zscore.csv','social_economy':'social_economy/social_economy_zscore.csv','environment':'environment/environment_zscore.csv'}
    ans=[]
    for module,path in paths.items():
        r=ref[ref.stage.eq(module)];cols=sorted(set(r.indicator))
        data=pd.read_csv(base/path);x=data[cols].to_numpy()
        X=x-x.mean(axis=0)
        U,S,Vt=np.linalg.svd(X,full_matrices=False);rot=Vt.T
        variance=S**2/(S**2).sum();k=int(np.searchsorted(variance.cumsum(),.80)+1)
        assert k==r.PC.max()
        for j in range(k):
            target=r[r.PC.eq(j+1)].set_index('indicator').loc[cols].reference_loading.to_numpy()
            dot=rot[:,j]@target
            assert abs(dot)>0.999999
            rot[:,j]*=np.sign(dot)
        scores=X@rot
        v=pd.DataFrame({'PC':np.arange(1,len(S)+1),'variance_fraction':variance,'cumulative_fraction':variance.cumsum()})
        v.to_csv(out/(module+'_variance.csv'),index=False)
        pd.DataFrame(rot[:,:k],index=cols,columns=[f'PC{i+1}' for i in range(k)]).rename_axis('indicator').to_csv(out/(module+'_loadings.csv'))
        keys=['HydroID','Level'] if module=='landscape' else ['HydroID','subbasin']
        data[keys].assign(PC1=scores[:,0],PC2=scores[:,1]).to_csv(out/(module+'_PC1_PC2_scores.csv'),index=False)
        ans.append(dict(module=module,n=len(data),retained=k,PC1_percent=100*variance[0],PC2_percent=100*variance[1],cumulative_retained_percent=100*variance[:k].sum()))
    pd.DataFrame(ans).to_csv(out/'Stage1_retention_summary.csv',index=False)
    print("PASS Stage-1 PCA score/variance reconstruction; no final Fig S2 layout generated.")
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);prepare(ap.parse_args().out)
