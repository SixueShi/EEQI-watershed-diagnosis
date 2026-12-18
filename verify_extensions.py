"""Independent numerical checks of archived Appendix E results (no retraining)."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
E=ROOT/'extensions/distance_decay'
def near(a,b,tol=1e-7):np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def main():
    e1=E/'E1/results';e2=E/'E2/results'
    read=lambda f:pd.read_csv(f)
    matrix=read(ROOT/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv').set_index('HydroID')
    ids=set(matrix.index);nh=set(matrix.index[~matrix.structural_upstream_NA])
    assert len(ids)==187 and len(nh)==90
    boot=read(e1/'04b_module_H_bootstrap_draws.csv.gz')
    assert len(boot)==7000 and boot.fit_success.all() and boot.groupby('module').size().eq(1000).all()
    assert read(e1/'05_common_H_summary.csv').identifiable_modules.tolist()==[0]
    pred=read(e1/'13_all_grid_weight_OOF_predictions.csv')
    shap=read(e1/'14_all_grid_weight_SHAP_by_HydroID.csv')
    grid=read(e1/'08_H_predictive_profile.csv');gshap=read(e1/'09_H_SHAP_profile.csv');weights=read(e1/'10_weight_function_sensitivity.csv')
    assert len(pred)==7830 and len(shap)==5423 and len(grid)==25 and len(weights)==4
    assert not pred.duplicated(['run_id','model','HydroID']).any() and not shap.duplicated(['run_id','HydroID']).any()
    assert set(pred.run_id)==set(shap.run_id)
    for run,g in pred.groupby('run_id'):
        j=int(run.split('_')[-1])-1
        assert run.startswith(('grid_','weight_'))
        ref=grid.iloc[j] if run.startswith('grid_') else weights.iloc[j]
        assert set(g.model)=={'U','LU','LNU'}
        for model,z in g.groupby('model'):
            assert len(z)==90 and set(z.HydroID)==nh
            near(z.y_true,matrix.loc[z.HydroID,'EEQI_min_max'],1e-12)
            assert np.array_equal(z.fold,matrix.loc[z.HydroID,'fold_id'])
            r2=1-((z.y_true-z.y_pred)**2).sum()/((z.y_true-z.y_true.mean())**2).sum()
            near(r2,ref[{'U':'U_only_R2','LU':'LU_R2','LNU':'LNU_R2'}[model]],1e-12)
        z=shap[shap.run_id.eq(run)]
        assert len(z)==187 and set(z.HydroID)==ids and set(z.loc[~z.is_headwater,'HydroID'])==nh
        cols=['local_abs_shap','neighborhood_abs_shap','upstream_abs_shap']
        a=z[cols].mean().to_numpy();assert a[0]>a[1]>a[2]
        near(z.cross_boundary_abs_shap,z.neighborhood_abs_shap+z.upstream_abs_shap)
        valid=z[~z.is_headwater]
        sr=gshap.iloc[j] if run.startswith('grid_') else weights.iloc[j]
        near(valid.upstream_share_cross_boundary.median(),sr.median_nonheadwater_upstream_share_cross_boundary)
        near(valid.upstream_abs_shap.median(),sr.median_nonheadwater_upstream_abs_shap)
        if run.startswith('grid_'):
            near(a,sr[['mean_'+c for c in cols]].to_numpy(dtype=float))
    s=read(e2/'08_SHAP_sensitivity_by_HydroID.csv');table=read(ROOT/'tables/Table_S10.csv')
    assert len(s)==748 and len(table)==4 and not s.duplicated(['scenario','HydroID']).any()
    for t in table.itertuples(index=False):
        z=s[s.scenario.eq(t.scenario)];assert len(z)==187 and set(z.HydroID)==ids and set(z.loc[~z.is_headwater,'HydroID'])==nh
        a=z[cols].mean().to_numpy()
        near(a,[t.mean_local_abs_shap,t.mean_neighborhood_abs_shap,t.mean_upstream_abs_shap],1e-12)
        near(z.loc[~z.is_headwater,'upstream_share_cross_boundary'].median()*100,t.median_nonheadwater_upstream_share_percent,1e-10)
    print('PASS Appendix E frozen results: 7,000 bootstrap draws; 29 scenarios; 7,830 OOF; 5,423 SHAP rows; 4 complete Table S10 rows.')
if __name__=='__main__':main()
