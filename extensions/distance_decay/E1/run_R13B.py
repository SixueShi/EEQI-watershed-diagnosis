"""R13B: run H-SCALE-01 using the archived reference inputs.
Retained scientific functions; portable input bindings and QA added.
No main analysis artifacts are written or replaced.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, platform, sys, traceback, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[2]
I, Q, REF, ORIG = (ROOT / s for s in ('inputs','qa','reference','original'))
EXPECTED_MATRIX = '66fe4c78e8ca13673742e71a2ec7dbab74ba0cc97e95c1fcd8f9ef32d2d7b17f'
EXPECTED_SRC = '0d29a13b2ab52a69a78f3813d0612f6e5eef51cbd9d17a109c7a17d62be3256a'
EXPECTED_UP = 'dbf07353ec168fa7c3a8dece640ac24bf184e551c6e3b6a5ecf552d94949d05f'
L = ['Pat_ESS','Pat_LSS','Pat_PSS','Pat_LanS','Pro_SES','Pro_EcoS','Pro_EnvS']
N = [x+'_lag_Q' for x in L]
Y = 'EEQI_min_max'

def require(ok, message):
    if not ok:
        raise ValueError(message)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(o,p): Path(p).write_text(json.dumps(o, ensure_ascii=False, indent=2, allow_nan=False),encoding='utf-8')
def read(p): return pd.read_csv(p)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def integrity():
    m=read(ROOT/'MANIFEST.csv')
    for r in m.itertuples(index=False):
        p=PACKAGE/r.path
        require(p.is_file() and p.stat().st_size==r.bytes and sha(p)==r.sha256,'Manifest mismatch '+r.path)
    require(sha(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv')==EXPECTED_MATRIX,'final matrix mismatch')
    require(sha(ORIG/'00_run_H_scale_identification.py')==EXPECTED_SRC,'H source mismatch')
    require(sha(ORIG/'01_run_cumulative_upstream_analysis.py')==EXPECTED_UP,'upstream source mismatch')
    print('PASS manifest',len(m),'files',flush=True)
    return len(m)
def inputs():
    d=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv')
    p=read(PACKAGE/'extensions/distance_decay/shared/ancestor_pairs_distance.csv')
    e=read(I/'01_derived_187_network_edges.csv')
    f=read(PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_Spatial_block_fold_assignment.csv')
    require(len(d)==187 and d.HydroID.is_unique and d.HydroID.is_monotonic_increasing,'formal 187 IDs')
    require(np.isfinite(d[[Y,*L,*N]]).all().all(),'finite focal and neighborhood input')
    ids=set(d.HydroID); nh=set(p.focal_HydroID)
    require(len(p)==1895 and len(nh)==90 and not p.duplicated(['focal_HydroID','upstream_HydroID']).any(),'ancestor pairs')
    require(set(p.focal_HydroID)|set(p.upstream_HydroID)<=ids,'pair IDs')
    require(np.isfinite(p[['incremental_area_km2','hydrologic_distance_km']]).all().all() and (p[['incremental_area_km2','hydrologic_distance_km']]>0).all().all(),'positive finite areas/distances')
    require(len(e)==182 and set(zip(e.source_hydroid,e.target_hydroid))==set(zip(p.loc[p.direct_upstream,'upstream_HydroID'],p.loc[p.direct_upstream,'focal_HydroID'])),'direct pairs agree with graph')
    require((~d.HydroID.isin(nh)).equals(d.structural_upstream_NA),'headwater contract')
    require(len(f)==187 and f.HydroID.is_unique and f.set_index('HydroID').loc[d.HydroID,'fold_id'].tolist()==d.fold_id.tolist(),'fold matrix mismatch')
    require(f.block_size_m.eq(30000).all() and f.kfold.eq(5).all() and f.seed.eq(123).all() and f.block_iterations.eq(200).all(),'frozen folds')
    require(set(d.loc[d.HydroID.isin(nh),'fold_id'])==set(range(1,6)),'90 folds')
    # Independent topology closure without external packages.
    parents={i:set(e.loc[e.target_hydroid.eq(i),'source_hydroid']) for i in ids}
    def ancestors(i, path):
        require(i not in path,'cycle')
        result=set(parents[i])
        for j in parents[i]:result.update(ancestors(j,path|{i}))
        return result
    expected={(i,j) for i in ids for j in ancestors(i,set())}
    require(expected==set(zip(p.focal_HydroID,p.upstream_HydroID)),'transitive closure mismatch')
    g=np.geomspace(*p.hydrologic_distance_km.quantile([.1,.9]),25)
    require(np.allclose(g,read(PACKAGE/'extensions/distance_decay/E1/results/07_H_candidate_grid.csv').H_km,atol=1e-10,rtol=0),'H grid geometry mismatch')
    # Validate U1 via direct independent area aggregation.
    score=d.set_index('HydroID')[L]
    u=[]
    for i in d.HydroID:
        pairs=p[p.focal_HydroID.eq(i)]
        u.append(np.average(score.loc[pairs.upstream_HydroID].to_numpy(),axis=0,weights=pairs.incremental_area_km2) if len(pairs) else np.full(7,np.nan))
    a=np.array(u); b=d[[x+'_lag_U1' for x in L]].to_numpy()
    require(np.array_equal(np.isnan(a),np.isnan(b)),'U1 structural NA')
    err=float(np.nanmax(np.abs(a-b)))
    require(err<1e-12,'U1 aggregation differs')
    print('PASS input QA: 187/90/97; 1895 pairs; U1 max difference',err,flush=True)
    return d,p,e,f,nh,err

def compare_oof(actual, reference):
    reference=reference.rename(columns={'fold_id':'fold'})
    d=actual.merge(reference,on=['model','HydroID','fold'],suffixes=('_new','_ref'),validate='one_to_one')
    require(len(d)==len(actual)==len(reference),'R10B OOF membership mismatch')
    require(np.max(np.abs(d.y_true_new-d.y_true_ref))<1e-12,'R10B OOF target mismatch')
    return float(np.max(np.abs(d.y_pred_new-d.y_pred_ref)))

def run(out,line):
    import xgboost as xgb
    import networkx as nx
    import matplotlib
    runtime=dict(python=sys.version.split()[0],platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,xgboost=xgb.__version__,networkx=nx.__version__,matplotlib=matplotlib.__version__)
    print('Runtime',json.dumps(runtime),flush=True)
    require(all(runtime[k]==v for k,v in dict(python='3.13.5',numpy='2.1.3',pandas='2.2.3',scipy='1.15.3',xgboost='3.3.0').items()),'Use R10B validated environment; do not silently upgrade.')
    require(line.is_file(),'Required retained DrainID remap evidence not found')
    d,p,e,f,nh,u1err=inputs()
    h=load('historical_h_scale',ORIG/'00_run_H_scale_identification.py')
    u=load('historical_upstream',ORIG/'01_run_cumulative_upstream_analysis.py')
    # Bind only locations and current-data inputs; unchanged original fit/selection functions.
    h.OUT=out;h.UPSTREAM=I;h.UPSTREAM_SCRIPT=ORIG/'01_run_cumulative_upstream_analysis.py'
    h.FORMAL_DATA=PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv';h.FOLDS=PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_Spatial_block_fold_assignment.csv'
    h.PAIRS_FILE=PACKAGE/'extensions/distance_decay/shared/ancestor_pairs_distance.csv';h.EDGES_FILE=I/'01_derived_187_network_edges.csv'
    h.DISTANCE_QA_FILE=I/'03_hydrologic_distance_QA.csv';h.AREA_QA_FILE=I/'04_incremental_area_QA.csv'
    h.LINE_EXPORT=line;h.UPSTREAM_MANIFEST=I/'analysis_manifest.json'
    h.UPSTREAM_PERF=out/'00_same_run_baseline_performance.csv'
    u.FORMAL_DATA=h.FORMAL_DATA;u.FOLDS=h.FOLDS;u.PARAMETERS=PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_XGBoost_parameter_settings_final.csv';u.CV_RESULTS=PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_SpatialCV_results.csv'
    h.load_upstream_module=lambda:u
    require(u.LOCAL==L and u.NEIGHBOR==N and h.MODEL_MODULES==L,'historical feature order')
    params,rounds,final_rounds,_=u.model_contract()
    require(rounds=={1:327,2:349,3:367,4:404,5:352} and final_rounds==360,'rounds mismatch')
    prior=read(PACKAGE/'extensions/distance_decay/E2/results/03_nonheadwater_performance.csv')
    oldpred=read(PACKAGE/'extensions/distance_decay/E2/results/04_nonheadwater_OOF_predictions.csv')
    # Direct original gate, including the two original remap rows.
    qa,g=h.run_input_qa(d.copy(),p.copy(),e.copy())
    require(qa.status.eq('PASS').all(),'original H-SCALE input QA failed')
    # Recompute base within this run; NEVER take old August / frozen Linux base.
    nonhead=d[d.HydroID.isin(nh)].copy().sort_values('HydroID')
    configs=[('predictor_set_comparison',name,features) for name,features in [('L',L),('N',N),('LN',L+N)]]
    perf,pred=u.fit_model_grid(nonhead,nonhead.fold_id,configs,rounds,params)
    base_diff=compare_oof(pred,oldpred[oldpred.model.isin(['L','N','LN'])])
    perf.to_csv(h.UPSTREAM_PERF,index=False)
    pred.to_csv(out/'00_same_run_baseline_OOF.csv',index=False)
    print('PASS baseline; max prediction difference vs R10B',base_diff,flush=True)
    # Record predictions and TreeSHAP additivity without altering historical fitting.
    original_grid=u.fit_model_grid
    original_shap=u.fit_full_shap
    original_train=u.train_booster
    all_pred=[];all_shap=[];checks=[]
    active={'scenario':None,'grid':0,'weight':0}
    def grid(data,fold_ids,configs,rounds,params):
        metrics,predictions=original_grid(data,fold_ids,configs,rounds,params)
        phase=configs[0][0]
        key='grid' if phase=='H_predictive_profile' else 'weight'
        active[key]+=1
        active['scenario']=f'{key}_{active[key]:02d}'
        require(len(predictions)==270 and predictions.groupby('model').HydroID.nunique().eq(90).all(),'grid OOF membership')
        require(np.isfinite(predictions[['y_true','y_pred']]).all().all(),'nonfinite OOF')
        predictions.insert(0,'run_id',active['scenario']);all_pred.append(predictions)
        return metrics,predictions
    def training(X,y,rounds,seed,params):
        bst=original_train(X,y,rounds,seed,params)
        if len(X)==187 and seed==123:
            dm=xgb.DMatrix(X.to_numpy(dtype=float),feature_names=list(X.columns))
            expected=bst.predict(dm)
            contrib=bst.predict(dm,pred_contribs=True)
            err=float(np.max(np.abs(contrib.sum(axis=1)-expected)))
            require(np.isfinite(contrib).all() and err<=2e-6,'TreeSHAP additivity')
            checks.append(dict(run_id=active['scenario'],max_abs_error=err))
        return bst
    def shap(*args,**kwargs):
        detail,summary=original_shap(*args,**kwargs)
        require(len(detail)==187 and detail.HydroID.is_unique and int(detail.is_headwater.sum())==97,'SHAP membership')
        require(np.isfinite(detail[['local_abs_shap','neighborhood_abs_shap','upstream_abs_shap']]).all().all(),'nonfinite SHAP')
        detail.insert(0,'run_id',active['scenario']);all_shap.append(detail)
        return detail,summary
    u.fit_model_grid=grid;u.train_booster=training;u.fit_full_shap=shap
    h.main()
    pd.concat(all_pred,ignore_index=True).to_csv(out/'13_all_grid_weight_OOF_predictions.csv',index=False)
    pd.concat(all_shap,ignore_index=True).to_csv(out/'14_all_grid_weight_SHAP_by_HydroID.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'15_TreeSHAP_additivity_QA.csv',index=False)
    s=read(out/'03_module_H_estimates.csv');b=read(out/'04_module_H_bootstrap_CI.csv')
    src=read(Q/'independent_7_modules_bootstrap.csv')
    cmp=s.merge(b[['module','H_CI2_5_km','H_CI97_5_km','successful_fits']],on='module',validate='one_to_one').merge(src[['module','diagnostic_fit_H_km','H_CI2_5_km','H_CI97_5_km','identification_status']],on='module',suffixes=('_windows','_independent'),validate='one_to_one')
    cmp.to_csv(out/'16_independent_variogram_comparison.csv',index=False)
    same_status=bool(cmp.identification_status_windows.eq(cmp.identification_status_independent).all())
    require(len(s)==7 and len(b)==7 and b.requested_bootstrap_replicates.eq(1000).all(),'7x1000 bootstrap execution')
    draw=read(out/'04b_module_H_bootstrap_draws.csv.gz')
    require(len(draw)==7000 and not draw.duplicated(['module','bootstrap_iteration']).any(),'bootstrap draws')
    predprofile=read(out/'08_H_predictive_profile.csv');shapprofile=read(out/'09_H_SHAP_profile.csv');weight=read(out/'10_weight_function_sensitivity.csv')
    require(len(weight)==4 and len(predprofile) in (25,26) and len(shapprofile)==len(predprofile),'sensitivity count')
    require(len(checks)==len(predprofile)+len(weight),'SHAP additivity coverage')
    # Area-only E1 weight sensitivity must reproduce the current E2 U1 within tolerance.
    r=read(PACKAGE/'extensions/distance_decay/E2/results/07_SHAP_sensitivity_summary.csv').set_index('scenario').loc['U1']
    w=weight.set_index('weighting_function').loc['area_only']
    wcols=['median_nonheadwater_upstream_abs_shap','median_nonheadwater_upstream_share_cross_boundary']
    area_shap_diff=max(abs(float(w[c])-float(r[c])) for c in wcols)
    prev=prior.set_index('model')
    area_oof_diff=max(abs(float(w[c])-float(prev.loc[k,'R2'])) for c,k in [('U_only_R2','U1'),('LU_R2','LU1'),('LNU_R2','LNU1')])
    status=json.loads((out/'analysis_manifest.json').read_text(encoding='utf-8'))
    status.update(runtime=runtime,input_matrix_sha256=sha(h.FORMAL_DATA),input_pairs_sha256=sha(h.PAIRS_FILE),portable_H_source_sha256=sha(h.UPSTREAM_SCRIPT.parent/'00_run_H_scale_identification.py'),remap_evidence_sha256=sha(line),U1_matrix_max_abs_error=u1err,baseline_R10B_OOF_max_abs_diff=base_diff,area_only_R10B_R2_max_abs_diff=area_oof_diff,area_only_R10B_SHAP_stat_max_abs_diff=area_shap_diff,independent_identification_status_match=same_status,bootstrap_draw_count=len(draw),max_TreeSHAP_additivity=max(x['max_abs_error'] for x in checks),R10B_compatible=bool(base_diff<=1e-6 and area_oof_diff<=1e-6 and area_shap_diff<=1e-6),review_gate='EXECUTION_COMPLETE_REVIEW_REQUIRED; no main-analysis replacement')
    js(status,out/'00_R13B_QA.json')
    print('R13B execution complete; review required',json.dumps(status,ensure_ascii=False),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path)
    ap.add_argument('--line-export',type=Path,default=I/'line_remap_evidence.csv')
    ap.add_argument('--verify-inputs-only',action='store_true')
    args=ap.parse_args()
    integrity()
    if args.verify_inputs_only:
        inputs();print('Input-only QA PASS; no models, bootstrap or original DrainageLine QA run.');return
    require(args.out is not None and args.line_export is not None,'--out and --line-export are required')
    out=args.out.resolve()
    require(out!=ROOT.parents[2] and ROOT.parents[2] not in out.parents,'output outside package')
    archive=out.with_suffix('.zip')
    require(not out.exists() and not archive.exists(),'output already exists; choose new directory')
    out.mkdir(parents=True,exist_ok=False)
    try:
        run(out,args.line_export.resolve())
    except BaseException:
        (out/'FAILED_TRACEBACK.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    with (out/'RESULT_MANIFEST.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream);writer.writerow(['file','bytes','sha256'])
        for file in sorted(out.iterdir()):
            if file.is_file() and file.name!='RESULT_MANIFEST.csv':writer.writerow([file.name,file.stat().st_size,sha(file)])
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for file in sorted(out.iterdir()):
            if file.is_file():z.write(file,file.name)
    print('UPLOAD:',archive,flush=True)
if __name__=='__main__':main()
