"""R10B: upstream weighting sensitivity (standalone, no GIS or R).
Model protocol follows historical UPSTREAM-R2; current v1.1.0 U1 is not changed.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
try:
    import xgboost as xgb
except ModuleNotFoundError:
    xgb=None

ROOT=Path(__file__).resolve().parent
PACKAGE = ROOT.parents[2]
IN=ROOT/'inputs'
REF=ROOT/'reference'
Y='EEQI_min_max'
L=['Pat_ESS','Pat_LSS','Pat_PSS','Pat_LanS','Pro_SES','Pro_EcoS','Pro_EnvS']
N=[v+'_lag_Q' for v in L]
U={k:[v+'_lag_'+k for v in L] for k in ['U0','U1','U2_short','U2_medium','U2_long']}
ROUND_EXPECTED={1:327,2:349,3:367,4:404,5:352}
Q=(.25,.5,.75)
H_EXPECTED=(98.93233913376841,194.68108962551148,320.6807769010644)

def require(test,msg):
    if not test: raise ValueError(msg)
def read(p): return pd.read_csv(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(d,p): d.to_csv(p,index=False)
def js(o,p): p.write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def compare(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    require(a.shape==b.shape and np.array_equal(np.isnan(a),np.isnan(b)),'comparison alignment/NA')
    return float(np.nanmax(abs(a-b)))

def integrity():
    m=read(ROOT/'MANIFEST.csv')
    for r in m.itertuples(index=False):
        p=PACKAGE/r.path
        require(p.is_file() and p.stat().st_size==int(r.bytes) and sha(p)==r.sha256,'Input hash mismatch: '+str(p))
    print('PASS package manifest:',len(m),'files',flush=True)
    return len(m)
def aggregate(data,pairs,H=None):
    s=data.set_index('HydroID')[L]
    out=[]
    for i in s.index:
        p=pairs[pairs.focal_HydroID.eq(i)]
        a=p.incremental_area_km2.to_numpy(float)
        w=a if H is None else a*np.exp(-math.log(2.)*p.hydrologic_distance_km.to_numpy(float)/H)
        if len(p):
            require(np.all(np.isfinite(w)) and w.sum()>0,'bad weight')
            vals=np.sum(s.loc[p.upstream_HydroID,L].to_numpy()*w[:,None],axis=0)/w.sum()
        else:
            vals=np.full(7,np.nan)
        out.append(dict(HydroID=i,n_upstream_ancestors=len(p),total_upstream_incremental_area_km2=float(a.sum()),sum_raw_weights=float(w.sum()),**dict(zip(L,vals))))
    return pd.DataFrame(out)

def build():
    raw=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv')
    require(len(raw)==187 and raw.HydroID.is_unique and raw.HydroID.is_monotonic_increasing,'HydroID contract')
    pairs=read(PACKAGE/'extensions/distance_decay/shared/ancestor_pairs_distance.csv')
    require(len(pairs)==1895 and not pairs.duplicated(['focal_HydroID','upstream_HydroID']).any() and not (pairs.focal_HydroID==pairs.upstream_HydroID).any(),'pair contract')
    require(set(pairs.focal_HydroID)|set(pairs.upstream_HydroID)<=set(raw.HydroID),'pair ids')
    require(np.isfinite(pairs[['hydrologic_distance_km','incremental_area_km2']]).all().all() and (pairs[['hydrologic_distance_km','incremental_area_km2']]>0).all().all(),'invalid distance/area')
    require(int(pairs.direct_upstream.sum())==182,'direct edge count')
    head=~raw.HydroID.isin(pairs.focal_HydroID)
    require(int(head.sum())==97 and head.equals(raw.structural_upstream_NA),'headwater contract')
    require(np.isfinite(raw[[Y]+L+N]).all().all(),'invalid focal or neighborhood')
    f=read(PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_Spatial_block_fold_assignment.csv').set_index('HydroID').loc[raw.HydroID]
    require(f.index.is_unique and f.fold_id.tolist()==raw.fold_id.tolist(),'fold contract')
    require((f.block_size_m==30000).all() and (f.kfold==5).all() and (f.seed==123).all() and (f.block_iterations==200).all(),'fold protocol')
    require(set(raw.loc[~head,'fold_id'])==set(range(1,6)),'nonheadwater folds')
    H=pairs.hydrologic_distance_km.quantile(list(Q)).tolist()
    require(compare(H,H_EXPECTED)<1e-9,'distance quantiles')
    data=raw[['HydroID',Y]+L+N+U['U1']+['fold_id','structural_upstream_NA']].copy()
    a1=aggregate(raw,pairs)
    d1=compare(a1[L],data[U['U1']])
    require(d1<1e-12,'current U1 reconstruction differs')
    u2=a1[['HydroID','n_upstream_ancestors','total_upstream_incremental_area_km2']].copy()
    for k,h in zip(['U2_short','U2_medium','U2_long'],H):
        agg=aggregate(raw,pairs,h)
        data[U[k]]=agg[L].to_numpy()
        u2[U[k]]=agg[L].to_numpy()
        u2['sum_raw_weights_'+k]=agg.sum_raw_weights
    data[U['U0']]=aggregate(raw,pairs[pairs.direct_upstream])[L].to_numpy()
    require(data.loc[head,sum(U.values(),[])].isna().all().all() and data.loc[~head,sum(U.values(),[])].notna().all().all(),'structural NA')
    # Cross-platform data QA against independently prepared current matrix, no fitting involved.
    prep=read(ROOT/'qa/PRECOMPUTED_corrected_model_matrix.csv')
    require(prep.HydroID.equals(data.HydroID),'precomputed ID')
    d2=compare(data[L+N+sum(U.values(),[])],prep[L+N+sum(U.values(),[])])
    require(d2<1e-12,'data matrix differs from independent calculation')
    u2['structural_upstream_NA']=head
    p=read(PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_XGBoost_parameter_settings_final.csv').set_index('parameter').value.to_dict()
    params={k:typ(p[k]) for k,typ in [('booster',str),('objective',str),('eta',float),('max_depth',int),('subsample',float),('colsample_bytree',float),('min_child_weight',float)]}
    rounds={int(r.fold):int(r.best_nrounds) for r in read(PACKAGE/'data/03_AUTHORITY_CONTRACTS/Part4_primary/EEQI_min_max_program_area_weighted_primary_no_downstream_SpatialCV_results.csv').itertuples()}
    require(rounds==ROUND_EXPECTED and int(p['final_nrounds'])==360,'boosting rounds')
    return data,u2,H,params,rounds,{'current_U1_matrix_max_abs_diff':d1,'current_matrix_independent_QA_max_abs_diff':d2,'headwater_n':97,'nonheadwater_n':90,'ancestor_pairs':1895}

def dm(X,y=None):
    return xgb.DMatrix(X.to_numpy(dtype=float),label=None if y is None else y.to_numpy(dtype=float),feature_names=list(X.columns))
def train(X,y,params,rounds,seed):
    return xgb.train(dict(params,seed=seed),dm(X,y),num_boost_round=rounds,verbose_eval=False)
def impute(a,b):
    m=a.median()
    require(np.isfinite(m).all(),'missing train median')
    return a.fillna(m),b.fillna(m)
def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    require(len(y)==len(p) and np.isfinite(y).all() and np.isfinite(p).all(),'nonfinite OOF')
    return {'R2':float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)),'RMSE':float(np.sqrt(np.mean((y-p)**2))),'MAE':float(np.mean(abs(y-p))),'Pearson_r':float(np.corrcoef(y,p)[0,1])}
def fit_oof(data,features,model,params,rounds):
    predictions=[]
    for k in range(1,6):
        tr=data[data.fold_id!=k]; te=data[data.fold_id==k]
        a,b=impute(tr[features],te[features])
        bst=train(a,tr[Y],params,rounds[k],1000+k)
        p=bst.predict(dm(b))
        predictions.append(pd.DataFrame(dict(model=model,HydroID=te.HydroID,fold_id=k,y_true=te[Y],y_pred=p.astype(float),frozen_nrounds=rounds[k],seed=1000+k)))
    p=pd.concat(predictions,ignore_index=True).sort_values('HydroID')
    require(p.HydroID.is_unique and set(p.HydroID)==set(data.HydroID),'OOF membership')
    return p,dict(model=model,n=len(p),feature_count=len(features),**metrics(p.y_true,p.y_pred),features=';'.join(features))
def full_shap(data,up,scenario,params,H):
    f=L+N+up
    a,_=impute(data[f],data[f])
    bst=train(a,data[Y],params,360,123)
    d=dm(a); con=bst.predict(d,pred_contribs=True); pred=bst.predict(d)
    require(con.shape==(187,22),'TreeSHAP shape')
    err=float(np.max(abs(con.sum(axis=1)-pred)))
    require(err<=2e-6,'TreeSHAP additivity')
    sh=pd.DataFrame(con[:,:-1].astype(float),columns=f)
    z=pd.DataFrame({'HydroID':data.HydroID,'is_headwater':data.structural_upstream_NA,'scenario':scenario})
    for name,c in [('local',L),('neighborhood',N),('upstream',up)]: z[name+'_abs_shap']=sh[c].abs().sum(axis=1)
    den=z.neighborhood_abs_shap+z.upstream_abs_shap
    z['upstream_share_cross_boundary']=np.divide(z.upstream_abs_shap.to_numpy(),den.to_numpy(),out=np.full(len(z),np.nan),where=den.to_numpy()>0)
    nh=z[~z.is_headwater]
    r={'scenario':scenario,'half_decay_distance_km':H,'n_all':187,'n_nonheadwater':90,'n_valid_nonheadwater_share':int(nh.upstream_share_cross_boundary.notna().sum()),'additivity_max_abs_error':err}
    for name in ['local','neighborhood','upstream']:
        c=name+'_abs_shap'
        r['mean_'+c]=float(z[c].mean())
        r['median_nonheadwater_'+c]=float(nh[c].median())
    r['median_nonheadwater_upstream_share_cross_boundary']=float(nh.upstream_share_cross_boundary.median())
    r['global_origin_hierarchy']=bool(r['mean_local_abs_shap']>r['mean_neighborhood_abs_shap']>r['mean_upstream_abs_shap'])
    r['nonheadwater_origin_hierarchy']=bool(r['median_nonheadwater_local_abs_shap']>r['median_nonheadwater_neighborhood_abs_shap']>r['median_nonheadwater_upstream_abs_shap'])
    return z,r
def oof_diff(p,ref):
    d=p.merge(ref,on='HydroID',suffixes=('_new','_ref'),validate='one_to_one')
    require(len(d)==len(p)==len(ref),'baseline population')
    require((d.fold_id_new==d.fold_id_ref).all() and compare(d.y_true_new,d.y_true_ref)<1e-12,'baseline y/fold')
    return compare(d.y_pred_new,d.y_pred_ref)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True,help='new directory outside this package')
    ap.add_argument('--verify-inputs-only',action='store_true')
    args=ap.parse_args()
    out=args.out.resolve()
    require(out!=ROOT.parents[2] and ROOT.parents[2] not in out.parents,'output must be outside package')
    require(not out.exists() and not out.with_suffix('.zip').exists(),'output already exists')
    m=integrity()
    runtime={'python':sys.version.split()[0],'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'xgboost':None if xgb is None else xgb.__version__}
    if not args.verify_inputs_only:
        require(xgb is not None and xgb.__version__=='3.3.0','expected xgboost 3.3.0; do not silently install/change environment')
    data,u2,H,params,rounds,qa=build()
    out.mkdir(parents=True,exist_ok=False)
    save(data,out/'01_corrected_model_matrix.csv');save(u2,out/'02_corrected_U2.csv')
    qa.update(runtime=runtime,manifest_files=m,parameters=params,fold_rounds=rounds,final_rounds=360,H_km=H,source_matrix_sha256=sha(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv'),status='INPUT_QA_PASS_FITS_PENDING')
    js(qa,out/'00_QA.json')
    if args.verify_inputs_only:
        print('PASS INPUT QA only; no model fits',flush=True); return
    # Execute each unique configuration once. Historical distance grid also
    # listed U1, LU1, LNU1 twice; repeated deterministic seeds are redundant.
    cfg={'L':L,'N':N,'LN':L+N}
    for k in ['U0','U1','U2_short','U2_medium','U2_long']:
        label=k.replace('_','-')
        cfg[label]=U[k]; cfg['L'+label]=L+U[k]; cfg['LN'+label]=L+N+U[k]
        if k in ('U0','U1'): cfg['N'+label]=N+U[k]
    rows=[]; preds=[]
    nh=data[~data.structural_upstream_NA]
    for i,(model,features) in enumerate(cfg.items(),1):
        p,r=fit_oof(nh,features,model,params,rounds); rows.append(r); preds.append(p)
        print(f'PASS nonheadwater {i}/{len(cfg)} {model} R2={r["R2"]:.9f}',flush=True)
    fullrows=[]; fullpreds=[]
    for label,up in [('Old-F',U['U0']),('New-F',U['U1'])]:
        p,r=fit_oof(data,L+N+up,label,params,rounds); fullrows.append(r); fullpreds.append(p)
        print(f'PASS full187 {label} R2={r["R2"]:.9f}',flush=True)
    perf=pd.DataFrame(rows); pred=pd.concat(preds,ignore_index=True)
    fperf=pd.DataFrame(fullrows); fpred=pd.concat(fullpreds,ignore_index=True)
    save(perf,out/'03_nonheadwater_performance.csv'); save(pred,out/'04_nonheadwater_OOF_predictions.csv')
    save(fperf,out/'05_full187_performance.csv'); save(fpred,out/'06_full187_OOF_predictions.csv')
    shp=[]; det=[]
    for k,h in zip(['U1','U2_short','U2_medium','U2_long'],[None,*H]):
        z,r=full_shap(data,U[k],k.replace('_','-'),params,h)
        det.append(z);shp.append(r)
        print('PASS TreeSHAP',k,'additivity',r['additivity_max_abs_error'],flush=True)
    shs=pd.DataFrame(shp); shd=pd.concat(det,ignore_index=True)
    save(shs,out/'07_SHAP_sensitivity_summary.csv');save(shd,out/'08_SHAP_sensitivity_by_HydroID.csv')
    # Same-run contrasts, no mixing with frozen Linux predictions or SHAP.
    h=perf.set_index('model'); fs=fperf.set_index('model')
    contrasts=[]
    for a,b in [('U1','U0'),('LU1','L'),('LNU1','LN'),('LU1','LU0'),('NU1','NU0'),('LNU1','LNU0')]+[(prefix+'2-'+x,prefix+'1') for prefix in ('U','LU','LNU') for x in ('short','medium','long')]:
        contrasts.append(dict(scope='nonheadwater',augmented=a,base=b,**{'delta_'+v:float(h.loc[a,v]-h.loc[b,v]) for v in ['R2','RMSE','MAE','Pearson_r']}))
    contrasts.append(dict(scope='full187',augmented='New-F',base='Old-F',**{'delta_'+v:float(fs.loc['New-F',v]-fs.loc['Old-F',v]) for v in ['R2','RMSE','MAE','Pearson_r']}))
    save(pd.DataFrame(contrasts),out/'09_performance_deltas.csv')
    # Explicitly compare all common baselines with frozen Linux reference.
    rp=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/13_nonheadwater_predictor_set_performance.csv').set_index('model')
    rr=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/14_nonheadwater_OOF_predictions.csv')
    comparisons=[]
    for k,v in [('L','L'),('N','N'),('LN','LN'),('U1','U'),('LU1','LU'),('LNU1','LNU')]:
        comparisons.append(dict(scope='90',same_run_model=k,frozen_model=v,same_run_R2=float(h.loc[k,'R2']),frozen_R2=float(rp.loc[v,'R2']),max_prediction_abs_diff=oof_diff(pred[pred.model==k],rr[rr.model==v])))
    rp=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/03_full187_spatial_OOF_performance.csv').iloc[0]
    rr=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/04_full187_spatial_OOF_predictions.csv')
    comparisons.append(dict(scope='187',same_run_model='New-F',frozen_model='LNU_full187',same_run_R2=float(fs.loc['New-F','R2']),frozen_R2=float(rp.R2),max_prediction_abs_diff=oof_diff(fpred[fpred.model=='New-F'],rr)))
    save(pd.DataFrame(comparisons),out/'10_frozen_U1_OOF_comparison.csv')
    ref_sh=read(PACKAGE/'results/07_MODEL_RESULTS/module_model_formal_U1/10_SHAP_spatial_origin_by_HydroID.csv').sort_values('HydroID')
    now=shd[shd.scenario=='U1'].sort_values('HydroID')
    require(now.HydroID.tolist()==ref_sh.HydroID.tolist(),'SHAP baseline IDs')
    comp=[]
    for v in ['local','neighborhood','upstream']:
        c=v+'_abs_shap'
        comp.append(dict(metric=c,statistic='mean_all187',same_run=float(now[c].mean()),frozen=float(ref_sh[c].mean()),max_by_HydroID_abs_diff=compare(now[c],ref_sh[c])))
    comp.append(dict(metric='upstream_share_cross_boundary',statistic='median_nonheadwater90',same_run=float(now.loc[~now.is_headwater,'upstream_share_cross_boundary'].median()),frozen=float(ref_sh.loc[~ref_sh.is_headwater,'upstream_share_of_cross_boundary_abs'].median()),max_by_HydroID_abs_diff=compare(now.loc[~now.is_headwater,'upstream_share_cross_boundary'],ref_sh.loc[~ref_sh.is_headwater,'upstream_share_of_cross_boundary_abs'])))
    save(pd.DataFrame(comp),out/'11_frozen_U1_SHAP_comparison.csv')
    t=shs[['scenario','half_decay_distance_km','mean_local_abs_shap','mean_neighborhood_abs_shap','mean_upstream_abs_shap','median_nonheadwater_upstream_share_cross_boundary']].copy()
    t['median_nonheadwater_upstream_share_percent']=100*t.pop('median_nonheadwater_upstream_share_cross_boundary')
    t['status']='SAME_RUN_SENSITIVITY'
    save(t,out/'12_Table_S10_same_run_candidate.csv')
    qsh=shs.set_index('scenario')
    qs=['U2-short','U2-medium','U2-long']
    qa.update(status='EXECUTION_PASS_REVIEW_REQUIRED',baseline_OOF_max_abs_diff=max(c['max_prediction_abs_diff'] for c in comparisons),baseline_SHAP_max_abs_diff=max(c['max_by_HydroID_abs_diff'] for c in comp),all_SHAP_hierarchies_stable=bool(shs.global_origin_hierarchy.all() and shs.nonheadwater_origin_hierarchy.all()),predictive_hierarchy_stable=bool(all(h.loc['L','R2']>h.loc['N','R2']>h.loc[x,'R2'] for x in ['U1',*qs])),distance_R2_ranges={p+'U2':float(h.loc[[p+x for x in qs],'R2'].max()-h.loc[[p+x for x in qs],'R2'].min()) for p in ['','L','LN']},distance_SHAP_upstream_share_range=float(qsh.loc[qs,'median_nonheadwater_upstream_share_cross_boundary'].max()-qsh.loc[qs,'median_nonheadwater_upstream_share_cross_boundary'].min()),E1_status='See companion E1 analysis',baseline_policy='same-run U1 and U2 only; primary reference results remain separate')
    qa['frozen_U1_numerical_match']=bool(qa['baseline_OOF_max_abs_diff']<=1e-10 and qa['baseline_SHAP_max_abs_diff']<=1e-10)
    js(qa,out/'00_QA.json')
    # Evidence files are new; input package was not modified.
    with (out/'RESULT_MANIFEST.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.writer(stream); w.writerow(['file','bytes','sha256'])
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!='RESULT_MANIFEST.csv': w.writerow([p.name,p.stat().st_size,sha(p)])
    archive=out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file(): z.write(p,p.name)
    print('R10B EXECUTION PASS / REVIEW REQUIRED')
    print('Frozen U1 numeric match:',qa['frozen_U1_numerical_match'])
    print('Upload:',archive,flush=True)

if __name__=='__main__': main()
