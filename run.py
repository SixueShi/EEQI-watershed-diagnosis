"""Verify frozen inputs/results or recompute all analysis from processed tables."""
from pathlib import Path
from collections import Counter
import argparse,csv,hashlib,json,os,sys,subprocess,statistics,math,shutil
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
M=Path('07_MODEL_RESULTS/module_model_formal_U1')
I=Path('07_MODEL_RESULTS/indicator_model_no_coordinate')
S=Path('08_SHAP/indicator_model_no_coordinate')
D=Path('09_DIAGNOSTIC_PROFILES')
E=Path('10_ECR_ANALYSIS')
T=Path('04_EEQI_FINAL/EEQI_min_max_byHydroID.csv')
C=Path('05_SPATIAL_CONTEXT/01_cumulative_U1_21predictor_table.csv')
MODULES=['Pat_ESS','Pat_LSS','Pat_PSS','Pat_LanS','Pro_SES','Pro_EcoS','Pro_EnvS']
def check(ok,msg):
    if not ok: raise ValueError(msg)
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def by_id(p,key='HydroID'):
    r=rows(p); d={int(x[key]):x for x in r}
    check(len(r)==len(d)==187,f'187 unique IDs required: {p.name}')
    return d
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,label,tol=1e-9):
    check(math.isclose(float(a),float(b),abs_tol=tol,rel_tol=0),f'{label}: {a} != {b}')
def missing(x): return x in ('','NA','NaN')
def truth(x): return x.lower()=='true'
def integrity():
    items=rows(ROOT/'MANIFEST.csv'); seen=set()
    for r in items:
        p=ROOT/r['path']
        check(r['path'] not in seen and p.is_file() and ROOT in p.resolve().parents,'Manifest path')
        check(int(r['bytes'])==p.stat().st_size and r['sha256']==sha(p),f'Hash mismatch: {r["path"]}')
        seen.add(r['path'])
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()
            and p!=ROOT/'MANIFEST.csv' and '__pycache__' not in p.parts and '.git' not in p.parts}
    check(actual==seen,'Manifest membership mismatch')
    print(f'Integrity PASS: {len(seen)} files')
def oof(r,metrics,ids,folds,y,label):
    check(len(r)==int(metrics['n'])==len(ids) and {int(x['HydroID']) for x in r}==ids,label+' coverage')
    obs=[];pred=[]
    for x in r:
        k=int(x['HydroID']);check(x['fold_id']==folds[k]['fold_id'],label+' fold')
        a=float(x.get('observed',x.get('y_true')));b=float(x.get('predicted',x.get('y_pred')))
        close(a,y[k]['EEQI_min_max'],label+' response');close(a-b,x['residual'],label+' residual')
        obs.append(a);pred.append(b)
    se=sum((a-b)**2 for a,b in zip(obs,pred));mu=statistics.mean(obs)
    m={'R2':1-se/sum((a-mu)**2 for a in obs),'RMSE':math.sqrt(se/len(obs)),
       'MAE':statistics.mean(abs(a-b) for a,b in zip(obs,pred)),'Pearson_r':statistics.correlation(obs,pred)}
    for k,v in m.items(): close(v,metrics[k],label+' '+k)
    return m['R2']
def verify_results(base):
    y=by_id(base/T);ids=set(y); c=by_id(base/C)
    check(set(c)==ids,'Context IDs')
    meta=by_id(DATA/'01_SOURCE_DATA/headwater_status.csv');head={k for k,r in meta.items() if truth(r['is_headwater'])}
    check(len(head)==97 and set(meta)==ids,'Headwater metadata')
    q=rows(DATA/'03_AUTHORITY_CONTRACTS/queen_neighbors.csv')
    p=rows(DATA/'03_AUTHORITY_CONTRACTS/hydrology/cumulative_upstream_analysis/02_ancestor_focal_pairs.csv')
    qmap={k:[] for k in ids};pmap={k:[] for k in ids}
    for r in q: qmap[int(r['focal_HydroID'])].append(int(r['neighbor_HydroID']))
    for r in p: pmap[int(r['focal_HydroID'])].append((int(r['upstream_HydroID']),float(r['incremental_area_km2'])))
    check(len(q)==1010 and len(p)==1895,'Spatial contracts size')
    for k in ids:
        close(c[k]['EEQI_min_max'],y[k]['EEQI_min_max'],'Current response')
        check(len(c[k])==23 and bool(pmap[k])==(k not in head),'21 predictors / structural U1')
        for f in MODULES:
            close(c[k][f+'_lag_Q'],statistics.mean(float(c[j][f]) for j in qmap[k]),'Queen '+f)
            if k in head: check(missing(c[k][f+'_lag_U1']),'Headwater upstream value')
            else: close(c[k][f+'_lag_U1'],sum(float(c[j][f])*w for j,w in pmap[k])/sum(w for j,w in pmap[k]),'U1 '+f)
    auth=DATA/'03_AUTHORITY_CONTRACTS';mf=by_id(next((auth/'Part4_primary').glob('*Spatial_block_fold_assignment.csv')))
    inf=by_id(auth/'indicator_model/EEQI20260426/Spatial_block_fold_assignment.csv')
    for folds in (mf,inf):
        check(set(folds)==ids and {r['fold_id'] for r in folds.values()}==set('12345'),'Five spatial folds')
        check(all(int(r['block_size_m'])==30000 and int(r['seed'])==123 for r in folds.values()),'Spatial fold setup')
    m=base/M;i=base/I;s=base/S
    mr=oof(rows(m/'04_full187_spatial_OOF_predictions.csv'),rows(m/'03_full187_spatial_OOF_performance.csv')[0],ids,mf,y,'Module')
    ir=oof(rows(i/'05_indicator_no_coordinate_OOF_predictions.csv'),rows(i/'06_indicator_no_coordinate_OOF_performance.csv')[0],ids,inf,y,'Indicator')
    a=rows(m/'14_nonheadwater_OOF_predictions.csv');metrics=rows(m/'13_nonheadwater_predictor_set_performance.csv')
    check(len(a)==540 and {r['model'] for r in metrics}=={'L','N','U','LN','LU','LNU'},'Six models')
    for r in metrics:oof([x for x in a if x['model']==r['model']],r,ids-head,mf,y,r['model'])
    selected=[r['predictor'] for r in rows(i/'03_selected_predictors.csv')]
    check(len(selected)==len(set(selected)) and 'WC' in selected,'Reported selected predictors')
    for file,field,n in ((m/'09_formal_SHAP_long.csv','feature',21),(s/'03_no_coordinate_SHAP_long.csv','predictor',len(selected))):
        r=rows(file);check(len(r)==len({(x['HydroID'],x[field]) for x in r})==187*n and {int(x['HydroID']) for x in r}==ids,'SHAP coverage')
    qa=json.loads((m/'17_recompute_QA.json').read_text())
    check(qa['shap_additivity_max_abs_error']<=1e-6,'Module additivity')
    for r in rows(base/'13_QA_AUDIT/indicator_SHAP/02_indicator_SHAP_core_QA.csv'):
        check(r['status']=='PASS','Indicator SHAP '+r['check'])
    for p in (base/D/'01_subwatershed_diagnostic_profiles.csv',base/D/'indicator_model_no_coordinate/01_subwatershed_diagnostic_profiles.csv',base/E/'01_ECR_diagnostic_merged_187.csv'):
        check(set(by_id(p))==ids,'Diagnostic coverage '+p.name)
    ec=by_id(DATA/'02_PROCESSED_INDICATORS/ecological_functioning/Ecology.csv')
    check(set(ec)==ids and any(float(r['WC'])!=float(r['SC']) for r in ec.values()),'WC and SC input consistency')
    for filename in (DATA/'01_SOURCE_DATA/external_reference').glob('*.csv'):
        ext=by_id(filename,'HYDROID')
        check(set(ext)==ids,'External reference coverage')
        print(f"{filename.name}: Pearson r={statistics.correlation([float(y[k]['EEQI_min_max']) for k in ids],[float(ext[k]['MEAN']) for k in ids]):.9f}")
    for path in (base/D/'03_dominant_profile_counts.csv',base/D/'indicator_model_no_coordinate/03_dominant_profile_counts.csv'):
        check(sum(int(r['n']) for r in rows(path))==187,'Profile count sum')
    print(f'Numerical QA PASS: 187 x 21; module R2={mr:.9f}; indicator R2={ir:.9f}; {len(selected)} selected; six n=90 models')
    return dict(module_R2=mr,indicator_R2=ir,selected=len(selected))
def run(out,rscript):
    rscript=shutil.which(rscript) or (str(Path(rscript).resolve()) if Path(rscript).is_file() else None)
    check(rscript is not None,"Rscript not found; use --rscript or set RSCRIPT.")
    out=out.resolve()
    check(ROOT!=out and ROOT not in out.parents and not out.exists(),'Choose a new output directory outside the archive')
    out.mkdir(parents=True); logs=out/'logs';logs.mkdir()
    env=os.environ.copy();env.update(EEQI_ROOT=str(ROOT),EEQI_WORK=str(out),EEQI_PLOTS='0',PYTHONUTF8='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',VROOM_THREADS='2')
    steps=['check_environment.R','02_modules.R','03_eeqi.R','04_context.py','05_module_model.py','06_candidates.R','06A_indicator_model.R','06C_indicator_shap.R','08_module_profiles.R','08_indicator_profiles.R','09_ecr.R']
    for step in steps:
        cmd=([sys.executable] if step.endswith('.py') else [rscript,'--vanilla'])+[str(ROOT/'code'/step)]
        if step=='check_environment.R':cmd+=['reproduce']
        with (logs/(step+'.log')).open('w',encoding='utf-8') as f:
            result=subprocess.run(cmd,cwd=out,env=env,stdout=f,stderr=subprocess.STDOUT)
        check(result.returncode==0,f'{step} failed; see {logs/(step+".log")}')
        print(f'PASS {step}',flush=True)
    metrics=verify_results(out)
    # Byte parity is a strict same-environment check, not a license to ignore
    # numerical differences in another runtime. Report every changed file.
    refs=sorted(p for p in (ROOT/'results').rglob('*') if p.is_file())
    comparison=[]
    for ref in refs:
        rel=ref.relative_to(ROOT/'results');current=out/rel
        status='MISSING' if not current.is_file() else ('BYTE_IDENTICAL' if sha(ref)==sha(current) else 'DIFFERENT')
        comparison.append((rel.as_posix(),status))
    with (out/'reference_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['relative_path','status']);w.writerows(comparison)
    metrics['reference_comparison']=dict(Counter(s for _,s in comparison))
    if any(s!='BYTE_IDENTICAL' for _,s in comparison):
        print('Reference differences detected: inspect reference_comparison.csv before using these results.')
    (out/'RUN_QA.json').write_text(json.dumps(metrics,indent=2))
    integrity()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['verify','reproduce'])
    parser.add_argument('--out',type=Path)
    parser.add_argument('--rscript',default=os.environ.get('RSCRIPT','Rscript'))
    args=parser.parse_args()
    integrity()
    if args.mode=='verify':verify_results(ROOT/'results')
    else:
        check(args.out is not None,'--out is required')
        run(args.out,args.rscript)
if __name__=='__main__':main()
