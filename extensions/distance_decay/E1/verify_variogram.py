"""Independent partial replay of original variogram functions (no XGBoost).
Used only to check E1 identification; no substituted bootstrap settings.
"""
import ast, math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr
ROOT=Path(__file__).resolve().parent
src=ROOT/'original/00_run_H_scale_identification.py'
tree=ast.parse(src.read_text(encoding="utf-8"))
names={'gamma_exponential','make_equal_frequency_bins','summarize_bins','fit_exponential_variogram','bootstrap_module','piecewise_breakpoint','classify_module_estimate','build_common_summary','overlap_fraction'}
body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]
for n in tree.body:
 if (isinstance(n,ast.FunctionDef) and n.name in names) or (isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and (n.targets[0].id.startswith(('MIN_', 'MAX_IDENTIFIABLE_', 'COMMON_', 'N_BOOTSTRAP', 'N_BINS','SEED')) or n.targets[0].id=='MODULES')):
  body.append(n)
exec(compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),str(src),'exec'))
def calc(module_index):
 module=MODULES[module_index]
 p=pd.read_csv(ROOT.parents[2]/'extensions/distance_decay/shared/ancestor_pairs_distance.csv')
 d=pd.read_csv(ROOT.parents[2]/'results/07_MODEL_RESULTS/module_model_formal_U1/01_formal_model_matrix_raw.csv')
 z=d.set_index('HydroID')[MODULES];z=(z-z.mean())/z.std(ddof=0)
 b,_=make_equal_frequency_bins(p.hydrologic_distance_km)
 p[module+'_semivariance']=.5*(p.upstream_HydroID.map(z[module])-p.focal_HydroID.map(z[module]))**2
 bn=summarize_bins(p.hydrologic_distance_km.to_numpy(),p[module+'_semivariance'].to_numpy(),b)
 f=fit_exponential_variogram(bn)
 rep=bootstrap_module(module,p,b,f,np.array(sorted(p.focal_HydroID.unique())),np.random.default_rng(np.random.SeedSequence(SEED).spawn(len(MODULES))[module_index]))
 successful=rep[rep.fit_success & np.isfinite(rep.H_km)]
 ci=np.quantile(successful.H_km,[.025,.5,.975])
 boot=dict(bootstrap_success_rate=len(successful)/N_BOOTSTRAP,H_CI2_5_km=ci[0],bootstrap_H_median_km=ci[1],H_CI97_5_km=ci[2])
 rho=spearmanr(bn.mean_distance_km,bn.empirical_semivariance).statistic
 rise=bn.tail(3).empirical_semivariance.mean()-bn.head(3).empirical_semivariance.mean()
 status,reason=classify_module_estimate(f,boot,rho,rise,*p.hydrologic_distance_km.quantile([.05,.95]))
 result=dict(module=module,diagnostic_fit_H_km=f['H_km'],fit_R2=f['fit_R2'],rho=rho,empirical_rise=rise,**boot,identification_status=status,reason=reason)
 print(result,flush=True)
 out=Path.cwd()/'R13B_independent_variogram_output'
 pd.DataFrame([result]).to_csv(out/(module+'.csv'),index=False)
 rep.to_csv(out/(module+'_draws.csv.gz'),index=False)
 return result
if __name__=='__main__':
 out=Path.cwd()/'R13B_independent_variogram_output'
 if ROOT.parents[2]==out or ROOT.parents[2] in out.parents:raise ValueError('Run from a directory outside the package')
 out.mkdir(exist_ok=False)
 with ProcessPoolExecutor(max_workers=7) as pool:
  results=list(pool.map(calc,range(7)))
 pd.DataFrame(results).to_csv(out/'all_modules.csv',index=False)
