"""Generate numerical source tables for Figs. 3–6 from the final reference.
Spatial summaries for Fig. 4 are read from the supplied subwatershed table.
Write to a new directory; never modify the reference files.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MPLBACKEND"]="Agg"
import argparse, hashlib, io, json, shutil, subprocess, sys, zipfile
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
BASE=Path(__file__).resolve().parents[1]
ROOT=BASE.parent
sys.path.insert(0,str(BASE/"code"))
from classify_eeqi_jenks import run as jenks
IDSET=set(range(1,190))-{74,184}
RIVER_IDS={"Daliao River":[13,14],"Taizi River":[18,19,31],"Hun River":[20,32],"Liao River":[11,29]}
RIVER_COLORS={"Daliao River":"#E31A1C","Taizi River":"#FF7F0E","Hun River":"#D46BE5","Liao River":"#0756A6"}
TOP6=["C_Sin","C_Sto","ES_PD","PS_AI","ES_LPI","PS_LPI"]
def sha(b):return hashlib.sha256(b).hexdigest()
def check(condition,message):
    if not condition:raise ValueError(message)
def csvread(p):return pd.read_csv(p,encoding="utf-8-sig",float_precision="round_trip")
def check_ids(t):
    check(len(t)==187 and t.HydroID.is_unique and set(t.HydroID)==IDSET,"Invalid HydroID set")
    return t.set_index("HydroID").sort_index()
def write(t,p):t.to_csv(p,index=False,encoding="utf-8")
def write_index(t,p):write(t.reset_index(),p)
def prepare(a):
    out=a.out.resolve()
    check(out!=ROOT and ROOT not in out.parents and not out.exists(),"Use a new output directory outside the release")
    out.mkdir(parents=True)
    static=out/"static";static.mkdir()
    for name in ("Fig4_master_187.csv",):
        shutil.copy2(BASE/"contracts"/name,static/name)
    inputs=out/"inputs";inputs.mkdir()
    for n in (3,4,5,6):(inputs/f"Fig{n}").mkdir()
    qa={}
    if True:
        def raw(p):return (ROOT/p).read_bytes()
        def read(p):return csvread(ROOT/p)
        qa["reference_integrity_files"]=len(read("MANIFEST.csv"))
        ep="results/04_EEQI_FINAL/"
        score_path=ep+"EEQI_min_max_byHydroID.csv"
        scores=check_ids(read(score_path)).rename(columns={"EEQI_min_max":"EEQI"})
        y=scores.EEQI
        check(np.isfinite(y).all(),"nonfinite EEQI")
        # Fig3: recompute PC2, not the EEQI, using the versioned loadings.
        p=inputs/"Fig3"; mod=check_ids(read("results/03_STAGE1_MODULES/index_scores/HydroID_scores_all_modules.csv"))
        load=read(ep+"EEQI_min_max_loadings_PC1_PC2.csv").set_index("metric").loc[mod.columns]
        var=read(ep+"EEQI_min_max_PCA_table.csv")
        x=mod.copy(); lc=[c for c in x if c.startswith("Pat_")]
        q=x[lc];x[lc]=(q-q.min().min())/(q.max().max()-q.min().min())
        for c in [c for c in x if c.startswith("Pro_")]:x[c]=(x[c]-x[c].min())/(x[c].max()-x[c].min())
        pc=(x-x.mean()).to_numpy()@load.to_numpy()
        pcerr=float(np.max(abs(pc[:,0]-y.to_numpy())))
        check(pcerr<1e-10,"Computed Stage2 PC1 disagrees with frozen EEQI")
        label=check_ids(read("data/01_SOURCE_DATA/subbasin_labels.csv")).subbasin.map({"Liao river subbasin":"Main Liao River system","Huntai subbasin":"Hun–Taizi River system"})
        check(label.value_counts().to_dict()=={"Main Liao River system":114,"Hun–Taizi River system":73},"System label counts differ")
        f3=scores.assign(drainage_system=label,PC1=y,PC2=pc[:,1])
        write_index(f3,p/"Fig3a_stage2_scores.csv")
        dim={c:("Landscape configuration" if c.startswith("Pat_") else {"Pro_EcoS":"Ecological functioning","Pro_EnvS":"Environmental quality","Pro_SES":"Socioeconomic activity"}[c]) for c in mod.columns}
        f3l=load.rename(columns={"PC1":"PC1_loading","PC2":"PC2_loading"}).assign(dimension=lambda t:t.index.map(dim)).rename_axis("module")
        write_index(f3l,p/"Fig3a_stage2_loadings.csv")
        write(pd.DataFrame({"PC":var.PC,"explained_variance_percent":100*var.Variance,"cumulative_variance_percent":100*var.CumVariance}),p/"Fig3a_stage2_variance.csv")
        ext={}
        for n,fn,coln in [("b","cheq_500m_v2_2020_lhpy.csv","CHEQ"),("c","eqi_2020_lhpy.csv","EQI")]:
            rr=check_ids(read("data/01_SOURCE_DATA/external_reference/"+fn).rename(columns={"HYDROID":"HydroID","MEAN":coln+"_2020"}))
            t=scores.join(rr[[coln+"_2020"]]);v=t[coln+"_2020"]
            ext[coln]={"pearson":float(stats.pearsonr(y,v).statistic),"spearman":float(stats.spearmanr(y,v).statistic)}
            write_index(t,p/f"Fig3{n}_EEQI_{coln}_source.csv")
        qa["Fig3"]={"pc1_max_abs_error":pcerr,"PC1_percent":float(100*var.Variance.iloc[0]),"PC2_percent":float(100*var.Variance.iloc[1]),"external":ext}
        with zipfile.ZipFile(p/"Fig3_source_data.zip","w",zipfile.ZIP_DEFLATED) as f:
            for t in sorted(p.glob("*.csv")):f.write(t,"FIG3_source_data/"+t.name)
        # Fig4: exact input decimal values. Static table only supplies four context variables.
        p=inputs/"Fig4";score_file=p/"EEQI_min_max_byHydroID.csv";score_file.write_bytes(raw(score_path))
        jdir=p/"jenks";jenks(score_file,jdir,"HydroID","EEQI_min_max",187,"R11_ACCEPTED_FINAL")
        for t in jdir.iterdir():shutil.copy2(t,p/t.name)
        shutil.rmtree(jdir)
        jm=json.loads((p/"Fig4_EEQI_jenks_QA.json").read_text())
        check(jm["counts"]==[53,61,30,22,21],"Unexpected Jenks counts")
        master=check_ids(csvread(static/"Fig4_master_187.csv"))
        check(master.drainage_system.equals(label.rename("drainage_system")),"System labels differ in Fig4 static data")
        bounds=y.quantile([.25,.75]);masks=[y<=bounds.iloc[0],y>=bounds.iloc[1]]
        check([int(m.sum()) for m in masks]==[47,47],"Unexpected quartile counts")
        varspec=[("Elevation","elevation_m","m"),("Forest cover","forest_cover_pct","%"),("Cropland cover","cropland_cover_pct","%"),("Built-up cover","builtup_cover_pct","%")]
        points=[];summary=[];grad=[]
        for name,col,unit in varspec:
            a0,a1=[master.loc[m,col] for m in masks]
            l,h=[s.quantile([.25,.5,.75]).to_numpy() for s in [a0,a1]]
            u=stats.mannwhitneyu(a1,a0,alternative="two-sided",method="asymptotic")
            rb=2*u.statistic/(len(a0)*len(a1))-1
            summary.append(dict(variable=name,unit=unit,low_n=len(a0),high_n=len(a1),low_Q1=l[0],low_median=l[1],low_Q3=l[2],high_Q1=h[0],high_median=h[1],high_Q3=h[2],low_IQR=l[2]-l[0],high_IQR=h[2]-h[0],rank_biserial_r=rb,p_value=u.pvalue))
            pr,sp=stats.pearsonr(y,master[col]),stats.spearmanr(y,master[col])
            grad.append(dict(variable=name,n=187,Pearson_r=pr.statistic,Pearson_p_value=pr.pvalue,Spearman_rho=sp.statistic,Spearman_p_value=sp.pvalue))
            for g,m in zip(["Low_EEQ","High_EEQ"],masks):
                for hid in y.index[m]:
                    points.append(dict(HydroID=hid,EEQI=y.loc[hid],EEQ_group=g,variable=name,value=master.loc[hid,col],unit=unit))
        write(pd.DataFrame(points),p/"Fig4_quartile_contrasts_long.csv");write(pd.DataFrame(summary),p/"Fig4_quartile_contrast_summary.csv");write(pd.DataFrame(grad),p/"Fig4_spatial_gradient_statistics.csv")
        e=read("data/03_AUTHORITY_CONTRACTS/queen_neighbors.csv");idx={i:j for j,i in enumerate(y.index)}
        w=np.zeros((187,187))
        for r in e.itertuples():w[idx[r.focal_HydroID],idx[r.neighbor_HydroID]]=1
        check(np.array_equal(w,w.T) and not np.diag(w).any() and (w.sum(1)>0).all(),"Invalid frozen Queen adjacency")
        n_edges=int(w.sum()/2);w/=w.sum(1,keepdims=True)
        zz=y.to_numpy()-y.mean()
        def I(v):return len(v)/w.sum()*(v@w@v)/(v@v)
        moran=I(zz);rng=np.random.default_rng(42);mp=(1+sum(I(rng.permutation(zz))>=moran for k in range(9999)))/10000
        check(abs(moran-0.8447765766897656)<1e-10 and mp==0.0001,"Moran QA failed")
        ms=dict(n=187,Queen_undirected_edges=n_edges,permutations=9999,seed=42,Moran_I=float(moran),Moran_p=float(mp),Q25=float(bounds.iloc[0]),Q75=float(bounds.iloc[1]),low_n=47,high_n=47)
        write(pd.DataFrame([ms]),p/"Fig4_EEQI_Moran_summary.csv")
        qa["Fig4"]={"jenks_bounds":jm["bounds"],"jenks_counts":jm["counts"],"moran":ms,"quartile_summary":summary}
        # Fig5: model-level SHAP, never use historic SHAP fields in geometry.
        p=inputs/"Fig5";mpath="results/07_MODEL_RESULTS/module_model_formal_U1/"
        sh=read(mpath+"09_formal_SHAP_long.csv")
        check(len(sh)==187*21 and not sh.duplicated(["HydroID","feature"]).any() and set(sh.HydroID)==IDSET,"Invalid module SHAP table")
        sh["spatial_origin"]=sh.spatial_context.map({"local":"Focal","neighboring":"Neighborhood","upstream":"Upstream"})
        check(sh.spatial_origin.notna().all(),"Unexpected spatial context")
        sh["abs_shap"]=sh.shap_value.abs()
        imp=sh.groupby(["spatial_origin","feature"],as_index=False).abs_shap.mean().rename(columns={"feature":"predictor","abs_shap":"mean_abs_SHAP"})
        imp=imp.sort_values(["spatial_origin","mean_abs_SHAP","predictor"],ascending=[True,False,True])
        imp["rank_within_origin"]=imp.groupby("spatial_origin").cumcount()+1
        check(imp.groupby("spatial_origin").size().to_dict()=={"Focal":7,"Neighborhood":7,"Upstream":7},"21 predictor group counts differ")
        write(imp,p/"Fig5a_all21_predictor_importance.csv")
        o=read(mpath+"11_SHAP_spatial_origin_summary.csv");o=o.loc[o.scope.eq("Full 187")].copy()
        o["spatial_origin"]=o.spatial_origin.replace({"Local":"Focal"});o["percentage"]=100*o.mean_abs_SHAP_share
        check(abs(o.percentage.sum()-100)<1e-8,"Origin share total differs from 100%")
        write(o,p/"Fig5a_spatial_origin_summary.csv")
        m=check_ids(read(mpath+"10_SHAP_spatial_origin_by_HydroID.csv")).rename(columns={"local_abs_shap":"local_abs_SHAP","neighborhood_abs_shap":"neighborhood_abs_SHAP","upstream_abs_shap":"upstream_abs_SHAP_model","total_abs_shap":"total_abs_SHAP"})
        focal=check_ids(sh.loc[sh.feature.eq("Pro_EcoS"),["HydroID","shap_value"]]).shap_value
        m["Pro_EcoS_SHAP"]=focal;m["headwater_status"]=np.where(m.n_upstream_ancestors.eq(0),"Headwater","Non-headwater")
        check((m.total_abs_SHAP>0).all() and m.n_upstream_ancestors.eq(0).sum()==97,"Invalid module diagnostics")
        for origin,col in {"Focal":"local_abs_SHAP","Neighborhood":"neighborhood_abs_SHAP","Upstream":"upstream_abs_SHAP_model"}.items():
            derived=sh.loc[sh.spatial_origin.eq(origin)].groupby("HydroID").abs_shap.sum().reindex(m.index)
            check(np.allclose(m[col],derived,atol=1e-10,rtol=0),"Mismatch SHAP origin aggregation")
        nn=m.neighborhood_abs_SHAP/m.total_abs_SHAP*100;uu=m.upstream_abs_SHAP_model/m.total_abs_SHAP*100
        check(nn.between(0,35).all() and uu[m.n_upstream_ancestors.gt(0)].between(0,10).all(),"Map color range must be revised")
        write_index(m,p/"Fig5_master_187.csv")
        qa["Fig5"]={"shares_percent":dict(zip(o.spatial_origin,o.percentage)),"headwaters":97,"nonheadwaters":90,"neighborhood_max_percent":float(nn.max()),"nonheadwater_upstream_max_percent":float(uu[m.n_upstream_ancestors.gt(0)].max())}
        # Fig6: derive ranking and signed SHAP from accepted indicator-model outputs.
        p=inputs/"Fig6";sp="results/08_SHAP/indicator_model_no_coordinate/"
        rank=read(sp+"04_no_coordinate_SHAP_global_ranking.csv").sort_values("rank")
        il=read(sp+"03_no_coordinate_SHAP_long.csv")
        top=rank.predictor.head(6).tolist()
        check(top==TOP6,"Top-six ranking differs from accepted reference")
        check(len(il)==187*52 and set(il.HydroID)==IDSET and not il.duplicated(["HydroID","predictor"]).any(),"Invalid indicator SHAP table")
        wide=il[il.predictor.isin(top)].pivot(index="HydroID",columns="predictor",values="SHAP_value").loc[y.index,top]
        check(np.isfinite(wide.to_numpy()).all(),"Invalid signed SHAP")
        maxabs=float(wide.abs().max().max());check(maxabs<=.30,"Fig6 color limit clips SHAP")
        out6=scores.join(wide.add_suffix("_SHAP"));write_index(out6,p/"Fig6_signed_SHAP_6indicators.csv")
        write(rank,p/"Fig6_indicator_SHAP_global_ranking.csv")
        st=pd.DataFrame([dict(source_value=i,display_name=k,current_formal_color=RIVER_COLORS[k]) for k,ids in RIVER_IDS.items() for i in ids])
        write(st,p/"Fig6_river_style_lookup.csv")
        qa["Fig6"]={"top6":top,"max_abs_shap":maxabs,"signed_color_limits":[-.30,.30]}
    qa["release_manifest_sha256"]=sha((ROOT/"MANIFEST.csv").read_bytes())
    qa["context_csv_sha256"]=sha((static/"Fig4_master_187.csv").read_bytes())
    qa["code_sha256"]={t.relative_to(BASE).as_posix():sha(t.read_bytes()) for t in sorted((BASE/"code").glob("*.py"))}
    qa["environment"]={"python":sys.version}
    for pkg in ["numpy","pandas","scipy","matplotlib","pillow","geopandas","shapely","rasterio","pyproj"]:
        try:qa["environment"][pkg]=version(pkg)
        except PackageNotFoundError:qa["environment"][pkg]="not installed"
    qa["scope"]="Fig3–6 numeric preparation; no model retraining or historical scientific-value reuse"
    (out/"Fig3_6_data_QA.json").write_text(json.dumps(qa,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("PASS: numerical tables for Fig3–6; integrated release reference")
    return out
