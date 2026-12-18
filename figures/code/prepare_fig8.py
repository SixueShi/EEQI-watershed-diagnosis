"""Prepare Figure 8 only from accepted final result files; never alter inputs."""
import argparse, csv, hashlib, json, sqlite3, shutil
from pathlib import Path
import numpy as np
import pandas as pd

CONTEXTS = ["Water-source conservation","Soil and water conservation","Biodiversity conservation","Windbreak and sand fixation","Non-ECR"]
CLASSES = ["Landscape configuration","Ecological functioning","Environmental quality","Socioeconomic activity","Cross-boundary","Undefined"]
IDS = set(range(1,190))-{74,184}
def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p):
    with open(p,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def valid_ids(d):
    require(len(d)==187 and set(d.HydroID)==IDS and d.HydroID.is_unique,"Unexpected formal HydroID set")
def bools(s):
    a=s.astype(str).str.lower()
    require(a.isin(["true","false","1","0"]).all(),"Invalid logical field")
    return a.isin(["true","1"])
def near(x,y,desc):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-12,equal_nan=True,err_msg=desc)
def attrs(path):
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as c:
        t=c.execute("select table_name from gpkg_contents where data_type='features'").fetchone()[0]
        require(t.replace("_","").isalnum(),"Unexpected geopackage table")
        return pd.read_sql_query(f'SELECT HydroID, final_conservation_context, display_context_v43, display_unit_id_v43 FROM "{t}"',c)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",required=True,type=Path); p.add_argument("--geometry-dir",type=Path); p.add_argument("--out",required=True,type=Path)
    a=p.parse_args(); out=a.out.resolve()
    require(not out.exists(),"Output must be a new directory")
    require(a.reference.resolve()!=out and a.reference.resolve() not in out.parents,"Output outside release")
    out.mkdir(parents=True); inp=out/"inputs"; inp.mkdir(); geom=out/"geometry"; geom.mkdir()
    root=a.reference.resolve()
    require(root!=out and root not in out.parents,"Output outside release")
    if True:
        def ref(name): return pd.read_csv(root/"results"/name,encoding="utf-8-sig")
        e=ref("10_ECR_ANALYSIS/01_ECR_diagnostic_merged_187.csv")
        q=ref("04_EEQI_FINAL/EEQI_min_max_byHydroID.csv")
        u=ref("05_SPATIAL_CONTEXT/05_cumulative_upstream_U1.csv")
        shap=ref("08_SHAP/indicator_model_no_coordinate/03_no_coordinate_SHAP_long.csv")
        sr=ref("10_ECR_ANALYSIS/06_relative_cross_boundary_group_summary.csv")
        sa=ref("10_ECR_ANALYSIS/09_absolute_cross_boundary_group_summary.csv")
        sc=ref("10_ECR_ANALYSIS/12_neighborhood_upstream_composition_descriptive.csv")
    for d in [e,q,u]: valid_ids(d)
    d=e.merge(q,on="HydroID",validate="1:1").merge(u[["HydroID","n_upstream_ancestors","structural_upstream_NA"]],on="HydroID",validate="1:1").sort_values("HydroID")
    d["is_headwater"]=bools(d.is_headwater)
    require((d.is_headwater==(d.n_upstream_ancestors==0)).all() and (d.is_headwater==bools(d.structural_upstream_NA)).all(),"Headwater predicate mismatch")
    require(d.is_headwater.sum()==97,"Unexpected headwater count")
    require(np.isfinite(d.EEQI_min_max).all(),"Nonfinite EEQI")
    near(d.cross_boundary_negative,d.neighborhood_negative+d.upstream_negative.fillna(0),"Absolute cross-boundary identity")
    near(d.total_negative_attribution,d.cross_boundary_negative+d.focal_negative_total,"Total identity")
    near(d.cross_boundary_relative_share,d.cross_boundary_negative/d.total_negative_attribution.replace(0,np.nan),"Relative share identity")
    require(d.cross_boundary_negative.between(0,.075).all(),"Absolute value outside color scale")
    require(d.cross_boundary_relative_share.dropna().between(0,1).all(),"Invalid relative share")
    d["final_conservation_context"]=d.ECR_context; require(d.ECR_context.value_counts().reindex(CONTEXTS).tolist()==[49,81,26,15,16],"Unexpected contexts")
    d["dominant_constraint_class"]=d.dominant_diagnostic_profile.replace({"Cross-boundary dominant":"Cross-boundary"})
    require(set(d.dominant_constraint_class)==set(CLASSES),"Unexpected diagnostic labels")
    require(d.dominant_constraint_class.value_counts().reindex(CLASSES).tolist()==[36,110,2,7,23,9],"Unexpected constraint counts")
    d["absolute_cross_boundary_negative_SHAP"]=d.cross_boundary_negative
    d["relative_cross_boundary_share"]=d.cross_boundary_relative_share
    d["has_upstream_support"]=~d.is_headwater
    d["headwater_status"]=np.where(d.is_headwater,"Headwater","Non-headwater")
    d["conservation_context"]=d.ECR_context
    require(len(shap)==187*52 and set(shap.HydroID)==IDS and not shap.duplicated(["HydroID","predictor"]).any(),"Indicator SHAP matrix mismatch")
    require(shap.predictor.nunique()==52 and (shap.groupby("HydroID").size()==52).all() and shap.spatial_context.eq("local").all() and np.isfinite(shap.SHAP_value).all(),"Indicator source contract mismatch")
    sh=shap.sort_values(["HydroID","SHAP_value","predictor"])
    rank=sh.groupby("HydroID").cumcount(); top=sh[rank==0].copy(); second=sh[rank==1]
    require((top.SHAP_value<0).all() and ((second.SHAP_value.to_numpy()-top.SHAP_value.to_numpy())>1e-12).all(),"No negative minimum or tie")
    ind=top[["HydroID","predictor","SHAP_value"]].rename(columns={"predictor":"dominant_negative_indicator","SHAP_value":"minimum_signed_SHAP"})
    freq=ind.dominant_negative_indicator.value_counts()
    ind["recommended_map_group"]=ind.dominant_negative_indicator.map(lambda x:x if freq[x]>=2 else "Other indicators")
    order=sorted(freq[freq>=2].index,key=lambda x:(-freq[x],x))+["Other indicators"]
    require(ind.recommended_map_group.value_counts().reindex(order).sum()==187,"Indicator group reconciliation")
    require(freq["C_Sin"]==139 and (freq==1).sum()==6,"Unexpected indicator frequency")
    ind.to_csv(inp/"Fig8_indicator_187.csv",index=False)
    pd.DataFrame({"indicator":freq.index,"count":freq.values}).to_csv(inp/"Fig8_indicator_exact_counts.csv",index=False)
    fields=["HydroID","final_conservation_context","EEQI_min_max","dominant_constraint_class","absolute_cross_boundary_negative_SHAP","relative_cross_boundary_share","neighborhood_negative","upstream_negative","has_upstream_support","n_upstream_ancestors","is_headwater","total_negative_attribution"]
    d[fields].to_csv(inp/"Fig8_formal_187.csv",index=False)
    cs=d.groupby("ECR_context").EEQI_min_max.agg(n="size",mean_EEQI="mean").reindex(CONTEXTS)
    horder=cs.iloc[:4].mean_EEQI.sort_values(ascending=False).index.tolist()
    cs["height_rank"]=pd.Series({c:i+1 for i,c in enumerate(horder)})
    cs["rank_height"]=pd.Series(dict(zip(horder,[16,10.4,7.2,4])))
    cs.to_csv(inp/"Fig8_context_summary.csv")
    ct=pd.crosstab(d.ECR_context,d.dominant_constraint_class).reindex(index=CONTEXTS,columns=CLASSES,fill_value=0)
    ct.to_csv(inp/"Fig8d_constraint_counts.csv")
    ei=d[["HydroID","ECR_context"]].merge(ind,on="HydroID",validate="1:1")
    pd.crosstab(ei.ECR_context,ei.recommended_map_group).reindex(index=CONTEXTS,columns=order,fill_value=0).to_csv(inp/"Fig8e_indicator_counts.csv")
    nh=d[~d.is_headwater].copy(); hw=d[d.is_headwater].copy(); plotcols=["HydroID","conservation_context","headwater_status","has_upstream_support","n_upstream_ancestors","relative_cross_boundary_share","absolute_cross_boundary_negative_SHAP"]
    nh[plotcols].to_csv(inp/"Fig8f_nonheadwater_universe.csv",index=False)
    nhw=nh.dropna(subset=plotcols); hwp=hw.dropna(subset=plotcols)
    require(len(nhw)==89 and len(hwp)==89,"Unexpected paired plot population")
    nhw[plotcols].to_csv(inp/"Fig8f_nonheadwater_plot.csv",index=False)
    hwp[plotcols].to_csv(inp/"Fig8f_headwater_background.csv",index=False)
    d[~d.HydroID.isin(set(nhw.HydroID)|set(hwp.HydroID))][plotcols+["total_negative_attribution"]].to_csv(inp/"Fig8f_omitted_from_scatter.csv",index=False)
    source=nh[nh.cross_boundary_negative>0].copy()
    require(len(source)==88,"Unexpected positive cross-boundary denominator")
    near(source.neighborhood_share+source.upstream_share,np.ones(len(source)),"Source shares")
    near(source.neighborhood_share,source.neighborhood_negative/source.cross_boundary_negative,"Neighborhood share")
    near(source.upstream_share,source.upstream_negative/source.cross_boundary_negative,"Upstream share")
    source[["HydroID","ECR_context","cross_boundary_negative","neighborhood_share","upstream_share"]].to_csv(inp/"Fig8f_source_composition_rows.csv",index=False)
    stats=[]; comp=[]
    for c in CONTEXTS:
        x=nh[nh.ECR_context==c]; y=source[source.ECR_context==c]
        r=x.cross_boundary_relative_share.dropna(); b=x.cross_boundary_negative.dropna()
        for vec, tab in [(r,sr),(b,sa)]:
            t=tab.set_index("ECR_context").loc[c]
            near([len(x),len(vec),vec.mean(),vec.std(),vec.median(),vec.quantile(.25),vec.quantile(.75),vec.min(),vec.max()],t[["n_total","n_valid","mean","sd","median","q25","q75","min","max"]].astype(float),"Frozen marginal stats "+c)
        t=sc.set_index("ECR_context").loc[c]
        near([len(x),len(y),y.neighborhood_share.median(),y.upstream_share.median()],t[["n_nonheadwaters","n_with_cross_boundary_signal","median_neighborhood_share","median_upstream_share"]].astype(float),"Frozen source composition "+c)
        stats.append(dict(context=c,n=len(x),n_relative=len(r),n_absolute=len(b),n_pair=len(x.dropna(subset=plotcols)),median_relative_cross_boundary_share_pct=100*r.median(),Q1_relative_cross_boundary_share_pct=100*r.quantile(.25),Q3_relative_cross_boundary_share_pct=100*r.quantile(.75),median_absolute_cross_boundary_negative_SHAP=b.median(),Q1_absolute_cross_boundary_negative_SHAP=b.quantile(.25),Q3_absolute_cross_boundary_negative_SHAP=b.quantile(.75)))
        comp.append(dict(final_conservation_context=c,n_nonheadwaters=len(x),n_with_cross_boundary_signal=len(y),median_neighborhood_share=y.neighborhood_share.median(),median_upstream_share=y.upstream_share.median()))
    pd.DataFrame(stats).to_csv(inp/"Fig8f_context_summary.csv",index=False)
    pd.DataFrame(comp).to_csv(inp/"Fig8f_source_composition_summary.csv",index=False)
    if a.geometry_dir is not None:
        contract=pd.read_csv(root/"figures/contracts/Fig8_external_geometry.csv")
        for r in contract.itertuples(index=False):
            src=a.geometry_dir/r.file
            require(src.is_file() and src.stat().st_size==r.size and file_sha(src)==r.sha256,"External geometry mismatch: "+r.file)
            shutil.copy2(src,geom/r.file)
        contract.to_csv(inp/"geometry_provenance.csv",index=False)
        g=attrs(geom/"Fig8_AB_display_units_V43.gpkg")
        require(len(g)==189 and set(g.HydroID)==IDS and g.display_unit_id_v43.is_unique and g.groupby("HydroID").final_conservation_context.nunique().eq(1).all(),"Historical geometry scope mismatch")
        check=g.drop_duplicates("HydroID").merge(d,on="HydroID",suffixes=("_old","_new"),validate="1:1")
        require(check.final_conservation_context_old.eq(check.final_conservation_context_new).all(),"Formal ECR assignment changed, old geometry unsafe")
        h=attrs(geom/"HydroID136_display_full_partition_V44_1.gpkg")
        require(len(h)==2 and h.HydroID.eq(136).all() and h.final_conservation_context.eq(d.loc[d.HydroID==136,"ECR_context"].iloc[0]).all(),"H136 partition contract mismatch")
    result=dict(status="PASS_NUMERICAL_PREPARATION",release_manifest_sha256=file_sha(root/"MANIFEST.csv"),geometry_verified=a.geometry_dir is not None,formal=187,display_units_planned=190,headwater=97,headwater_plot=89,nonheadwater=90,nonheadwater_plot=89,nonheadwater_relative_valid=89,nonheadwater_absolute_valid=90,source_composition_valid=88,indicator_groups=order,height_order=horder,absolute_max=float(d.cross_boundary_negative.max()),plot_render="PENDING")
    (out/"PREPARATION_QA.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
