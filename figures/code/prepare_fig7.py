"""Build Fig7 inputs from the accepted final reference, not old plot data."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

PANELS = ["C_Sin", "C_Sto", "ES_PD", "PS_AI", "ES_LPI", "PS_LPI"]
FIG6_SHA = "89372f502e51a5da21edc607bb180d5e63cb392c4517a589acc9443f4d8a6dee"
SHAP_DIR = "results/08_SHAP/indicator_model_no_coordinate/"

def digest(b): return hashlib.sha256(b).hexdigest()
def require(condition, message):
    if not condition: raise ValueError(message)

def prepare(reference, fig6_input, out):
    out.mkdir(parents=True, exist_ok=True)
    require(digest(fig6_input.read_bytes()) == FIG6_SHA, "Fig6 frozen source SHA256 mismatch")
    if True:
        def read(rel):return pd.read_csv(reference/rel)
        ranks=read(SHAP_DIR+"04_no_coordinate_SHAP_global_ranking.csv").sort_values("rank")
        shap=read(SHAP_DIR+"03_no_coordinate_SHAP_long.csv")
        ecology=read("data/02_PROCESSED_INDICATORS/ecological_functioning/Ecology.csv")
        landscape=read("data/02_PROCESSED_INDICATORS/landscape/landscape_all.csv")
        eeqi=read("results/04_EEQI_FINAL/EEQI_min_max_byHydroID.csv").rename(columns={"EEQI_min_max":"EEQI"})
    require(ranks.head(6).predictor.tolist()==PANELS, "Top-six order differs from the reference")
    require(len(eeqi)==187 and eeqi.HydroID.is_unique and np.isfinite(eeqi.EEQI).all(), "EEQI keys or values invalid")
    ids=set(eeqi.HydroID)
    require(len(ecology)==187 and set(ecology.HydroID)==ids and ecology.HydroID.is_unique, "Ecology keys invalid")
    landscape.columns=landscape.columns.str.strip()
    require(len(landscape)==748 and set(landscape.Level)=={"ES","PS","LS","landscape"} and not landscape.duplicated(["HydroID","Level"]).any(), "Landscape scope invalid")
    require(all(set(d.HydroID)==ids for _,d in landscape.groupby("Level")), "Landscape HydroID support differs")
    fig6=pd.read_csv(fig6_input)
    require(len(fig6)==187 and fig6.HydroID.is_unique and set(fig6.HydroID)==ids, "Fig6 keys invalid")
    fig6=fig6.set_index("HydroID").sort_index()
    max_eeqi=float(np.max(np.abs(eeqi.set_index("HydroID").sort_index().EEQI-fig6.EEQI)))
    require(max_eeqi<=1e-12, "Fig6 EEQI differs")
    tables=[]; mappings=[]
    for rank,p in enumerate(PANELS,1):
        if p in ["C_Sin","C_Sto"]:
            source=ecology; metric=p; subset=ecology; log=True; direction=1
            scope="Ecology.csv: 187 subwatersheds"
        else:
            level,metric=p.split("_",1)
            source=landscape; subset=landscape.loc[landscape.Level==level]
            log=metric in {"PD","LPI"}; direction=-1 if metric=="PD" else 1
            scope="landscape_all.csv: 748 rows / four levels"
        raw_all=source[metric].to_numpy(float)
        require(np.isfinite(raw_all).all() and (not log or np.all(raw_all>-1)), f"{p}: invalid normalization source")
        tr=np.log1p if log else lambda a:a
        low=float(tr(raw_all).min()); high=float(tr(raw_all).max())
        require(high>low, f"{p}: degenerate transform")
        d=shap.loc[shap.predictor==p].merge(subset[["HydroID",metric]].rename(columns={metric:"raw_value"}),on="HydroID",validate="one_to_one").merge(eeqi,on="HydroID",validate="one_to_one").sort_values("HydroID")
        require(len(d)==187 and set(d.HydroID)==ids, f"{p}: incomplete points")
        require(d.was_imputed.astype(str).str.lower().eq("false").all(), f"{p}: imputed value present")
        require(np.isfinite(d[["raw_value","model_value","original_value","SHAP_value","abs_SHAP","EEQI"]]).all().all(), f"{p}: non-finite data")
        normalized=(tr(d.raw_value)-low)/(high-low)
        if direction==-1: normalized=1-normalized
        err=float(np.max(np.abs(normalized-d.model_value)))
        require(err<=1e-12 and np.max(np.abs(d.original_value-d.model_value))<=1e-12, f"{p}: transform mismatch")
        inv= np.expm1 if log else lambda a:a
        back=inv(low+(d.model_value if direction==1 else 1-d.model_value)*(high-low))
        inverse_err=float(np.max(np.abs(back-d.raw_value)))
        require(inverse_err<=1e-8, f"{p}: inverse mismatch")
        fig6_err=float(np.max(np.abs(d.set_index("HydroID").SHAP_value-fig6[p+"_SHAP"])))
        require(fig6_err<=1e-12, f"{p}: Fig6 SHAP differs")
        require(np.max(np.abs(np.abs(d.SHAP_value)-d.abs_SHAP))<=1e-12, f"{p}: absolute SHAP differs")
        share=float(ranks.loc[ranks.predictor==p,"global_share_percent"].iloc[0])
        require(abs(d.abs_SHAP.mean()-float(ranks.loc[ranks.predictor==p,"mean_abs_SHAP"].iloc[0]))<=1e-12,f"{p}: ranking mean differs")
        tables.append(pd.DataFrame({"HydroID":d.HydroID,"indicator":p,"original_value":d.raw_value,"normalized_value":d.model_value,"signed_SHAP":d.SHAP_value,"abs_SHAP":d.abs_SHAP,"EEQI":d.EEQI}))
        mappings.append(dict(rank=rank,indicator=p,scope=scope,transform="log1p" if log else "identity",direction=direction,transformed_min=low,transformed_max=high,observed_raw_min=float(d.raw_value.min()),observed_raw_max=float(d.raw_value.max()),observed_normalized_min=float(d.model_value.min()),observed_normalized_max=float(d.model_value.max()),display_conversion="divide by 0.09" if p=="C_Sto" else "identity",display_unit={"C_Sin":"unconfirmed; original values","C_Sto":"Mg C ha^-1","ES_PD":"patches / 100 ha"}.get(p,"%"),max_normalization_error=err,max_inverse_error=inverse_err,max_Fig6_SHAP_difference=fig6_err,global_share_percent=share))
    pts=pd.concat(tables,ignore_index=True)
    require(len(pts)==1122 and not pts.duplicated(["indicator","HydroID"]).any(),"Point key mismatch")
    pts.to_csv(out/"Fig7_dependence_long_with_raw.csv",index=False,float_format="%.17g")
    pd.DataFrame(mappings).to_csv(out/"Fig7_normalization_mapping.csv",index=False,float_format="%.17g")
    ranks.head(6).to_csv(out/"Fig7_top6_ranking.csv",index=False,float_format="%.17g")
    qa={"status":"PASS_DATA_PREPARATION","release_manifest_sha256":digest((reference/"MANIFEST.csv").read_bytes()),"fig6_source_sha256":FIG6_SHA,"max_Fig6_EEQI_difference":max_eeqi,"indicators":PANELS,"points":1122,"subwatersheds":187,"imputed_points":0,"total_top6_share_percent":sum(a["global_share_percent"] for a in mappings),"max_normalization_error":max(a["max_normalization_error"] for a in mappings),"max_inverse_error":max(a["max_inverse_error"] for a in mappings),"max_Fig6_SHAP_difference":max(a["max_Fig6_SHAP_difference"] for a in mappings),"C_Sin_unit":"UNCONFIRMED; plot original values without physical unit","LOESS_status":"PENDING_LOCAL_R"}
    (out/"Fig7_data_QA.json").write_text(json.dumps(qa,indent=2)+"\n",encoding="utf-8")
    return qa

def inverse_curves(inputs):
    c=pd.read_csv(inputs/"Fig7_smooth_curves_normalized.csv")
    m=pd.read_csv(inputs/"Fig7_normalization_mapping.csv").set_index("indicator")
    require(len(c)==1500 and set(c.indicator)==set(PANELS),"LOESS rows or panels differ")
    parts=[]
    for p in PANELS:
        d=c.loc[c.indicator==p].copy().sort_values("x_normalized"); row=m.loc[p]
        grid=np.linspace(row.observed_normalized_min,row.observed_normalized_max,250)
        require(len(d)==250 and np.allclose(d.x_normalized,grid,rtol=0,atol=1e-12),"Invalid LOESS grid "+p)
        require(np.isfinite(d[["fitted_SHAP","fitted_lower","fitted_upper","standard_error","df"]]).all().all(),"Invalid LOESS values "+p)
        require((d.fitted_lower<=d.fitted_SHAP).all() and (d.fitted_SHAP<=d.fitted_upper).all() and (d.standard_error>=0).all() and (d.df>0).all(),"Invalid confidence bounds "+p)
        require(d.method.eq("LOESS").all() and d.formula.eq("signed_SHAP ~ normalized_value").all() and d.n_fitted.eq(187).all() and d.span.eq(.75).all() and d.degree.eq(2).all() and d.family.eq("gaussian").all() and d.surface.eq("interpolate").all() and d.confidence_level.eq(.95).all(), "LOESS parameters differ "+p)
        x=d.x_normalized if row.direction==1 else 1-d.x_normalized
        t=row.transformed_min+x*(row.transformed_max-row.transformed_min)
        d["original_x"]=np.expm1(t) if row["transform"]=="log1p" else t
        require(abs(d.original_x.min()-row.observed_raw_min)<=1e-8 and abs(d.original_x.max()-row.observed_raw_max)<=1e-8,"Inverse support mismatch "+p)
        d=d.rename(columns={"fitted_SHAP":"smooth_SHAP","fitted_lower":"CI_lower","fitted_upper":"CI_upper"})
        parts.append(d)
    pd.concat(parts).to_csv(inputs/"Fig7_smooth_curves_with_raw.csv",index=False,float_format="%.17g")
