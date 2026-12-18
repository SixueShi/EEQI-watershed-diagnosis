"""Rebuild and render the four Stage-1 PCA biplots in the manuscript's Fig. S2 order."""
from pathlib import Path
import argparse
import json
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import f
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib import font_manager
from matplotlib import patheffects
from prepare_figS2 import prepare, ROOT

GREEN, ORANGE, PINK, RED, BLUE = "#009E73", "#E69F00", "#CC79A7", "#D73027", "#4575B4"
DRAIN = {"Huntai subbasin": ("Hun–Taizi River system", RED),
         "Liao river subbasin": ("Main Liao River system", BLUE)}
LAND = {"ES": ("Ecological space", GREEN), "PS": ("Production space", ORANGE),
        "LS": ("Living space", BLUE), "landscape": ("Landscape", PINK)}
DASH = {"Area metrics": "-", "Edge metrics": (0, (5, 2.2)), "Shape metrics": (0, (1, 2.1)),
        "Connectivity metrics": (0, (1, 1.5, 3, 1.5)), "Division metrics": (0, (2, 1.5, 3, 1.5)),
        "Aggregation metrics": (0, (2.6, 2))}
METRIC_TYPE = dict(AI="Aggregation metrics", ED="Edge metrics", IJI="Division metrics",
                   LPI="Area metrics", LSI="Shape metrics", MESH="Connectivity metrics",
                   PD="Division metrics", SPLIT="Division metrics")
CATEGORY = {
    "ecology": {k: "Ecosystem service function" for k in ("Bio", "C_Sin", "C_Sto", "HQ", "SC", "WC", "WY")},
    "environment": {**dict.fromkeys(("TN", "TP"), "Hydrological process"),
                    **dict.fromkeys(("CO", "NO2", "O3", "PM10", "SO2", "PM2.5"), "Atmosphere process"),
                    **dict.fromkeys(("As", "Cd", "Cr", "Cu", "Hg", "Ni", "Pb", "Zn"), "Soil process")},
    "landscape": METRIC_TYPE,
    "social_economy": {**dict.fromkeys(("GDP", "GDPD"), "Economy"), **dict.fromkeys(("Pop", "Pop_den"), "Population"),
                       **dict.fromkeys(("ANL", "BLP", "HNLA", "TD", "TNL"), "Construction")}
}
CATCOLOR = {"Ecosystem service function": GREEN, "Hydrological process": GREEN,
            "Atmosphere process": ORANGE, "Soil process": PINK, "Economy": ORANGE,
            "Population": GREEN, "Construction": PINK}
ORDER = ("ecology", "environment", "landscape", "social_economy")
TITLES = {"ecology": "Ecological functioning", "environment": "Environmental quality",
          "landscape": "Landscape metrics", "social_economy": "Socioeconomic activity"}
# Fixed label placements in score coordinates preserve the literal arrow endpoints.
# Labeled indicators can use a thin leader where labels are separated for legibility.
LABELS = {
    "ecology": dict(Bio=(-.35,-4.02), SC=(1.75,1.7), C_Sto=(2.28,.77), C_Sin=(2.76,.23),
                    HQ=(2.58,-.35), WY=(2.25,-.92), WC=(2.25,-1.65)),
    "environment": {"TN":(2.8,.42),"TP":(1.65,2.35),"O3":(2.62,1.49),"SO2":(3.85,-.25),
                    "PM10":(4.42,-.81),"PM2.5":(4.42,-1.37),"NO2":(3.2,-2.01),"CO":(.75,-3.7),
                    "Ni":(-2.36,-.63),"Cd":(-1.8,-1.29),"Cr":(-.66,-1.66),"As":(-.42,-2.67),
                    "Pb":(-2.2,-2.06),"Zn":(-2.18,-2.76),"Hg":(1.4,-2.33),"Cu":(1.48,-2.89)},
    "landscape": dict(MESH=(3.43,1.25), SPLIT=(3.55,-.12), LPI=(3.43,-.64), AI=(2.88,-1.39),
                      IJI=(.43,-1.68), LSI=(1.68,-3.49), PD=(-1.85,-3.02), ED=(-1.37,-4.29)),
    "social_economy": dict(Pop=(-1.5,2.65), GDP=(-3.0,2.02), TNL=(-.32,1.72), HNLA=(-2.65,.8),
                           Pop_den=(-3.1,-.31), ANL=(-2.52,-.86), GDPD=(-2.63,-1.4), BLP=(-2.46,-1.97), TD=(-.73,-2.35))
}
LIMITS = {
    "ecology": ((-6.35,8.5),(-4.43,3.65),[-4,0,4,8],[-4,-2,0,2]),
    "environment": ((-8.1,10.1),(-5.58,5.38),[-5,0,5,10],[-5,-2.5,0,2.5,5]),
    "landscape": ((-5.9,4.55),(-5.45,4.25),[-4,-2,0,2,4],[-5,-2.5,0,2.5]),
    "social_economy": ((-10.2,8.1),(-4.05,3.45),[-5,0,5],[-4,-2,0,2])
}
def compare(source):
    reference=ROOT/"figures/reference/FigS2"
    a=sorted(source.glob("*.csv")); b=sorted(reference.glob("*.csv"))
    if [p.name for p in a]!=[p.name for p in b] or len(a)!=13: raise ValueError("PCA table inventory differs")
    maxerr=0.
    for new,old in zip(a,b):
        x,y=pd.read_csv(new),pd.read_csv(old)
        pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-10,rtol=0)
        for k in x.select_dtypes(include="number"):
            maxerr=max(maxerr,float(np.max(np.abs(x[k]-y[k]))))
    return maxerr

def make_ellipse(xy):
    # ggplot2 stat_ellipse(type="norm", level=.95): sample covariance and F radius.
    mean=xy.mean(axis=0); cov=np.cov(xy,rowvar=False,ddof=1); n=len(xy)
    radius=np.sqrt(2*f.ppf(.95,2,n-1))
    angle=np.linspace(0,2*np.pi,361)
    unit=np.column_stack((np.cos(angle),np.sin(angle)))
    vertices=mean+radius*unit@np.linalg.cholesky(cov).T
    distances=np.einsum("ij,jk,ik->i",vertices-mean,np.linalg.inv(cov),vertices-mean)
    np.testing.assert_allclose(distances,radius**2,atol=1e-10,rtol=0)
    return vertices,mean,cov,radius

def draw_legend(ax,module):
    ax.set_axis_off()
    landscape=module=="landscape"
    categories=list(DASH) if landscape else list(dict.fromkeys(CATEGORY[module].values()))
    groups=LAND if landscape else DRAIN
    # Titles, rows and a group gap are centered vertically, like the original.
    step=.057; groupgap=.045
    size=(2+len(categories)+len(groups))*step+groupgap
    y=.5+size/2-step/2
    texts=[]
    def title(s,y):
        texts.append(ax.text(.015,y,s,va="center",ha="left",transform=ax.transAxes,
                             fontsize=13,fontweight="bold"))
    title(TITLES[module],y); y-=step
    for c in categories:
        col="black" if landscape else CATCOLOR[c]
        ax.plot([.02,.155],[y,y],transform=ax.transAxes,color=col,linewidth=1.5,
                linestyle=DASH[c] if landscape else "-",solid_capstyle="butt")
        ax.plot([.125,.155,.125],[y+.008,y,y-.008],transform=ax.transAxes,color=col,
                linewidth=1.5,solid_capstyle="round")
        # Wrap only the longest labels so the two plots remain aligned.
        label=c
        if c=="Ecosystem service function":label="Ecosystem service\nfunction"
        texts.append(ax.text(.19,y,label,va="center",ha="left",transform=ax.transAxes,fontsize=10.8))
        y-=step
    y-=groupgap
    title("Landscape patterns" if landscape else "Major drainage system",y);y-=step
    for g,(s,c) in groups.items():
        if not landscape:
            ax.add_patch(Rectangle((.025,y-.020),.105,.040,transform=ax.transAxes,
                                   color=c,alpha=.18,linewidth=0))
            ax.plot([.025,.13],[y,y],transform=ax.transAxes,color=c,linestyle=(0,(3,2)),linewidth=1.4)
        ax.scatter([.0775],[y],s=19,c=[c],alpha=.75 if landscape else .88,transform=ax.transAxes)
        texts.append(ax.text(.19,y,s,va="center",ha="left",transform=ax.transAxes,fontsize=10.8))
        y-=step
    return texts

def validate_artists(fig, text_by_ax, legend_by_ax):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    overlaps=[]
    for ax,items in text_by_ax.items():
        boxes=[(t.get_text(), (t.get_bbox_patch().get_window_extent(renderer) if t.get_bbox_patch() else t.get_window_extent(renderer)).expanded(1.02,1.04)) for t in items]
        for label,box in boxes:
            if not (ax.bbox.contains(box.x0,box.y0) and ax.bbox.contains(box.x1,box.y1)):
                overlaps.append(("plot text outside axes",label))
        for i,(a,b1) in enumerate(boxes):
            for b,b2 in boxes[i+1:]:
                if b1.overlaps(b2):overlaps.append(("plot label overlap",a,b))
    for ax,items in legend_by_ax.items():
        boxes=[(t.get_text(),t.get_window_extent(renderer)) for t in items]
        for label,box in boxes:
            if not (ax.bbox.contains(box.x0,box.y0) and ax.bbox.contains(box.x1,box.y1)):
                overlaps.append(("legend outside allocation",label))
        for i,(a,b1) in enumerate(boxes):
            for b,b2 in boxes[i+1:]:
                if b1.overlaps(b2):overlaps.append(("legend overlap",a,b))
    # Also check axis labels and tick labels fit the canvas.
    for ax in text_by_ax:
        for t in [ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
            box=t.get_window_extent(renderer)
            if not (fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1)):
                overlaps.append(("axis text outside canvas",t.get_text()))
    return overlaps

def render(source,out,dpi=600,preview=False):
    maxerr=compare(source)
    variance=pd.read_csv(source/"Stage1_retention_summary.csv").set_index("module")
    ids=set(pd.read_csv(ROOT/"data/01_SOURCE_DATA/subbasin_labels.csv").HydroID)
    assert len(ids)==187
    font="Liberation Sans"
    fontpaths={w: ROOT/"figures/fonts"/f"LiberationSans-{v}.ttf" for w,v in (("normal","Regular"),("bold","Bold"))}
    for fp in fontpaths.values(): font_manager.fontManager.addfont(str(fp))
    plt.rcParams.update({"font.family":font,"font.size":12,"axes.linewidth":1.15,
                        "axes.labelweight":"bold","pdf.fonttype":42,"svg.fonttype":"none",
                        "svg.hashsalt":"EEQI_FigS2_R14S2","axes.unicode_minus":True})
    fig=plt.figure(figsize=(14,14),facecolor="white",dpi=120)
    arrows=[];ellipses=[];label_records=[];panels=[]
    text_by_ax={};legend_by_ax={}
    for i,module in enumerate(ORDER):
        col=i%2; row=i//2;landscape=module=="landscape"
        ax=fig.add_axes([.057+.50*col,.557-.48*row,.266,.408])
        lax=fig.add_axes([.332+.50*col,.557-.48*row,.158,.408])
        legend_by_ax[lax]=draw_legend(lax,module)
        s=pd.read_csv(source/(module+"_PC1_PC2_scores.csv"))
        l=pd.read_csv(source/(module+"_loadings.csv")).set_index("indicator")
        key="Level" if landscape else "subbasin"; group=LAND if landscape else DRAIN
        assert set(s[key])==set(group) and set(l.index)==set(CATEGORY[module])
        assert set(s.HydroID)==ids and not s.duplicated(["HydroID",key]).any()
        if landscape:assert len(s)==748 and s.groupby(key).size().eq(187).all()
        else:
            assert len(s)==187 and not s.HydroID.duplicated().any()
            assert s[key].value_counts().to_dict()=={"Liao river subbasin":114,"Huntai subbasin":73}
        xy=s[["PC1","PC2"]].to_numpy()
        assert np.isfinite(xy).all()
        scale=(.75 if landscape else .8)*np.ptp(xy,axis=0).min()
        xlim,ylim,xticks,yticks=LIMITS[module]
        ax.set(xlim=xlim,ylim=ylim,xticks=xticks,yticks=yticks)
        ax.spines[["top","right"]].set_visible(False)
        ax.axhline(0,color="black",linewidth=1.55,zorder=2)
        ax.axvline(0,color="black",linewidth=1.55,zorder=2)
        for g,(label,c) in group.items():
            gxy=s.loc[s[key].eq(g),["PC1","PC2"]].to_numpy()
            verts,mean,cov,radius=make_ellipse(gxy)
            ax.add_patch(Polygon(verts,closed=True,facecolor=c,alpha=.15 if landscape else .18,
                                 edgecolor="none",zorder=1))
            ax.plot(verts[:,0],verts[:,1],color=c,linewidth=1.6,linestyle=(0,(4,4)),zorder=3)
            points=ax.scatter(gxy[:,0],gxy[:,1],s=17 if landscape else 20,alpha=.70 if landscape else .88,
                              c=c,edgecolors="none",zorder=4)
            np.testing.assert_allclose(points.get_offsets(),gxy,rtol=0,atol=1e-12)
            assert np.all(verts.min(axis=0)>[xlim[0],ylim[0]]) and np.all(verts.max(axis=0)<[xlim[1],ylim[1]])
            assert np.all(gxy.min(axis=0)>[xlim[0],ylim[0]]) and np.all(gxy.max(axis=0)<[xlim[1],ylim[1]])
            ellipses.append(dict(module=module,group=g,n=len(gxy),center_PC1=mean[0],center_PC2=mean[1],
                                 cov_PC1_PC1=cov[0,0],cov_PC1_PC2=cov[0,1],cov_PC2_PC2=cov[1,1],
                                 level=.95,radius=radius,distribution="normal_F"))
        texts=[]
        for indicator,t in CATEGORY[module].items():
            ll=l.loc[indicator,["PC1","PC2"]].to_numpy(dtype=float); endpoint=ll*scale
            c="black" if landscape else CATCOLOR[t]; xx,yy=LABELS[module][indicator]
            # Draw a true loading arrow, then an optional thin leader indicating its label.
            patch=FancyArrowPatch((0,0),tuple(endpoint),arrowstyle="->",mutation_scale=12.5,
                                  color=c,linestyle=DASH[t] if landscape else "-",
                                  linewidth=1.65,shrinkA=0,shrinkB=0,zorder=5)
            ax.add_patch(patch)
            if np.linalg.norm((np.array([xx,yy])-endpoint)/np.array([np.ptp(xlim),np.ptp(ylim)]))>.033:
                ax.plot([endpoint[0],xx],[endpoint[1],yy],color=c,alpha=.65,linewidth=.65,zorder=5)
            texts.append(ax.text(xx,yy,indicator,ha="center",va="center",fontsize=11.5,
                                 color=c,zorder=7,path_effects=[patheffects.withStroke(linewidth=1.8,foreground="white",alpha=.85)]))
            arrows.append(dict(module=module,indicator=indicator,category=t,loading_PC1=ll[0],loading_PC2=ll[1],
                               arrow_scale=scale,arrow_PC1=endpoint[0],arrow_PC2=endpoint[1]))
            label_records.append(dict(module=module,label=indicator,label_type="loading",PC1=xx,PC2=yy))
        if landscape:
            for g,(label,c) in group.items():
                center=s.loc[s[key].eq(g),["PC1","PC2"]].mean().to_numpy()
                texts.append(ax.text(*center,label,ha="center",va="center",color="white",
                                     fontsize=10.8,fontweight="bold",zorder=9,
                                     bbox=dict(boxstyle="round,pad=.18",facecolor=c,edgecolor="none",alpha=.95)))
                label_records.append(dict(module=module,label=label,label_type="group_centroid",
                                          PC1=center[0],PC2=center[1]))
        text_by_ax[ax]=texts
        vv=variance.loc[module]
        ax.set_xlabel(f"PC1 ({vv.PC1_percent:.1f}%)",fontsize=14,labelpad=5)
        ax.set_ylabel(f"PC2 ({vv.PC2_percent:.1f}%)",fontsize=14,labelpad=6)
        ax.tick_params(labelsize=11.5,direction="out",length=3.5,width=1.05)
        panels.append(dict(module=module,points=len(s),arrows=len(l),groups=len(group),
                           PC1_percent=vv.PC1_percent,PC2_percent=vv.PC2_percent))
    from matplotlib.text import Text
    for t in fig.findobj(match=Text):
        original=t.get_fontproperties()
        props=original.copy()
        props.set_file(str(fontpaths["bold" if original.get_weight() in ("bold","heavy",700,800,900) else "normal"]))
        t.set_fontproperties(props)
    overlaps=validate_artists(fig,text_by_ax,legend_by_ax)
    if overlaps:
        if preview:
            fig.savefig(out/"layout_debug.png",dpi=120)
        raise ValueError(f"Layout QA: {overlaps}")
    pd.DataFrame(arrows).to_csv(out/"FigS2_arrow_coordinates.csv",index=False)
    pd.DataFrame(ellipses).to_csv(out/"FigS2_ellipse_parameters.csv",index=False)
    pd.DataFrame(label_records).to_csv(out/"FigS2_label_positions.csv",index=False)
    qa=dict(status="PASS",reference_tables=13,max_numeric_abs_difference=maxerr,panels=panels,
            total_points=sum(p["points"] for p in panels),total_arrows=len(arrows),total_ellipses=len(ellipses),
            layout_label_overlap_count=len(overlaps),font=font,dpi=dpi,
            python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
            scipy=scipy.__version__,matplotlib=matplotlib.__version__,
            ellipse_method="Normal data ellipse, sample covariance, sqrt(2*F(0.95,2,n-1)); not a confidence interval for the mean",
            pc_direction="All retained PCs aligned with frozen orientations; PC1/PC2 drawn unchanged")
    assert qa["total_points"]==1309 and qa["total_arrows"]==40 and qa["total_ellipses"]==10
    fig.savefig(out/f"FigS2_final_{dpi}dpi.png",dpi=dpi,facecolor="white")
    if not preview:
        fig.savefig(out/"FigS2_final.pdf",metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(out/"FigS2_final.svg",metadata={"Date":None})
    plt.close(fig)
    (out/"FigS2_QA.json").write_text(json.dumps(qa,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("PASS Fig. S2: four panels; 13 verified source tables; 40 loading arrows; 10 ellipses; layout QA passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--dpi",type=int,default=600)
    p.add_argument("--preview",action="store_true",help="PNG only, plus debug image if layout QA fails")
    a=p.parse_args()
    if a.dpi<=0:raise ValueError("Positive dpi required")
    out=a.out.resolve()
    if out.exists() or ROOT==out or ROOT in out.parents:raise ValueError("Choose a new external output directory")
    out.mkdir(parents=True)
    source=out/"source_tables"; prepare(source)
    render(source,out,a.dpi,a.preview)
if __name__=="__main__":main()
