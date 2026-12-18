"""R12C FIX1: layout-only assembly from the authenticated R12C SVG.
Requires pandas, numpy, matplotlib, Pillow. No GIS, R or model training.
"""
from __future__ import annotations
import argparse, base64, csv, hashlib, io, json, sys
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import xml.etree.ElementTree as ET

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import PathCollection
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from PIL import Image
import fig8_statistical_panels as p

HERE = Path(__file__).resolve().parent
TITLES = {
    "a": "Dominant negative constraint class",
    "b": "Dominant negative constraint indicator",
    "c": "Absolute cross-boundary negative SHAP",
}
RAW_NAMES = {"a":"Task2_a_fragment_depth.png","b":"Task2_c_fragment_depth.png","c":"Task2_b_fragment_depth.png"}
SVG_NS = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def extract_maps(svg):
    """Locate embedded maps by panel title within the matching SVG axes.
    Matplotlib interpolation='none' embeds the actual cropped RGBA arrays.
    Do not rasterize the full SVG, so no old labels enter the new assembly.
    """
    root=ET.parse(svg).getroot()
    parent={c:g for g in root.iter() for c in g}
    maps={}
    for node in root.iter(SVG_NS+"image"):
        g=node
        while g in parent:
            g=parent[g]
            if g.get("id","").startswith("axes_"): break
        else: continue
        labels=["".join(t.itertext()).strip() for t in g.iter(SVG_NS+"text")]
        match=[k for k,title in TITLES.items()
               if any(x.startswith("("+k+")") and title in x for x in labels)]
        if not match: continue
        if len(match)!=1 or match[0] in maps:
            raise RuntimeError("Ambiguous SVG map identity")
        href=node.get(HREF,node.get("href",""))
        if not href.startswith("data:image/png;base64,"):
            raise RuntimeError("Expected self-contained embedded PNG in accepted SVG")
        with Image.open(io.BytesIO(base64.b64decode(href.split(",",1)[1]))) as im:
            maps[match[0]]=np.asarray(im.convert("RGBA")).copy()
    if set(maps)!={"a","b","c"} or any(a.shape[0]<1000 or a.shape[1]<1000 for a in maps.values()):
        raise RuntimeError("Missing original-resolution SVG map panels")
    if len({a.shape for a in maps.values()})!=1:
        raise RuntimeError("Unequal spatial map crop dimensions; inspect source SVG")
    return maps

def map_checks(maps,source):
    a=pd.read_csv(source/"figures"/"callout_anchor_QA.csv").query("crop_pad == 12").copy()
    if len(a)!=4 or set(a.context)!=set(p.ECR_ORDER):
        raise RuntimeError("Anchor scope changed")
    # All four anchors share the same original cropped map pixel origin.
    h,w=maps["b"].shape[:2]
    ox=a.pixel_x+0.5-a.x_fraction*w
    oy=a.pixel_y+0.5-(1-a.y_fraction)*h
    if np.ptp(ox)>1e-6 or np.ptp(oy)>1e-6 or abs(ox.mean()-round(ox.mean()))>1e-6 or abs(oy.mean()-round(oy.mean()))>1e-6:
        raise RuntimeError("SVG indicator map dimensions inconsistent with all accepted anchors")
    out={}
    for key,img in maps.items():
        raw=source/"figures"/RAW_NAMES[key]
        if raw.is_file():
            with Image.open(raw) as im:
                cropped=p.crop_panel_rgba(np.asarray(im.convert("RGBA")),pad=12)
            if cropped.shape!=img.shape or not np.array_equal(cropped[...,3],img[...,3]):
                raise RuntimeError(f"SVG map / archived raw map alpha or dimensions differ: {key}")
            mask=img[...,3]>0
            if not np.array_equal(cropped[mask],img[mask]):
                raise RuntimeError(f"SVG map / archived raw map visible pixels differ: {key}")
            out[key]={"raw_name":raw.name,"raw_sha256":sha(raw),
                      "raw_crop_visible_equals_svg":True,"raw_crop_equals_svg":bool(np.array_equal(cropped,img))}
        else:
            out[key]={"raw_name":RAW_NAMES[key],"raw_crop_equals_svg":"not available; accepted SVG authenticated"}
        out[key].update(width=img.shape[1],height=img.shape[0],rgba_sha256=hashlib.sha256(img.tobytes()).hexdigest())
    return a,out

def style():
    fonts={f.name for f in mpl.font_manager.fontManager.ttflist}
    mpl.rcParams.update({"font.family":"Arial" if "Arial" in fonts else "DejaVu Sans",
                         "svg.fonttype":"none","pdf.fonttype":42,"ps.fonttype":42,
                         "figure.facecolor":"white","savefig.facecolor":"white",
                         "font.size":13,"axes.labelsize":12,"xtick.labelsize":10.5,"ytick.labelsize":10.5,
                         "axes.titlesize":14.5,"legend.fontsize":10})

def legend(ax, handles, title, ncol, size=10.2):
    ax.axis("off")
    l=ax.legend(handles=handles,loc="center",ncol=ncol,frameon=False,title=title,title_fontsize=11.0,
                fontsize=size,columnspacing=1.0,handlelength=1.05,handletextpad=.45,labelspacing=.45,borderaxespad=0)
    return l

def build(maps,anchors,inputs, dpi=180, public_display=None):
    style()
    p.INPUT_DIR=inputs
    formal=pd.read_csv(inputs/"Fig8_formal_187.csv")
    ind,_=p.load_indicator_source(inputs)
    g=formal.merge(ind,on="HydroID",validate="1:1")
    z,heights=p.compute_context_z_from_formal(g)
    rank={c:i+1 for i,c in enumerate(sorted(z,key=z.get,reverse=True))}
    fig=plt.figure(figsize=(20.2,13.2),dpi=dpi)
    map_axes={}; map_titles=[]; markers=[]
    # Same physical width and aspect ratio for each of the three spatial panels.
    columns=[.027,.352,.677]
    for (key,title),x in zip(TITLES.items(),columns):
        ax=fig.add_axes([x,.600,.296,.345])
        ax.imshow(maps[key],interpolation="none"); ax.set_anchor("C")
        ax.set_axis_off()
        map_axes[key]=ax
        map_titles.append(ax.text(x+.148,.967,f"({key})  {title}",transform=fig.transFigure,ha="center",va="top",fontsize=14.5,fontweight="bold"))
    offsets={"Water-source conservation":(12,12),"Biodiversity conservation":(-9,13),
             "Windbreak and sand fixation":(11,13),"Soil and water conservation":(-11,-14)}
    for a in anchors.itertuples():
        c=a.context; ax=map_axes["b"]
        ann=ax.annotate(str(rank[c]),xy=(a.x_fraction,a.y_fraction),xycoords="axes fraction",
                    xytext=offsets[c],textcoords="offset points",ha="center",va="center",
                    fontsize=10.5,fontweight="bold",color=p.ECR_CONTEXT_COLORS[c],
                    bbox=dict(boxstyle="circle,pad=.21",fc="white",ec=p.ECR_CONTEXT_COLORS[c],lw=.9),
                    arrowprops=dict(arrowstyle="-",lw=.8,color=p.ECR_CONTEXT_COLORS[c],shrinkA=2,shrinkB=1),
                    zorder=100,annotation_clip=True)
        markers.append(ann)
    c_handles=[Patch(fc=p.CONSTRAINT_COLORS[k],ec="white",lw=.4,label=p.CONSTRAINT_DISPLAY[k]) for k in p.CONSTRAINT_ORDER]
    i_handles=[Patch(fc=p.INDICATOR_COLORS[k],ec="white",lw=.4,label=k) for k in p.INDICATOR_ORDER]
    r_handles=[Line2D([0],[0],color=p.RIVER_COLORS[k],lw=1.9,label=k) for k in p.RIVER_ORDER]
    la=legend(fig.add_axes([.026,.509,.296,.080]),c_handles,"Dominant negative constraint class",2)
    lb=legend(fig.add_axes([.352,.509,.296,.080]),i_handles,"Dominant negative constraint indicator",3)
    lc=legend(fig.add_axes([.679,.548,.294,.044]),r_handles,"Major rivers",2,9.9)
    cax=fig.add_axes([.713,.515,.228,.015])
    sm=mpl.cm.ScalarMappable(norm=Normalize(p.CB_VMIN,p.CB_VMAX),cmap=p.CB_CMAP)
    cb=fig.colorbar(sm,cax=cax,orientation="horizontal",ticks=np.arange(6)*.015)
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Absolute cross-boundary negative SHAP",fontsize=10,labelpad=3)
    cb.ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    cb.ax.tick_params(labelsize=9.4,pad=1,length=2)
    ctxhandles=[Patch(fc="white" if public_display else p.context_legend_face(c),ec=p.context_boundary_color(c),lw=1.15,
                  label=(str(rank[c])+"  " if c in rank and not public_display else "")+c.replace("Water-source","Water source"))
                for c in sorted(rank,key=rank.get)+["Non-ECR"]]
    context_title = ("Cartographic conservation context (display only)" if public_display==190 else "Assigned subwatershed conservation context" if public_display==187 else "Ecological Conservation Redline (ECR) context")
    ld=legend(fig.add_axes([.04,.452,.92,.042]),ctxhandles,context_title,5,10.2)
    note_text = (("Historical display-context outlines; 190 cartographic units, 187 analytical subwatersheds." if public_display==190 else "Outlines indicate assigned subwatershed contexts; 187 analytical subwatersheds.") if public_display else "Schematic separation; numbers and heights indicate mean EEQI rank (not to scale).")
    note=fig.text(.5,.443,note_text,
             ha="center",va="top",fontsize=10.3)
    fig.add_artist(Line2D([.026,.974],[.417,.417],transform=fig.transFigure,color="#999999",lw=.65))
    # Wide gutters reserve dedicated space for the next panel's y-axis labels.
    axd=fig.add_axes([.064,.111,.253,.244]); axe=fig.add_axes([.387,.111,.253,.244]); axf=fig.add_axes([.710,.111,.265,.244])
    lower_titles=[]
    for x,title in zip([.064,.387,.710],["(d)  Constraint profiles across ECR contexts\nand Non-ECR subwatersheds",
                                          "(e)  Indicator profiles across ECR contexts\nand Non-ECR subwatersheds",
                                          "(f)  Relative vs absolute\ncross-boundary constraints"]):
        lower_titles.append(fig.text(x,.396,title,ha="left",va="top",fontsize=14.0,fontweight="bold",linespacing=1.15))
    p.draw_panel_c(axd,g);p.draw_panel_e(axe,g);p.draw_panel_f(axf,g)
    # Weakly enlarge bar top limit to reserve n labels; values unchanged.
    axd.set_ylim(0,111);axe.set_ylim(0,111)
    # Audit actual plotted data rather than only checking the input files.
    for ax,name in [(axd,"Fig8d_constraint_counts.csv"),(axe,"Fig8e_indicator_counts.csv")]:
        exp=pd.read_csv(inputs/name,index_col=0)
        actual=np.asarray([[r.get_height() for r in bar] for bar in ax.containers])
        np.testing.assert_allclose(actual,exp.div(exp.sum(axis=1),axis=0).to_numpy().T*100,rtol=0,atol=1e-10)
    nh,hw,stats,src,count=p.load_fig8f_scope_data()
    cols=[c for c in axf.collections if isinstance(c,PathCollection)]
    np.testing.assert_allclose(cols[0].get_offsets(),hw[["relative_pct","absolute_value"]],rtol=0,atol=1e-12)
    for ctx,col in zip(p.CD_ORDER,cols[1:]):
        np.testing.assert_allclose(col.get_offsets(),nh[nh.conservation_context==ctx][["relative_pct","absolute_value"]],rtol=0,atol=1e-12)
    assert len(cols)==6
    ins=axf.child_axes[0]
    for bar,field in zip(ins.containers,["median_neighborhood_share","median_upstream_share"]):
        np.testing.assert_allclose([r.get_width() for r in bar],src[field].to_numpy()*100,rtol=0,atol=1e-10)
    for i,bar in enumerate(axf.containers):
        ctx=p.CD_ORDER[i]; st=stats.loc[ctx]
        xy=bar.lines[0].get_xydata()[0]
        np.testing.assert_allclose(xy,[st["median_relative_cross_boundary_share_pct"],st["median_absolute_cross_boundary_negative_SHAP"]],rtol=0,atol=1e-12)
        for collection,fields in zip(bar.lines[2],[
             ["Q1_relative_cross_boundary_share_pct","Q3_relative_cross_boundary_share_pct"],
             ["Q1_absolute_cross_boundary_negative_SHAP","Q3_absolute_cross_boundary_negative_SHAP"]]):
            seg=collection.get_segments()[0]
            axis=0 if "relative" in fields[0] else 1
            np.testing.assert_allclose(seg[:,axis],st[fields].to_numpy(float),rtol=0,atol=1e-10)
    fig.canvas.draw()
    rr=fig.canvas.get_renderer(); bbox=fig.bbox
    def box(obj): return obj.get_window_extent(rr)
    def no_overlap(left,right,meaning):
        if left.overlaps(right): raise RuntimeError("Layout collision: "+meaning)
    # Titles cannot overlap their neighbours; y-axis labels and ticks stay
    # outside the previous plot. The inset including all its labels/legend
    # must not cover any observed point, median or IQR segment.
    for arts in (map_titles,lower_titles,[la,lb,lc]):
        for left,right in zip(arts,arts[1:]): no_overlap(box(left),box(right),"adjacent titles/legends")
    no_overlap(box(note),box(ld),"rank note / ECR legend")
    no_overlap(box(lc),cax.get_tightbbox(rr),"rivers legend / colorbar")
    no_overlap(map_axes["c"].bbox,box(lc),"map / river legend")
    no_overlap(axd.get_tightbbox(rr),box(lower_titles[0]),"panel d / title")
    no_overlap(axe.get_tightbbox(rr),box(lower_titles[1]),"panel e / title")
    no_overlap(axf.get_tightbbox(rr),box(lower_titles[2]),"panel f / title")
    for x,y in [(axd,axe),(axe,axf)]: no_overlap(x.bbox,y.get_tightbbox(rr),"lower plot / next y-axis")
    for m in markers:
        b=box(m)
        if b.x0<map_axes["b"].bbox.x0 or b.x1>map_axes["b"].bbox.x1 or b.y0<map_axes["b"].bbox.y0 or b.y1>map_axes["b"].bbox.y1:
            raise RuntimeError("Rank marker leaves indicator map")
    for text in [*map_titles,*lower_titles,la,lb,lc,ld,note]:
        b=box(text)
        if b.x0<bbox.x0 or b.x1>bbox.x1 or b.y0<bbox.y0 or b.y1>bbox.y1:
            raise RuntimeError("Label exceeds figure canvas")
    insbox=ins.get_tightbbox(rr).expanded(1.02,1.03)
    for points in [nh,hw]:
        xy=axf.transData.transform(points[["relative_pct","absolute_value"]].to_numpy())
        if any(insbox.contains(*xypt) for xypt in xy): raise RuntimeError("Inset covers scatter point")
    for bars in axf.containers:
        for col in bars.lines[2]:
            for line in col.get_segments():
                from matplotlib.path import Path as MPath
                if MPath(axf.transData.transform(line)).intersects_bbox(insbox,filled=False):
                    raise RuntimeError("Inset covers IQR segment")
    for ax in [axd,axe,axf,cax]:
        b=ax.get_tightbbox(rr)
        if b.x0<0 or b.y0<0 or b.x1>bbox.x1 or b.y1>bbox.y1: raise RuntimeError("Axis label exceeds canvas")
    qa=dict(status="PASS_LAYOUT_NUMERICAL_QA_VISUAL_REVIEW_REQUIRED",
            n_formal=len(g),n_nonheadwater_universe=sum(count.values()),n_nonheadwater_plot=len(nh),
            n_headwater_plot=len(hw),n_source_composition=int(src.n_with_cross_boundary_signal.sum()),
            exact_scatter=True,exact_bar_composition=True,exact_medians_iqr=True,exact_source_composition=True,
            rank=rank,colorbar_ticks=[0,.015,.030,.045,.060,.075],inset_clearance="PASS",
            layout_clearance="PASS",font=mpl.rcParams["font.family"],matplotlib=mpl.__version__,
            scientific_changes="none",geometry_changes=("public flat mapping" if public_display else "none"))
    return fig,qa

