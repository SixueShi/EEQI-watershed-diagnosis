"""Rebuild Fig. 8 thematic maps from authorized geometry and frozen HydroID data.

The default uses 187 analytical watersheds. Optional 190-unit display geometry
is cartographic only. Both paths use the same 187-record scientific tables.
The flat maps are not a pixel-identical reproduction of the historical 3-D layout.
"""
from pathlib import Path
import json
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib.collections import PatchCollection, LineCollection
from matplotlib.colors import Normalize
import fig8_statistical_panels as p

HERE=Path(__file__).resolve().parents[1]
BASE=HERE/'assets/Fig5_6_geometry'
DISPLAY=HERE/'assets/Fig8_display_190'

def read_features(path):
    """Use the documented GIS Python stack; GDAL CLI is an alternative."""
    try:
        import geopandas as gpd
    except ImportError:
        ogr=shutil.which('ogr2ogr')
        if not ogr:
            raise ImportError('Install figures/requirements_gis.txt (or provide GDAL ogr2ogr).')
        # Non-RFC7946 GeoJSON preserves the shared, native projected CRS.
        raw=subprocess.check_output([ogr,'-f','GeoJSON','/vsistdout/',str(path),'-lco','RFC7946=NO'])
        return json.loads(raw)['features']
    frame=gpd.read_file(path)
    if frame.crs is None or not frame.crs.is_projected:
        raise ValueError('Expected the distributed projected coordinate system: '+str(path))
    return json.loads(frame.to_json())['features']

def check_assignments(formal):
    a=pd.read_csv(DISPLAY/'display_assignment_190.csv',dtype={'DisplayID':str})
    assert list(a.columns)==['DisplayID','HydroID','analytical_context','display_context']
    assert len(a)==190 and a.DisplayID.is_unique and set(a.HydroID)==set(formal.HydroID)
    assert a.groupby('HydroID').size().loc[lambda z:z>1].to_dict()=={27:2,112:2,136:2}
    expected=formal.set_index('HydroID').final_conservation_context
    assert a.analytical_context.eq(a.HydroID.map(expected)).all()
    assert a.display_context.isin(p.CD_ORDER).all()
    # Historical cartographic context may differ even for unsplit units.
    assert int(a.analytical_context.ne(a.display_context).sum())==9
    return a

def rings(geom):
    t=geom['type']; xy=geom['coordinates']
    if t=='Polygon': return [xy]
    if t=='MultiPolygon':return xy
    raise ValueError('Nonpolygon geometry: '+t)

def patch(geom):
    paths=[]
    for polygon in rings(geom):
        for i,ring in enumerate(polygon):
            pts=np.asarray(ring,dtype=float)[:,:2]
            # Consistent outer/hole winding, including shapefile ring orientation.
            q=pts-pts[0]; area=np.sum(q[:-1,0]*q[1:,1]-q[:-1,1]*q[1:,0])
            if (area>0)!=(i==0):pts=pts[::-1].copy()
            codes=np.full(len(pts),MPath.LINETO,dtype=np.uint8);codes[0]=MPath.MOVETO;codes[-1]=MPath.CLOSEPOLY
            paths.append(MPath(pts,codes))
    if not paths:raise ValueError('Empty polygon')
    return PathPatch(MPath.make_compound_path(*paths))

def line_parts(geom):
    if geom['type']=='LineString':return [geom['coordinates']]
    if geom['type']=='MultiLineString':return geom['coordinates']
    raise ValueError('Non-line river geometry: '+geom['type'])

def public_maps(inputs, display=187):
    formal=pd.read_csv(inputs/'Fig8_formal_187.csv')
    assert len(formal)==187 and formal.HydroID.is_unique
    ind,_=p.load_indicator_source(inputs)
    merged=formal.merge(ind,on='HydroID',validate='1:1').set_index('HydroID')
    if display==190:
        a=check_assignments(formal).set_index('DisplayID')
        features=read_features(DISPLAY/'display_units_190.shp')
        ids=[str(f['properties']['DisplayID']) for f in features]
        assert len(ids)==len(set(ids))==190 and set(ids)==set(a.index)
        assert all(int(f['properties']['HydroID'])==int(a.loc[i,'HydroID']) for f,i in zip(features,ids))
        contexts=[a.loc[i,'display_context'] for i in ids]
    else:
        assert display==187
        features=read_features(BASE/'subwatersheds.gpkg')
        ids=[str(f['properties']['HydroID']) for f in features]
        contexts=[merged.loc[int(i),'final_conservation_context'] for i in ids]
    h=[int(f['properties']['HydroID']) for f in features]
    assert len(features)==display and set(h)==set(merged.index)
    if display==187: assert len(set(h))==187
    vals=merged.loc[h].reset_index()
    polys=[patch(f['geometry']) for f in features]
    bounds=np.array([t.get_path().get_extents().extents for t in polys])
    x0,y0=bounds[:,:2].min(axis=0);x1,y1=bounds[:,2:].max(axis=0)
    assert x1-x0>10000 and y1-y0>10000,'Expected native projected coordinates'
    pad=max(x1-x0,y1-y0)*.018
    rivers=read_features(BASE/'major_rivers.gpkg')
    lines={n:[] for n in p.RIVER_ORDER}
    for f in rivers:
        name=f['properties']['display_name']
        if name in lines:
            lines[name].extend(line_parts(f['geometry']))
    assert all(lines.values())
    norm=Normalize(p.CB_VMIN,p.CB_VMAX)
    fills={'a':[p.CONSTRAINT_COLORS[v] for v in vals.dominant_constraint_class],
           'b':[p.INDICATOR_COLORS[v] for v in vals[p.INDICATOR_GROUP_COL]],
           'c':p.CB_CMAP(norm(vals.absolute_cross_boundary_negative_SHAP.to_numpy()))}
    edges=[p.context_boundary_color(c) for c in contexts]
    maps={}
    for k,colors in fills.items():
        fig=plt.figure(figsize=(7,7),dpi=300,facecolor='white')
        ax=fig.add_axes([0,0,1,1]);ax.set_aspect('equal');ax.set_axis_off()
        ax.set_xlim(x0-pad,x1+pad);ax.set_ylim(y0-pad,y1+pad)
        ax.add_collection(PatchCollection(polys,facecolors=colors,edgecolors=edges,linewidths=.48,zorder=1))
        for name in p.RIVER_ORDER:
            ax.add_collection(LineCollection(lines[name],colors='white',linewidths=1.0,zorder=2))
            ax.add_collection(LineCollection(lines[name],colors=p.RIVER_COLORS[name],linewidths=.65,zorder=3))
        fig.canvas.draw();maps[k]=np.asarray(fig.canvas.buffer_rgba()).copy();plt.close(fig)
    mapping=vals[['HydroID','final_conservation_context','dominant_constraint_class',p.INDICATOR_COL,p.INDICATOR_GROUP_COL,'absolute_cross_boundary_negative_SHAP']].copy()
    mapping.insert(0,'DisplayID',ids);mapping.insert(3,'display_context',contexts)
    qa={'display_units':display,'analytical_subwatersheds':187,'map_style':'flat 2-D; context-colored outlines; no statutory ECR boundaries','scientific_values':'all thematic values joined by HydroID to frozen 187-record tables','statistics_population':187,'geometry_source':'authorized analytical boundaries' if display==187 else 'authorized derived display units; display only'}
    return maps,mapping,qa
