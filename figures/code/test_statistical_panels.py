"""Independent smoke test of renderer's non-geospatial functions; no fabricated geometry."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("--inputs",required=True,type=Path)
p.add_argument("--out",required=True,type=Path)
a=p.parse_args()
import fig8_statistical_panels as panels
panels.INPUT_DIR = a.inputs.resolve()
a.out.mkdir(parents=True, exist_ok=False)
ns = vars(panels)
d=pd.read_csv(a.inputs/"Fig8_formal_187.csv")
ind,_=ns["load_indicator_source"](a.inputs)
g=d.merge(ind,on="HydroID",validate="1:1")
z,ht=ns["compute_context_z_from_formal"](g)
print("HEIGHT_ORDER",z)
nh,hw,stats,source,counts=ns["load_fig8f_scope_data"]()
assert len(nh)==89 and len(hw)==89
# Test the same functions used in final rendering, not an alternative plot.
fig,axes=plt.subplots(1,3,figsize=(18.6,4.9),layout="constrained")
for ax,fn in zip(axes,["draw_panel_c","draw_panel_e","draw_panel_f"]):
    ns[fn](ax,g)
# exact bar heights reconcile to expected composition per formal context
for ax,key in zip(axes[:2],["Fig8d_constraint_counts.csv","Fig8e_indicator_counts.csv"]):
    expect=pd.read_csv(a.inputs/key,index_col=0)
    exp=expect.div(expect.sum(axis=1),axis=0).to_numpy().T
    actual=np.asarray([[x.get_height()/100 for x in b] for b in ax.containers])
    np.testing.assert_allclose(actual,exp,rtol=0,atol=1e-12)
np.testing.assert_allclose(axes[2].collections[0].get_offsets(),hw[["relative_pct","absolute_value"]],rtol=0,atol=1e-12)
for ctx,col in zip(ns["CD_ORDER"],[c for c in axes[2].collections[1:] if isinstance(c,matplotlib.collections.PathCollection)]):
    actual=nh[nh.conservation_context==ctx][["relative_pct","absolute_value"]]
    np.testing.assert_allclose(col.get_offsets(),actual,rtol=0,atol=1e-12)
fig.savefig(a.out/"Fig8_def_smoke_test.png",dpi=180,bbox_inches="tight")
plt.close(fig)
print("PASS: heights, five-group bar composition, scatter exact coordinates; GIS render not tested")
