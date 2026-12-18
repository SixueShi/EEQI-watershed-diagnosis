"""Recompute model-scale focal, Queen and cumulative-upstream variables."""
import os
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent.parent
work=Path(os.environ['EEQI_WORK']).resolve(strict=True)
assert root!=work and root not in work.parents
auth=root/'data/03_AUTHORITY_CONTRACTS'
out=work/'05_SPATIAL_CONTEXT';out.mkdir(parents=True,exist_ok=True)
features=['Pat_ESS','Pat_LSS','Pat_PSS','Pat_LanS','Pro_SES','Pro_EcoS','Pro_EnvS']
raw=pd.read_csv(work/'03_STAGE1_MODULES/index_scores/HydroID_scores_all_modules.csv').set_index('HydroID').sort_index()
y=pd.read_csv(work/'04_EEQI_FINAL/EEQI_min_max_byHydroID.csv').set_index('HydroID')['EEQI_min_max']
ids=raw.index
assert len(ids)==187 and ids.is_unique and set(ids)==set(y.index)
assert np.isfinite(raw[features].to_numpy()).all() and np.isfinite(y).all()
local=raw[features].copy()
ranges=[]
for cols in [features[:4],*[ [v] for v in features[4:]]]:
    a,b=raw[cols].to_numpy().min(),raw[cols].to_numpy().max()
    assert b>a
    local[cols]=(raw[cols]-a)/(b-a)
    ranges.append(dict(variables='/'.join(cols),min_value=a,max_value=b))
pd.DataFrame(ranges).to_csv(out/'02_model_normalization_ranges.csv',index=False)
edges=pd.read_csv(auth/'queen_neighbors.csv')
assert len(edges)==1010 and not edges.duplicated().any()
assert not (edges.focal_HydroID==edges.neighbor_HydroID).any()
assert set(edges.focal_HydroID)==set(ids)==set(edges.neighbor_HydroID)
assert set(map(tuple,edges.to_numpy()))==set(map(tuple,edges[['neighbor_HydroID','focal_HydroID']].to_numpy()))
q=edges.merge(local,left_on='neighbor_HydroID',right_index=True,validate='many_to_one').groupby('focal_HydroID')[features].mean()
q.index.name='HydroID';q=q.add_suffix('_lag_Q')
pairs=pd.read_csv(auth/'hydrology/cumulative_upstream_analysis/02_ancestor_focal_pairs.csv')
assert len(pairs)==1895 and not pairs.duplicated(['focal_HydroID','upstream_HydroID']).any()
assert set(pairs.focal_HydroID)<=set(ids) and set(pairs.upstream_HydroID)<=set(ids)
assert (pairs.focal_HydroID!=pairs.upstream_HydroID).all()
assert np.isfinite(pairs.incremental_area_km2).all() and (pairs.incremental_area_km2>0).all()
p=pairs.merge(local,left_on='upstream_HydroID',right_index=True,validate='many_to_one')
g=p.groupby('focal_HydroID')
area=g.incremental_area_km2.sum().reindex(ids,fill_value=0)
n=g.size().reindex(ids,fill_value=0)
up=pd.DataFrame([np.average(t[features],axis=0,weights=t.incremental_area_km2) for _,t in g],index=list(g.groups),columns=features).reindex(ids).add_suffix('_lag_U1')
up.index.name='HydroID'
meta=pd.DataFrame({'n_upstream_ancestors':n,'total_upstream_incremental_area_km2':area,'structural_upstream_NA':n.eq(0)},index=ids)
head=pd.read_csv(root/'data/01_SOURCE_DATA/headwater_status.csv').set_index('HydroID').reindex(ids)
assert n.eq(0).sum()==97 and n.eq(0).equals(head.is_headwater)
assert (n==head.n_upstream_ancestors).all() and up.isna().all(axis=1).equals(n.eq(0))
meta.join(up).to_csv(out/'05_cumulative_upstream_U1.csv')
local.insert(0,'EEQI_min_max',y)
local.join(q).join(up).to_csv(out/'01_cumulative_U1_21predictor_table.csv')
print('Recomputed 187 x 21; Queen edges=1010; upstream pairs=1895; structural U1 missing=97 x 7')
