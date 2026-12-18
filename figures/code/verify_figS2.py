"""Check the archived or regenerated Fig. S2 rendering tables against PCA source tables."""
from pathlib import Path
import argparse,json,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.stats import f
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
def verify(rendered,tables_only=False):
    source=ROOT/"figures/reference/FigS2"
    a=pd.read_csv(rendered/"FigS2_arrow_coordinates.csv")
    e=pd.read_csv(rendered/"FigS2_ellipse_parameters.csv")
    labels=pd.read_csv(rendered/"FigS2_label_positions.csv")
    qa=json.loads((rendered/"FigS2_QA.json").read_text(encoding="utf-8"))
    groups={"ecology":2,"environment":2,"landscape":4,"social_economy":2}
    assert len(a)==40 and not a.duplicated(["module","indicator"]).any()
    assert len(e)==10 and not e.duplicated(["module","group"]).any()
    assert len(labels)==44 and not labels.duplicated(["module","label"]).any()
    assert set(a.module)==set(e.module)==set(labels.module)==set(groups)
    assert qa["status"]=="PASS" and qa["reference_tables"]==13
    assert qa["max_numeric_abs_difference"]<=1e-10 and qa["layout_label_overlap_count"]==0
    for m,ng in groups.items():
        s=pd.read_csv(source/(m+"_PC1_PC2_scores.csv"))
        l=pd.read_csv(source/(m+"_loadings.csv")).set_index("indicator")
        z=a[a.module.eq(m)].set_index("indicator")
        np.testing.assert_allclose(z[["loading_PC1","loading_PC2"]],l.loc[z.index,["PC1","PC2"]],atol=1e-10,rtol=0)
        assert set(z.index)==set(l.index)
        if m=="ecology":assert len(z)==7 and {"WC","SC","WY"}.issubset(z.index)
        scale=(.75 if m=="landscape" else .8)*np.ptp(s[["PC1","PC2"]].to_numpy(),axis=0).min()
        np.testing.assert_allclose(z.arrow_scale,scale,atol=1e-10,rtol=0)
        np.testing.assert_allclose(z[["arrow_PC1","arrow_PC2"]],scale*l.loc[z.index,["PC1","PC2"]],atol=1e-10,rtol=0)
        key="Level" if m=="landscape" else "subbasin"
        assert len(s)==(748 if m=="landscape" else 187)
        es=e[e.module.eq(m)]; assert len(es)==ng and set(es.group)==set(s[key].unique())
        for r in es.itertuples():
            xy=s.loc[s[key].eq(r.group),["PC1","PC2"]].to_numpy()
            assert len(xy)==r.n and r.level==.95
            np.testing.assert_allclose([r.center_PC1,r.center_PC2],xy.mean(axis=0),atol=1e-10,rtol=0)
            np.testing.assert_allclose([[r.cov_PC1_PC1,r.cov_PC1_PC2],[r.cov_PC1_PC2,r.cov_PC2_PC2]],
                                        np.cov(xy,rowvar=False),atol=1e-10,rtol=0)
            np.testing.assert_allclose(r.radius,np.sqrt(2*f.ppf(.95,2,len(xy)-1)),atol=1e-10,rtol=0)
    if tables_only:
        print("PASS Fig. S2 reference numerical layout: 40 loading endpoints, 10 ellipse parameter sets, 44 label locations.")
        return
    d=qa["dpi"]
    with Image.open(rendered/f"FigS2_final_{d}dpi.png") as im:
        assert im.size==(14*d,14*d)
        assert all(abs(x-d)<.01 for x in im.info["dpi"])
        im.verify()
    pdf=rendered/"FigS2_final.pdf"; svg=rendered/"FigS2_final.svg"
    if pdf.exists() or svg.exists():
        assert pdf.read_bytes().startswith(b"%PDF-")
        root=ET.parse(svg).getroot()
        ns={"s":"http://www.w3.org/2000/svg"}
        assert root.tag.endswith("}svg") and not root.findall(".//s:image",ns)
        assert len(root.findall(".//s:path",ns))>100
    print("PASS Fig. S2: archived/rebuilt loading endpoints, 10 ellipse parameter sets, 44 label locations, PNG size/dpi, vector-file checks.")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rendered",type=Path,help="Newly rendered output directory; omit for numerical reference checks only")
    ap.add_argument("--tables-only",action="store_true")
    a=ap.parse_args()
    verify(a.rendered or ROOT/"figures/reference/FigS2_layout",tables_only=a.tables_only or a.rendered is None)
