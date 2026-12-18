"""Prepare figure inputs from frozen release; optional render from public vector geometry."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, zipfile
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; CODE=HERE/'code'
sys.path.insert(0,str(CODE))
def execute(cmd,env=None):
    subprocess.run([str(x) for x in cmd],check=True,env={**os.environ,'PYTHONUTF8':'1','MPLBACKEND':'Agg',**(env or {})})
def guard(p):
    p=p.resolve()
    if p==ROOT or ROOT in p.parents or p.exists():raise ValueError('Choose a new output directory outside the release')
    return p
def verified_assets(src,contract,dest):
    import pandas as pd
    if src is None:raise ValueError('External map directory required; see figures/contracts')
    for r in pd.read_csv(contract).itertuples(index=False):
        p=src/r.file
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=r.sha256:raise ValueError('External asset missing or changed: '+str(p))
        shutil.copy2(p,dest/r.file)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--render',nargs='+',type=int,choices=(3,5,6,7,8),default=[])
    p.add_argument('--render-all',action='store_true',help='Render Figs. 3, 5–8 and S2 (Fig. 4 rendering excluded)')
    p.add_argument('--fig5-6-geometry',type=Path,help='Override bundled Fig. 5–6 geometry with exact matching files');p.add_argument('--fig8-geometry',type=Path,help='Optional separately authorized historical Fig. 8 geometry (legacy 3-D mode)')
    p.add_argument('--fig8-cached-maps',type=Path,help='Optional external authenticated historical map rasters (not distributed)')
    p.add_argument('--fig8-display',type=int,choices=(187,190),default=187,help='Public flat-map display units (187 analytical; 190 derived display only)')
    p.add_argument('--render-s2',action='store_true',help='Also rebuild and render the four-panel Fig. S2')
    p.add_argument('--refit-loess',action='store_true');p.add_argument('--rscript',default=os.environ.get('RSCRIPT','Rscript'))
    a=p.parse_args();out=guard(a.out)
    if a.render_all:a.render=[3,5,6,7,8];a.render_s2=True
    if any(i in (5,6) for i in a.render) and a.fig5_6_geometry is None:
        a.fig5_6_geometry=HERE/'assets/Fig5_6_geometry'
    if a.fig8_geometry and a.fig8_cached_maps:p.error('Choose either geometry or cached maps, not both')
    if a.fig8_geometry and not a.fig8_geometry.is_absolute():a.fig8_geometry=a.fig8_geometry.resolve()
    execute([sys.executable,'-B',ROOT/'run.py','verify'])
    from prepare_fig3_6 import prepare
    from prepare_fig7 import prepare as prep7,inverse_curves
    if any(i in (5,6) for i in a.render) and a.fig5_6_geometry is None:p.error('Fig5–6 require --fig5-6-geometry')
    out.mkdir(parents=True)
    run36=prepare(SimpleNamespace(out=out/'Fig3_6'))
    if any(i in (5,6) for i in a.render):verified_assets(a.fig5_6_geometry,HERE/'contracts/Fig5_6_geometry.csv',run36/'static')
    f7=out/'Fig7';prep7(ROOT,HERE/'reference/Fig6/Fig6_signed_SHAP_6indicators.csv',f7)
    if a.refit_loess:
        execute([a.rscript,'--vanilla',CODE/'regenerate_fig7_loess.R',f7/'Fig7_dependence_long_with_raw.csv',f7/'Fig7_smooth_curves_normalized.csv'])
    else:
        shutil.copy2(HERE/'reference/Fig7/Fig7_smooth_curves_normalized.csv',f7/'Fig7_smooth_curves_normalized.csv')
    inverse_curves(f7)
    cmd=[sys.executable,'-B',CODE/'prepare_fig8.py','--reference',ROOT,'--out',out/'Fig8']
    if a.fig8_geometry:cmd+=['--geometry-dir',a.fig8_geometry]
    execute(cmd)
    # Always test statistical panels without geographic data.
    execute([sys.executable,'-B',CODE/'test_statistical_panels.py','--inputs',out/'Fig8/inputs','--out',out/'Fig8_statistical_smoke'])
    for n in sorted(set(a.render)):
        d=out/'rendered'/f'Fig{n}';d.mkdir(parents=True)
        if n in (3,5,6):
            execute([sys.executable,'-B',CODE/f'draw_fig{n}.py'],dict(EEQI_FIG_INPUT=str(run36/'inputs'/f'Fig{n}'),EEQI_FIG_STATIC=str(run36/'static'),EEQI_FIG_OUTPUT=str(d)))
        elif n==7:
            execute([sys.executable,'-B',CODE/'draw_fig7_updated.py','--inputs',f7,'--out',d])
        else:
            import pandas as pd,numpy as np
            from PIL import Image
            from assemble_fig8 import build,extract_maps,map_checks
            if not (a.fig8_geometry or a.fig8_cached_maps):
                from draw_fig8_public_maps import public_maps
                maps,mapping,mapqa=public_maps(out/'Fig8/inputs',display=a.fig8_display)
                anchors=pd.DataFrame()
                fig,qa=build(maps,anchors,out/'Fig8/inputs',public_display=a.fig8_display)
                qa.update(mapqa)
                mapping.to_csv(d/'Fig8_map_display_assignments.csv',index=False)
                for ext in ('png','pdf','svg'):
                    fig.savefig(d/f'Fig8_public_{a.fig8_display}.{ext}',dpi=500)
                (d/'LAYOUT_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
                import matplotlib.pyplot as plt
                plt.close(fig)
                continue
            if a.fig8_cached_maps:
                contract=json.loads((HERE/'contracts/Fig8_cached_map_hashes.json').read_text(encoding='utf-8'))
                maps={}
                for k,expected in contract.items():
                    with Image.open(a.fig8_cached_maps/f'map_{k}_accepted.png') as im:maps[k]=np.asarray(im.convert('RGBA'))
                    if hashlib.sha256(maps[k].tobytes()).hexdigest()!=expected:raise ValueError('Cached map pixels mismatch '+k)
                anchors=pd.read_csv(HERE/'contracts/Fig8_callout_anchor_QA.csv').query('crop_pad == 12')
            else:
                raw=out/'Fig8_raw';(raw/'figures').mkdir(parents=True)
                execute([sys.executable,'-B',CODE/'draw_fig8_final.py'],dict(FIG8_INPUT_DIR=str(out/'Fig8/inputs'),FIG8_GEOM_DIR=str(out/'Fig8/geometry'),FIG8_OUT_DIR=str(raw/'figures'),FIG8_DPI='500',FIG8_COMPOSITOR_DPI='420',FIG8_RENDER_SIMPLIFY_M='120',FIG8_VIEW_ELEV='68',FIG8_VIEW_AZIM='-50',FIG8_STEP1_ONLY='0',FIG8_SAVE_VECTOR='1'))
                maps=extract_maps(raw/'figures/Fig8_final.svg');anchors,_=map_checks(maps,raw)
            fig,qa=build(maps,anchors,out/'Fig8/inputs')
            for ext in ('png','pdf','svg'):fig.savefig(d/f'Fig8_final_LAYOUT.{ext}',dpi=500)
            after=extract_maps(d/'Fig8_final_LAYOUT.svg')
            if any(not np.array_equal(maps[k],after[k]) for k in maps):raise ValueError('Fig8 map pixels changed on SVG export')
            (d/'LAYOUT_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
    if a.render_s2:
        execute([sys.executable,'-B',CODE/'draw_figS2.py','--out',out/'rendered/FigS2'])
    print('PASS numerical preparation; requested rendering complete. Review visual outputs before use.')
if __name__=='__main__':main()
