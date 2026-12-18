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
    p.add_argument('--render',nargs='+',type=int,choices=(3,4,5,6,7,8),default=[],help='Select figure numbers; 4 renders panel b only')
    p.add_argument('--render-all',action='store_true',help='Render Figs. 3, 4b, 5–8 and S2 (Fig. 4a and 4c excluded)')
    p.add_argument('--fig5-6-geometry',type=Path,help='Override bundled Fig. 5–6 geometry with exact matching files')
    p.add_argument('--fig8-display',type=int,choices=(187,190),default=None,help='Explicit alternative flat maps (187 analytical or 190 display units); default is manuscript-style 3-D maps from 190 display units')
    p.add_argument('--render-s2',action='store_true',help='Also rebuild and render the four-panel Fig. S2')
    p.add_argument('--refit-loess',action='store_true');p.add_argument('--rscript',default=os.environ.get('RSCRIPT','Rscript'))
    a=p.parse_args();out=guard(a.out)
    if a.render_all:a.render=[3,4,5,6,7,8];a.render_s2=True
    if any(i in (5,6) for i in a.render) and a.fig5_6_geometry is None:
        a.fig5_6_geometry=HERE/'assets/Fig5_6_geometry'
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
    execute(cmd)
    # Always test statistical panels without geographic data.
    execute([sys.executable,'-B',CODE/'test_statistical_panels.py','--inputs',out/'Fig8/inputs','--out',out/'Fig8_statistical_smoke'])
    for n in sorted(set(a.render)):
        if n == 4:
            execute([sys.executable,'-B',CODE/'draw_fig4b.py','--release-root',ROOT,'--out',out/'rendered/Fig4b'])
            continue
        d=out/'rendered'/f'Fig{n}'
        if n == 8 and a.fig8_display is None:
            execute([sys.executable,'-B',CODE/'draw_fig8_final.py','--release-root',ROOT,
                     '--inputs',out/'Fig8/inputs','--out',d])
            continue
        d.mkdir(parents=True)
        if n in (3,5,6):
            execute([sys.executable,'-B',CODE/f'draw_fig{n}.py'],dict(EEQI_FIG_INPUT=str(run36/'inputs'/f'Fig{n}'),EEQI_FIG_STATIC=str(run36/'static'),EEQI_FIG_OUTPUT=str(d)))
        elif n==7:
            execute([sys.executable,'-B',CODE/'draw_fig7_updated.py','--inputs',f7,'--out',d])
        else:
            import pandas as pd
            from assemble_fig8 import build
            from draw_fig8_public_maps import public_maps
            import matplotlib.pyplot as plt
            maps,mapping,mapqa=public_maps(out/'Fig8/inputs',display=a.fig8_display)
            fig,qa=build(maps,pd.DataFrame(),out/'Fig8/inputs',public_display=a.fig8_display)
            qa.update(mapqa)
            mapping.to_csv(d/'Fig8_map_display_assignments.csv',index=False)
            for ext in ('png','pdf','svg'):
                fig.savefig(d/f'Fig8_public_{a.fig8_display}.{ext}',dpi=500)
            (d/'LAYOUT_QA.json').write_text(json.dumps(qa,indent=2),encoding='utf-8')
            plt.close(fig)
    if a.render_s2:
        execute([sys.executable,'-B',CODE/'draw_figS2.py','--out',out/'rendered/FigS2'])
    print('PASS numerical preparation; requested rendering complete. Review visual outputs before use.')
if __name__=='__main__':main()
