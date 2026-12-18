"""Single entry point for archive checks, main analysis, sensitivity and figures."""
from pathlib import Path
import argparse, csv, hashlib, json, os, subprocess, sys

ROOT=Path(__file__).resolve().parent
def call(script,*args):
    subprocess.run([sys.executable,"-B",str(ROOT/script),*map(str,args)],check=True,cwd=ROOT,env={**os.environ,"PYTHONUTF8":"1","MPLBACKEND":"Agg"})
def check_assets():
    with (ROOT/"docs/FIGURE_ASSET_PROVENANCE.csv").open(encoding="utf-8",newline="") as f: entries=list(csv.DictReader(f))
    for row in entries:
        p=ROOT/row["path"]
        if not p.is_file() or p.stat().st_size!=int(row["bytes"]) or hashlib.sha256(p.read_bytes()).hexdigest()!=row["sha256"]:
            raise ValueError("Figure asset integrity failure: "+row["path"])
    print(f"PASS figure asset byte integrity: {len(entries)} files")
def main():
    parser=argparse.ArgumentParser(description=__doc__,epilog="Use MODE --help for the reproduce/figures arguments. Figures read the validated frozen results, not unreviewed refits. The figures option --render 4 draws only Fig. 4b with its legend; --render 8 draws manuscript-style 3-D maps by default.")
    parser.add_argument("mode",choices=["verify","reproduce","sensitivity","figures"])
    # Only parse the mode here; let each subcommand handle its own --help.
    if len(sys.argv)>1 and sys.argv[1] in ("verify","reproduce","sensitivity","figures"):
        a=parser.parse_args(sys.argv[1:2]);rest=sys.argv[2:]
    else:
        a,rest=parser.parse_known_args()
    # Entry script paths are resolved against the package; user paths against their original cwd.
    if a.mode=="verify":
        if rest:parser.error("verify takes no arguments")
        call("run.py","verify")
        call("verify_extensions.py")
        check_assets()
        # Image-free verification: reference table checks and display assignment scope.
        import pandas as pd
        assignment=pd.read_csv(ROOT/"figures/assets/Fig8_display_190/display_assignment_190.csv",dtype={"DisplayID":str})
        formal=pd.read_csv(ROOT/"figures/reference/Fig8/Fig8_formal_187.csv")
        assert len(formal)==187 and formal.HydroID.is_unique
        assert len(assignment)==190 and assignment.DisplayID.is_unique and set(assignment.HydroID)==set(formal.HydroID)
        assert assignment.groupby("HydroID").size().loc[lambda n:n>1].to_dict()=={27:2,112:2,136:2}
        assert assignment.analytical_context.eq(assignment.HydroID.map(formal.set_index("HydroID").final_conservation_context)).all()
        print("PASS Fig. 8 display mapping: 190 display units / 187 analytical HydroIDs")
        call("figures/code/verify_figS2.py")
    elif a.mode in ("reproduce","figures"):
        # Preserve invocation cwd for CLI-relative paths.
        script=ROOT/("run.py" if a.mode=="reproduce" else "figures/run_figures.py")
        subprocess.run([sys.executable,"-B",str(script),*((["reproduce"] if a.mode=="reproduce" else [])+rest)],check=True)
    else:
        p=argparse.ArgumentParser(description="Refit both Appendix E sensitivity analyses")
        p.add_argument("--out",required=True,type=Path)
        args=p.parse_args(rest)
        out=args.out.resolve()
        if out.exists() or ROOT==out or ROOT in out.parents:raise ValueError("Choose a new output directory outside the release")
        out.mkdir(parents=True)
        call("extensions/distance_decay/E1/run_R13B.py","--out",out/"E1")
        call("extensions/distance_decay/E2/run_R10B.py","--out",out/"E2")
if __name__=="__main__":main()
