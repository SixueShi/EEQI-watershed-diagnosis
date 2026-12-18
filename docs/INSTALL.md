# Installation and execution

The tested primary reference environment uses Python 3.13.5 and R 4.5.1. Use an isolated Python environment with the supplied requirements. The Python and R XGBoost packages have separate version requirements.

```console
python -m venv ../eeqi-python
# Activate the environment for your operating system.
python -m pip install -r requirements.txt
python run.py verify
```

Prepare R 4.5.1, and make Rscript available in the terminal PATH. Set R_LIBS_USER to an isolated, existing, writable directory. For Windows PowerShell:

```powershell
$env:R_LIBS_USER = Join-Path (Resolve-Path ..).Path 'R-eeqi-library'
New-Item -ItemType Directory -Path $env:R_LIBS_USER -Force
Rscript --vanilla code/install.R reproduce
python run.py reproduce --out ../EEQI_recomputed
```

For Linux, set `export R_LIBS_USER="$(pwd)/../R-eeqi-library"` and create that directory first. The installer contacts CRAN only when explicitly invoked. R xgboost 1.7.11.1 may require a compiler toolchain (Rtools45 on Windows) and development libraries. Package versions are recorded in R_VERSIONS.csv. The installer has not been independently verified on a clean Windows installation. Do not edit the code to insert local drive paths.

A successful run creates numerical outputs and logs in a new external directory. Local logs may contain paths and should not be deposited. Small differences in models can arise from different numerical implementations or dependency versions. Treat the archived new results as the reference for this version and review any rerun discrepancies.


If Rscript is installed but not on PATH, use the executable's actual path with `python run.py reproduce --rscript "/path/to/Rscript" --out ../EEQI_recomputed` (or set RSCRIPT). On Windows use the actual path to Rscript.exe. For the optional sensitivity and figure workflows see SENSITIVITY.md and FIGURES.md. The main archive remains immutable; use fresh external output paths. For Fig. S2 install Matplotlib and Pillow in the existing analysis/figure environment; the exact successful rendering versions are in figures/reference/FigS2_layout/FigS2_QA.json. No R or GIS dependency is required for the standalone Fig. S2 renderer.

## Unified plotting
For the main analysis install requirements.txt; for figures additionally install `pip install -r figures/requirements_figures.txt`. To render geographic maps from GIS inputs, also install `pip install -r figures/requirements_gis.txt`. Fig. 4b and the explicitly selected flat Fig. 8 alternatives additionally support the GDAL CLI. Default 3-D Fig. 8, Figs. 5 and 6 require the GIS Python libraries. The complete rendering command includes Fig. 4b; use `--render 4` for that panel alone. The standalone Fig. S2 tested environment is separately recorded. The added GIS requirements specify compatible package ranges rather than falsely asserting a newly tested environment; check the original accepted reference outputs after rendering. E1 sensitivity additionally requires networkx==3.4.2.

## Verify the archived module model without refitting

After installing requirements.txt, run from the package root:

```console
python -B verify_archived_module.py
```

The read-only script loads the distributed final UBJ model, joins the archived imputed model matrix and signed reference TreeSHAP values by HydroID, and checks the 187 × 21 contribution matrix with a maximum absolute tolerance of 1e-6. It does not use R, rerun spatial cross-validation, or write results. This is distinct from independent refitting; see LOCAL_REPRODUCTION.md for the recorded local refit discrepancies.
