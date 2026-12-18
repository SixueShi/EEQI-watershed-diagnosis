# EEQI watershed analysis — v1.1.0 (R16.4)

Reproducibility package for *A Spatially Explicit Framework for Diagnosing Watershed Eco-Environmental Constraints Across Focal, Neighborhood, and Upstream Contexts*. The scientific reference is the final analysis (v1.1.0). The package includes its results and reproducibility code. R16.4 restores the complete Fig. 4b legend and regenerates the original three-dimensional cartographic layout of Fig. 8 from the authorized 190 display-unit shapefile and assignment table. Scientific data, calculation code, fitted models and statistical results are unchanged. Raw land-use and ECR spatial layers, Fig. 4a and 4c plotting code, the original Fig. 8 partition GPKGs and all pre-rendered figures are excluded.

The numerical workflow begins with processed indicators for 187 subwatersheds, fixed spatial relations and analysis input contracts. Original raster preparation, hydrological delineation, ECR overlay, field data collection and ecological/hydrological model calibration are outside its scope.

## Run

From the extracted package root, install dependencies according to [docs/INSTALL.md](docs/INSTALL.md). Use new output directories outside the archive:

```console
python -B run_all.py verify
python -B verify_archived_module.py
python -B run_all.py reproduce --out ../EEQI_recomputed
python -B run_all.py sensitivity --out ../EEQI_sensitivity_recomputed
python -B run_all.py figures --out ../EEQI_figures --render-all
```

The commands check the archive, verify the archived module model's TreeSHAP values without training, rerun the main numerical analysis, refit Appendix E sensitivity analyses and prepare/render figures from the frozen reference, respectively. Refit outputs are never substituted automatically for the validated reference. Review run logs and numerical comparisons before interpreting any refit. For a lighter, non-GIS figure rendering test use `--render 3 7 --render-s2`. Fig. 8 defaults to manuscript-style three-dimensional rendering from the 190 cartographic display units; heights encode conservation-context mean EEQI ranks, not actual elevation or scaled EEQI. Explicit alternatives are flat maps using `--render 8 --fig8-display 187` or `--render 8 --fig8-display 190`. All modes use the same 187 analytical subwatersheds. No finished figure or cached PNG is distributed. Use `--render 4` for Fig. 4b with the full legend, or run `python -B figures/code/draw_fig4b.py --out ../EEQI_fig4b` directly. The numerical analyses for all Fig. 4 panels remain reproducible. Geographic rendering requires GIS Python dependencies; see [docs/FIGURES.md](docs/FIGURES.md).

## Reproduction assessment

The archived 21-feature fitted model is distributed so that its formal TreeSHAP predictions can be independently checked against the 187-subwatershed input matrix. On a Windows 11 local reproduction run (Python 3.13.5, XGBoost 3.3.0), the maximum absolute discrepancy in the 187 × 21 TreeSHAP matrix was approximately 1.29e-8 (tolerance: 1e-6). In the R16.1 Windows check, all 48 reference numerical figure tables and the six public figures were successfully reproduced using the frozen results. The Fig. 8 map presentation was subsequently revised for R16.2.

An independent refit with the same input matrix and fixed training contracts produced a different module model (spatial OOF R² 0.986237475 versus the archived 0.984096008); 19 subwatersheds changed their dominant diagnostic profile. The main spatial attribution ordering and leading constraint category were preserved, but exact refit parity is not established. The cause of the difference has not been isolated. The archived model and results are the scientific reference; the refit is an independent execution check, not a replacement for the reference. The verification script evaluates the archived model, not the original cross-validation refit. See [local reproduction assessment](docs/LOCAL_REPRODUCTION.md).

## Contents

- `code/`, `data/`, `results/`: main numerical workflow, input tables, fitted models, predictions, SHAP and constraint diagnosis.
- `extensions/`: Appendix E sensitivity code, shared distance data and reference outputs.
- `figures/`: numerical source tables for Figs. 3–8 and S2, rendering code and authorized inputs for Figs. 3, 4b, 5–8 and S2. Figs. 1–2, 4a, 4c and S1 are excluded from rendering.
- `tables/`: final paper tables S9–S13 and associated statistics.
- `docs/`: [workflow](docs/WORKFLOW.md), [data sources](docs/DATA.md), [table inventory](docs/TABLES.csv), [paper-table mapping](docs/PAPER_TABLES.md), [figure inputs](docs/FIGURE_INPUTS.md) and validation notes.

The final 21-predictor module and 52-predictor indicator models reconstruct an index derived from their inputs; SHAP describes model predictions, not causal effects. ECR context is joined only after diagnosis. The data and geographical figures are subject to the data scope in [DATA_LICENSE.md](DATA_LICENSE.md). No repository DOI has been assigned.
