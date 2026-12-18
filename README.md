# EEQI watershed analysis — v1.1.0 (R16.2)

Reproducibility package for *A Spatially Explicit Framework for Diagnosing Watershed Eco-Environmental Constraints Across Focal, Neighborhood, and Upstream Contexts*. The scientific reference is the final reference analysis (v1.1.0); R16.1 added the archived-model verification entry point and local reproduction assessment. R16.2 removes all pre-rendered figure images and rebuilds the public Fig. 8 maps from vector inputs; no scientific results change. This submission edition includes the public processed data and reproducibility code. Raw land-use and ECR spatial layers, Fig. 4 plotting code and the original Fig. 8 display-partition GPKGs are excluded. A minimal, authorized 190-unit display shapefile and assignment table are supplied as an optional cartographic input.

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

The commands check the archive, verify the archived module model's TreeSHAP values without training, rerun the main numerical analysis, refit Appendix E sensitivity analyses and prepare/render figures from the frozen reference, respectively. Refit outputs are never substituted automatically for the validated reference. Review run logs and numerical comparisons before interpreting any refit. For a lighter, non-GIS figure rendering test use `--render 3 7 --render-s2`. Fig. 8 defaults to flat thematic maps of the 187 analytical subwatersheds. Use `--render 8 --fig8-display 190` to draw the alternative 190 display units. Both use the same 187-record statistical results and neither recreates the original 3-D cartographic perspective pixel for pixel. No finished figure or cached PNG is distributed. Fig. 4 numerical analyses remain reproducible, but its rendering is excluded. Geographic rendering requires GIS Python dependencies; see [docs/FIGURES.md](docs/FIGURES.md).

## Reproduction assessment

The archived 21-feature fitted model is distributed so that its formal TreeSHAP predictions can be independently checked against the 187-subwatershed input matrix. On a Windows 11 local reproduction run (Python 3.13.5, XGBoost 3.3.0), the maximum absolute discrepancy in the 187 × 21 TreeSHAP matrix was approximately 1.29e-8 (tolerance: 1e-6). In the R16.1 Windows check, all 48 reference numerical figure tables and the six public figures were successfully reproduced using the frozen results. The Fig. 8 map presentation was subsequently revised for R16.2.

An independent refit with the same input matrix and fixed training contracts produced a different module model (spatial OOF R² 0.986237475 versus the archived 0.984096008); 19 subwatersheds changed their dominant diagnostic profile. The main spatial attribution ordering and leading constraint category were preserved, but exact refit parity is not established. The cause of the difference has not been isolated. The archived model and results are the scientific reference; the refit is an independent execution check, not a replacement for the reference. The verification script evaluates the archived model, not the original cross-validation refit. See [local reproduction assessment](docs/LOCAL_REPRODUCTION.md).

## Contents

- `code/`, `data/`, `results/`: main numerical workflow, input tables, fitted models, predictions, SHAP and constraint diagnosis.
- `extensions/`: Appendix E sensitivity code, shared distance data and reference outputs.
- `figures/`: numerical source tables for Figs. 3–8 and S2, rendering code and authorized inputs for Figs. 3, 5–8 and S2. Figs. 1–2, 4 and S1 are excluded from rendering.
- `tables/`: final paper tables S9–S13 and associated statistics.
- `docs/`: [workflow](docs/WORKFLOW.md), [data sources](docs/DATA.md), [table inventory](docs/TABLES.csv), [paper-table mapping](docs/PAPER_TABLES.md), [figure inputs](docs/FIGURE_INPUTS.md) and validation notes.

The final 21-predictor module and 52-predictor indicator models reconstruct an index derived from their inputs; SHAP describes model predictions, not causal effects. ECR context is joined only after diagnosis. The data and geographical figures are subject to the data scope in [DATA_LICENSE.md](DATA_LICENSE.md). No repository DOI has been assigned.
