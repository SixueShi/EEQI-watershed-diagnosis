# Release notes

## v1.1.0 (R16.4) — final public figure rendering update

- Adds the complete EEQI, river and drainage-boundary legend to the standalone Fig. 4b.
- Regenerates the three-dimensional Fig. 8 maps from the approved 190-unit display SHP and assignment CSV, with the accepted statistical panels and rank-height convention. Explicit 187- and 190-unit flat-map variants remain available.
- Integrates both renderers into the single execution entry point; removes obsolete external geometry and cache contracts. Scientific data, analysis code, models and reference results are unchanged. No finished figure images are included.

## v1.1.0 (R16.3) — public figure rendering update

- Adds the independent Fig. 4b EEQI renderer and includes panel b in `--render 4` and `--render-all`.
- Uses the already released subwatershed and river geometries, archived class assignments, drainage-system labels and Moran statistics; no new spatial layer is distributed.
- Updates the execution instructions and manifest. The scientific inputs, calculation code, fitted models, reference results and supplementary tables are unchanged. Fig. 4a and 4c rendering remains excluded; finished figures and image caches are not included.

## v1.1.0 (R16.2) — public research package

- Final analysis for 187 subwatersheds: two-stage PCA, EEQI, spatial predictors, spatial cross-validation, XGBoost, TreeSHAP, diagnostic profiles and ecological conservation context comparisons.
- Includes Appendix E sensitivity analyses, archived fitted models, reference numerical results, and supplementary tables.
- Includes reproducible figure inputs and code for Figs. 3, 5–8 and S2. Fig. 8 defaults to 187 analytical boundaries with an optional 190-unit cartographic variant. Finished figures, original restricted source layers and PNG caches are not distributed.
- Includes file integrity checks, archived-model verification, execution instructions, and an assessment of independent refitting in docs/LOCAL_REPRODUCTION.md.
