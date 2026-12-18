# Verification record

## R16 / R16.1 historical checks

Scientific reference: final reference analysis (v1.1.0). R15B is the immutable comparison archive.

- 20 CSV files projected; 32 unused field instances removed, all retained values/row order verified. Six vector datasets inspected in the private build; 87 redundant attributes removed, with exact retained attributes, WKB geometry, feature IDs/order and matching CRS. The distributed vector subset contains only approved subwatershed boundaries and rivers.
- 49 unused/duplicate file paths removed in the internal edition, including 30 redundant identical copies net. Shared E1/E2 inputs point to canonical tables; obsolete Appendix F.3 and duplicate table copies excluded. Detailed cleanup logs are retained only in the private package.
- Archived primary numerical checks pass: 187 subwatersheds, 21 module predictors, 52 selected indicators, 97 headwaters and 90 non-headwaters; spatial OOF R² 0.984096008 and 0.977512862 for the module and indicator branches.
- Archived Appendix E checks and E1/E2 input-only checks pass; 7,000 stored variogram bootstrap draws, 29 model scenarios, 7,830 OOF rows, 5,423 SHAP rows and four Table S10 sensitivity cases. The common U1 weighting agrees across the compared inputs to 2.22e-16.
- Numerical preparation matches 48 reference plotting tables (absolute tolerance 1e-10). Smoke-rendering for Figs. 3, 7, 8 (accepted map cache) and S2 passes, with identical PNG pixels compared with the private R16 smoke run. Fig. 8 geometry attribute reconciliation passes. GDAL verified all edited geometries.
- Full R/XGBoost refitting and GIS Python map rendering were not executed in the cloud build; a subsequent local Windows run completed both workflows. Archived-model SHAP inference passed, but independent module-model refit parity was not established. All six public figures were rendered using the frozen reference. See LOCAL_REPRODUCTION.md.
- R16/R16.1 excluded Fig. 4 plotting code and layers, Fig. 8 original display-partition GPKGs, and non-input reference composite-image copies. R16.1 used authorized PNG map caches. Those images are no longer present in R16.2. The original internal edition remains separate.

## R16.2 image-free public edition checks

- All scientific data, numerical results, tables and fitted models match the verified reference. Code changes for the public edition are limited to distribution, figure rendering, documentation and output naming. All prior numerical figure reference files are unchanged; three Fig. S2 layout CSVs and the layout QA JSON were relocated without changing their bytes. No model refitting was performed.
- New 190-unit display SHP and assignment CSV: all 187 HydroIDs represented; three split HydroIDs, nine display-context differences; exported polygons preserve the historical display geometry (zero symmetric difference to source geometry in GDAL check). See FIG8_DISPLAY_190_QA.json.
- Both public Fig. 8 modes completed the full launcher using the GDAL CLI fallback in the cloud environment; numerical and layout assertions passed, and panels were visually inspected. The 13 prepared Fig. 8 statistical CSVs are byte-identical across public modes. Main GIS Python backend uses GeoPandas; this cloud run did not exercise that backend.
- Fig. S2 regenerated all three formats and passed numerical layout and exported-file checks. All 51 numerical reference CSVs (48 previous figure tables and 3 S2 layout tables) match regenerated outputs at absolute tolerance 1e-10; max absolute numerical difference 1.14e-13.
- Archive verification includes no finished figures or map caches. The old 3-D rendering implementation is retained for external inputs but was not rerun in R16.2. Public 2-D maps are not pixel-identical to the manuscript map panels.
