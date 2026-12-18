# Figure source and rendering
The portable launcher uses the frozen results in this release. Numerical preparation does not train models or depend on GIS input. It includes a Fisher–Jenks dynamic-programming classifier minimizing the unweighted within-class sum of squared deviations, with identical values never split. First interval closed; subsequent intervals left-open/right-closed. Legend labels are rounded only for display.

```console
python -B figures/run_figures.py --out ../figure_tables
python -B figures/run_figures.py --out ../figure_3_7 --render 3 7
python -B figures/run_figures.py --out ../figure_with_s2 --render-s2
python -B figures/code/prepare_figS2.py --out ../FigS2_tables
python -B figures/code/draw_figS2.py --out ../FigS2_render
python -B figures/code/verify_figS2.py --rendered ../FigS2_render
```
NumPy, pandas and SciPy use requirements.txt versions. Install matplotlib==3.10.0 and Pillow for figure generation. To recalculate Fig. 7 LOESS rather than use the versioned 250-point-per-panel R fit, pass --refit-loess with Rscript available. Fig. S2 source is prepared from the frozen standardized tables and loadings; the R Stage-1 code also has per-module plots enabled by EEQI_PLOTS=1 when run with the required EEQI_ROOT and EEQI_WORK variables. The four-panel composition is generated at run time; no pre-rendered image is included.

## Geographic rendering and distribution scope

Fig. 5 and Fig. 6 use approved subwatershed boundaries and rivers (assets/Fig5_6_geometry/). Only necessary fields are retained. Fig. 4 numerical statistics and source tables remain available, but the restricted plotting code and map layers are excluded. Figs. 1, 2 and S1 are also outside rendering scope.

```console
python -B run_all.py figures --out ../figure_maps --render 5 6
python -B run_all.py figures --out ../figure_8_187 --render 8
python -B run_all.py figures --out ../figure_8_190 --render 8 --fig8-display 190
python -B run_all.py figures --out ../all_figures --render-all
```

Fig. 8 uses 187 analytical boundaries and public rivers by default (two-dimensional thematic maps). The optional 190-display-unit version uses assets/Fig8_display_190/display_units_190.shp and all Shapefile sidecars, plus display_assignment_190.csv, joined by DisplayID and HydroID. Only HydroID and DisplayID are stored in the SHP. The CSV differentiates analytical conservation context from historical cartographic display context; the two differ for nine display units. All thematic values and all statistical panels d–f use the frozen 187-record results. Context-colored outlines indicate assigned contexts, not statutory ECR boundaries. Both public map options preserve the numerical meaning, color schemes, and SHAP range; they do not reproduce the original 3-D heights/camera or map pixels. The historical display geometry differs slightly from the analytical boundary of HydroID 136; never use the display geometry for scientific calculations (see FIG8_DISPLAY_190_QA.json). The new maps require GIS Python libraries or the GDAL CLI; Figs. 5 and 6 require GIS Python libraries. The legacy renderer and its contracts remain for separately authorized external inputs using --fig8-geometry or --fig8-cached-maps; the original GPKGs and PNG caches are not distributed. Review all generated outputs. See FIGURE_INPUTS.md.

## Fig. S2 — reproducible Stage-1 PCA ordination diagnostics

The standalone renderer uses only the frozen standardized Stage-1 matrices and retained-PC loading orientation contract. It rebuilds 13 numerical tables, matches the packaged reference within an absolute tolerance of 1e-10, and draws four panels (ecological functioning, environmental quality, landscape configuration, socioeconomic activity). It does not change PC signs, reweight modules, or modify any EEQI values. These are Stage-1 PC1 and PC2 scores, not Stage-2 integrated EEQI values. The separate composite socioeconomic score orientation rule remains unchanged.

Each scatter point is a scored record; the landscape panel has 748 rows (187 subwatersheds x four landscape levels), and each other panel has 187 rows. Group ellipses retain the original normal data ellipse definition (sample covariance, radius sqrt(2 * F(0.95; 2, n-1))), not a confidence interval of the group mean. Loading arrows multiply original PCA loading components by 0.75 (landscape) or 0.80 (other modules) times the smaller PC1/PC2 score range. Arrow endpoints are recorded exactly; dense labels use explicitly recorded positions and thin leaders. Landscape metric-to-type mapping, group centroids and colors retain the original plotting conventions. The original two-column/four-panel order, zero axes and 95% ellipses are preserved; drainage-system names and PC axis labels are standardized.

The renderer generates a PNG (8400 x 8400, 600 dpi), vector PDF and SVG with editable text in the requested output directory. Only reference arrow/ellipse/label CSVs and FigS2_QA.json are distributed in figures/reference/FigS2_layout/. The default verify_figS2.py checks the numerical reference; pass --rendered to check newly generated images as well. The Python renderer uses the bundled Liberation Sans Regular and Bold fonts (SIL OFL 1.1; license in figures/fonts/). The SVG has editable text; install the bundled fonts when viewing/editing it outside the renderer, or use the PDF with embedded fonts for stable cross-platform appearance. For Fig. S2, use NumPy, pandas and SciPy plus Matplotlib and Pillow. The figure was generated with the versions recorded in FigS2_QA.json; a separate exact tested rendering dependency list is figures/requirements_figS2_tested.txt (Python 3.12.16). Use a separate environment if those versions conflict with the primary analysis environment. The reference analysis requirements are not changed. No R or external map inputs are needed for Fig. S2.
