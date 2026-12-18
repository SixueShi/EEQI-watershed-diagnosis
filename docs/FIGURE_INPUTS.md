# Figure input coverage

All scientific results are derived from the final 187-subwatershed reference. The following is the submission scope:

| Figure | Numerical preparation / rendering | Input coverage |
|---|---|---|
| 1, 2, S1 | Outside rendering scope | Not included |
| 3 | prepare_fig3_6.py / draw_fig3.py | Stage-2 PCA, EEQI, CHEQ/EQI and labels |
| 4 | prepare_fig3_6.py / classify_eeqi_jenks.py / draw_fig4b.py | Numerical classification, Moran's I, quartile comparisons and spatial gradients; panel b renderer uses existing subwatersheds, rivers and drainage-system labels, including the complete legend. Panels a and c and the source land-use map are excluded from rendering. |
| 5, 6 | prepare_fig3_6.py / draw_fig5.py / draw_fig6.py | Module and indicator SHAP, subwatershed boundaries and rivers in assets/Fig5_6_geometry/ |
| 7 | prepare_fig7.py / draw_fig7_updated.py / regenerate_fig7_loess.R | Indicator values, scaling, signed SHAP, versioned LOESS fit |
| 8 | prepare_fig8.py / draw_fig8_final.py / draw_fig8_public_maps.py / fig8_statistical_panels.py / assemble_fig8.py | ECR context CSV, signed attribution profiles, statistical sources, 190-unit display SHP and assignment CSV (default 3-D renderer); optional flat maps with 187 or 190 units. No PNG caches. Original display-partition GPKGs excluded. |
| S2 | prepare_figS2.py / draw_figS2.py / verify_figS2.py | Standardized Stage-1 inputs, PCA orientation, fonts, display parameters |

Fig. 8 has 187 analytical subwatersheds. The 190 display units are purely cartographic; HydroIDs 27, 112 and 136 each have two display parts. The SHP retains only HydroID and DisplayID. The accompanying CSV stores the analytical and display context separately; these differ for nine display units. Scientific values are inherited from the parent HydroID, and statistical panels are calculated from 187 records. Original ECR boundaries and original display-partition GPKGs are not distributed. No pre-rendered figures or map images are included. Fig. S2 numerical layout tables are in figures/reference/FigS2_layout/. Geographic inputs are independent of the numerical workflow.
