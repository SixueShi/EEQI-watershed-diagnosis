# Appendix E: hydrologic-distance sensitivity
The analyses start at the processed subwatershed scale. E1 and E2 share the single distance table at extensions/distance_decay/shared/ancestor_pairs_distance.csv and reference the same primary model input contracts; there are no duplicate input copies. E1 uses 1,895 flow-connected ancestor pairs, 182 edges, 187 subwatersheds and 90 focal clusters (97 headwaters). E2 derives area-only, direct-upstream and exponential weights from the same scores and pair table. The two DrainID remap rows preserve the previously checked 74→75 and 184→177 remappings; the original GIS source export and hydrologic delineation are outside this archive. All sensitivity model specifications are refitted using identical fixed folds, parameters and boosting rounds; the primary analysis reference is stored under results/.

## Check archived sensitivity results

`python -B verify_extensions.py` checks the 29 scenario OOF and SHAP summaries and all four Table S10 rows, without model training.

## Run from package root
```console
python -B extensions/distance_decay/E2/run_R10B.py --verify-inputs-only --out ../E2_input_check
python -B extensions/distance_decay/E1/run_R13B.py --verify-inputs-only
python -B extensions/distance_decay/E2/run_R10B.py --out ../E2_recomputed
python -B extensions/distance_decay/E1/run_R13B.py --out ../E1_recomputed
```
Use the Python versions in requirements.txt; E1 additionally needs networkx==3.4.2 and matplotlib==3.10.0. E1 validates the fixed scientific input matrix, graph, pair coverage, quantified distance range and remap evidence. It recomputes the 12-bin empirical variograms, exponential fits, 7 × 1,000 focal-cluster bootstrap replicates, 25-point distance grid and four weight-function checks. E2 fits the representative P25/P50/P75 decay scenarios, together with the no-decay reference and other predictor-set checks. Output steps are intentionally separate and never overwrite reference data. Review the QA JSON and result manifests. The independent variogram helper is optional; run from a fresh folder outside the release.

## Interpretation
No common H was identified (0/7 modules meet all identification rules). The 25 candidates span 43.0–468.7 km; local stability extends 211.5–468.7 km up to the upper boundary, without identifying an optimum. Table S10 uses all four rows from the E2 sensitivity run. Absolute contributions are computed over all 187 subwatersheds; individual upstream share of combined neighborhood and upstream absolute SHAP is summarized over 90 non-headwaters. Primary upstream context is area-weighted and without decay. These variables describe diagnostic spatial context, not routed transport or causal effects.
