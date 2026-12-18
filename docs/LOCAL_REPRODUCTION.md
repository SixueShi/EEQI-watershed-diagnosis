# Local reproduction assessment — 18 December 2026

Scientific reference: final reference analysis (v1.1.0). This record describes the R16.1 Windows assessment. R16.2 retains those scientific inputs/results, changes the public Fig. 8 rendering method, and excludes pre-rendered figure images. R16.3 adds the Fig. 4b renderer; R16.4 completes its legend and updates Fig. 8 rendering. Both retain these scientific inputs/results and computational workflows unchanged.

## Runtime and results

The local Windows 11 run used Python 3.13.5, R 4.5.1, NumPy 2.1.3, pandas 2.2.3, Python XGBoost 3.3.0 and R xgboost 1.7.11.1. The following checks were reviewed against the distributed reference:

| Check | Local assessment |
|---|---|
| Seven integrated module scores and EEQI | Byte-identical |
| 21-predictor matrix, spatial folds and imputed model inputs | Numerically identical under CSV parsing |
| 52 selected indicators, indicator model and OOF performance | Matched; indicator R² 0.977512862 |
| Full independent module-model refit | Completed; exact parity not achieved |
| Archived module model, 187 × 21 TreeSHAP | User-executed parity test passed; max absolute error ~1.29e-8, mean ~2.36e-10, tolerance 1e-6 |
| Appendix E1 | 7,000 bootstrap fits completed; fitted range and bootstrap values can differ, all seven distance-decay scales remained weakly identified |
| Appendix E2 and Table S10 | Matched the accepted same-run sensitivity reference; E2 is distinct from the formal primary U1 refit |
| 48 numerical figure source tables | Matched within 1e-10; largest difference 2.84e-14 |
| Figs. 3, 5–8, S2 | Rendered successfully from frozen results |

## Distinguish archived-model verification from independent refitting

The archived final model file, imputed matrix and signed SHAP table allow direct independent calculation of the formal TreeSHAP attribution values. Run `python -B verify_archived_module.py`. This check does not validate the independent refit or reproduce its spatial OOF predictions.

The independently trained module model gave a different OOF R² (0.986237475 vs 0.984096008 archived), RMSE (0.043397 vs 0.046651), and MAE (0.033535 vs 0.035781). The relative attribution shares changed from 90.0035%, 8.9848% and 1.0118% to 90.3044%, 8.3914% and 1.3042% for focal, neighborhood and upstream. The ordering and leading constraint category remained unchanged, but 19 of 187 dominant profiles differed, and some ECR statistics differed. These deviations are not treated as rounding errors or exact result parity. Threading/runtime behavior is a possible explanation, not a verified cause.

The distributed formal model and its outputs are used for all paper tables and frozen-reference figure rendering. Refitted results are written separately, and neither refit metrics nor the independent sensitivity models replace the primary scientific reference. The source release is unchanged. For future independent execution, use the pinned dependencies and compare the full results, not only aggregate R². No proprietary spatial data or private logs are distributed.

The recorded archived-model numerical result is based on the user-executed local verification; the new script is a packaged form of that check with additional input validation. The cloud build did not execute XGBoost inference.
