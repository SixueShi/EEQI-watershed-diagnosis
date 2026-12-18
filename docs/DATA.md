# Data dictionary and provenance

The study covers 187 hydrologically defined subwatersheds in the Liaohe watershed. The spatial inputs generally describe the period around 2020. See the accompanying paper's Appendix A, Table S1, for the data sources and preprocessing, and Appendix B for ecological indicators. The source descriptions below follow that material. They do not grant redistribution rights.

## Analysis input scope

The processed ecological table contains independently summarized WC and SC values for the 187 subwatersheds. The source-stage analysis begins with these tabular values; original geospatial inputs and their processing are outside the archive.

## Keys, files and units

Read tables as UTF-8 CSV with optional BOM and field quoting. Headers in archived tables preserve their original case and spacing. Use the header map in [TABLES.csv](TABLES.csv). HydroID is the subwatershed key. External summaries call it HYDROID. The redundant legacy GIS row identifiers have been removed where they were not used. The Level field distinguishes four entries per subwatershed in the landscape file. Treat blank or NA upstream fields at headwaters as structurally undefined. Preserve all numeric precision and do not edit CSVs in a spreadsheet.

| Path under data/02_PROCESSED_INDICATORS/ | Data and source family |
|---|---|
| landscape/landscape_all.csv | 748 rows from RESDC land use and FRAGSTATS 4.3 at 30 m. ES, PS, LS and landscape denote ecological, production, living and overall landscapes. Metrics measure largest patch index (LPI), edge density (ED), effective mesh size (MESH), interspersion and juxtaposition (IJI), splitting (SPLIT), patch density (PD), aggregation (AI) and landscape shape (LSI). |
| ecological_functioning/Ecology.csv | Water yield (WY), carbon storage (C_Sto) and habitat quality (HQ) from InVEST 3.14.0 at 30 m. Water conservation (WC), soil conservation (SC), carbon sink (C_Sin) and biodiversity conservation (Bio) from NPP-based calculations, summarized at subwatershed scale. |
| environmental_quality/Environment.csv | SWAT subwatershed total nitrogen (TN) and total phosphorus (TP), CHAP air pollutants at 1 km, and eight trace elements from spatially interpolated field measurements at 30 m. |
| socioeconomic/Social_economy.csv | Population and density (Pop, Pop_den), gross domestic product and density (GDP, GDPD) from RESDC at 1 km. PANDA-China night lights at 1 km give total intensity (TNL), average intensity (ANL) and high-light area (HNLA). Additional fields cover traffic density (TD) and built-up proportion (BLP). |
| indicator_model/candidate_63_base.csv | Transformed values for 63 local predictors. WC is derived by code from Ecology.csv using log1p followed by min–max scaling; the 64-feature order is supplied separately. |

Source values are supplied at the processed table stage. The detailed source information is listed in Appendix A, Table S1 of the paper. Where an exact product accession or original measurement unit is unavailable in the processed inputs, do not infer it from standardized values. Do not infer physical units from standardized model values. EEQI_min_max is the oriented PC1 score and may be negative. The name describes how the inputs were scaled. Model contributions and residuals are on the EEQI score scale. Shares are fractions unless labeled as percentages.

## Spatial and reference inputs

- `data/01_SOURCE_DATA/subbasin_labels.csv` contains only HydroID and the plotting label subbasin extracted from the historical watershed attributes. `headwater_status.csv` contains the archived upstream coverage check. Only the spatial geometries needed for figure rendering are included; raw indicator layers are omitted.
- `data/01_SOURCE_DATA/external_reference/` contains CHEQ and EQI zonal summaries. The external check pairs MEAN with EEQI by ID and reports Pearson correlations. These values never set the PCA orientation. The author confirmed public redistribution of the subwatershed summaries on 18 December 2026.
- `data/01_SOURCE_DATA/ecr/ECR_context_assignment_final_PUBLIC.csv` supplies HydroID and ECR_context. Counts are 49 water-source conservation, 81 soil and water conservation, 26 biodiversity conservation, 15 windbreak and sand fixation and 16 non-ECR. Identifiers remain linkable. The author confirmed public redistribution of these context assignments on 18 December 2026. Raw ECR polygons and original spatial overlays are excluded.
- In the ancestor table the key is the pair of focal_HydroID and upstream_HydroID. The incremental area is in km². The formal U1 weighting uses the incremental area. The Queen table records focal–neighbor HydroID pairs.
- Module predictors have no suffix for focal values, `_lag_Q` for first-order Queen neighbors and `_lag_U1` for cumulative upstream values. The module and local indicator SHAP tables are keyed by HydroID plus feature or predictor, respectively. The profile tables summarize magnitudes of negative contributions. The reported spatial importance shares use absolute contributions of both signs.

## External datasets and attribution
- RESDC (Resource and Environment Science and Data Center): https://www.resdc.cn/ ; land use, population, GDP and built-up cover. Only subwatershed summaries are supplied.
- CHAP (ChinaHighAirPollutants): https://chap-data.github.io/ ; air-pollutant data processed to subwatershed values.
- PANDA-China: https://doi.org/10.1038/s41597-024-03223-1 ; nighttime-light indicators.
- CHEQ 500 m: National Earth System Science Data Center, https://doi.org/10.12041/geodata.190747515712302.ver1.db ; the supplied checksum identifies the actual archived zonal summary (file name includes v2; portal version is ver1).
- EQI: https://doi.org/10.3974/geodb.2026.03.02.V1 ; cite the original dataset and follow its redistribution conditions. The author confirmed permission for the aggregated subwatershed summaries, not the source raster.
- The ecological function, SWAT nutrient, field-derived trace element and road density inputs follow Appendix A; raw data and model calibration are not distributed. Raw land-use and original ECR layers are excluded from the public package.
