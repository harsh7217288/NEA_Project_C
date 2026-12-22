# Encounter data dictionary

[Kaggle snapshot](https://www.kaggle.com/datasets/sameepvani/nasa-nearest-earth-objects),
neo_v2.csv dated 2022-06-17 in the ZIP. The [manifest](../reports/ml/metadata.json)
records the exact SHA-256, dimensions and inferred types. Units follow the dataset
convention and cannot be inferred from these headers alone.

|Field|Type|Meaning and use|
|---|---|---|
|id|int64|Object identifier, grouping only|
|name|string|Designation, excluded|
|orbiting_body|string|Earth reference body in this table, constant|
|sentry_object|bool|Source Sentry monitoring flag, constant false|
|est_diameter_min|float64|L, lower diameter estimate in km|
|est_diameter_max|float64|U, upper diameter estimate in km|
|relative_velocity|float64|S, relative encounter speed in km/h|
|miss_distance|float64|R, encounter separation in km|
|absolute_magnitude|float64|H, absolute visual magnitude in mag, smaller means brighter|
|hazardous|bool|Catalog target, true maps to 1 and false to 0|

The five float fields are required. Reject missing, nonnumeric or nonfinite values,
nonpositive bounds, speed or separation and reversed bounds before division or logs.
Zero speed and separation are outside this model's domain. No imputation or clipping.

|Candidate|Formula|Interpretation|
|---|---|---|
|mean_km|D = (L+U)/2|Midpoint size in km, no distribution assumed|
|span_km|U−L|Width of estimates in km, no confidence level|
|ratio|U/L|Dimensionless relative spread|
|km_s|v = S/3600|Speed in km/s|
|au|R/149597870.7|Separation in au|
|log_size|ln(D)|Natural log relative to 1 km|
|log_distance|ln(R)|Natural log relative to 1 km|
|log_speed|ln(v)|Natural log relative to 1 km/s|
|volume|V = πD³/6|Sphere at midpoint diameter, km³|
|energy_proxy|Vv²/2|Size and speed interaction in km⁵/s², no density assumed, no impact energy estimate|
|size_distance|D/R|Dimensionless relative size|
|speed_distance|v/R|Inverse seconds, speed scaled by separation|

The ratios have no validated collision-risk meaning. Relative speed lacks a direction.
The [correlations](../reports/ml/correlations.csv) and [ablation](../reports/ml/ablation.csv)
show how much these deterministic transformations duplicate existing information.
