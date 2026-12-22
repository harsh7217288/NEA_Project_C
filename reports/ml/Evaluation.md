# Predicting catalog hazard labels

Tuned XGBoost won on validation F2 (0.700). At a cutoff of 0.12795306742191315
it caught 1,733 of 1,768 hazardous test encounters and generated 3,717 false alarms.
About two thirds of alerts were incorrect. Counts are per encounter, so frequently
observed objects contribute more. This experiment estimates generalization to unseen
objects in the same snapshot. It does not establish future impact probabilities.

## Training observations

- **Overview** shows 8,840 positives among 90,836 complete rows (9.73%).
  Predicting all negatives would achieve 90.27% accuracy and zero recall.
- **Distributions** show a long upper diameter tail (skew 47.16, maximum lower
  bound 37.89 km). Both size axes use logarithmic scales. Median lower bounds
  were 0.202 km for positives and 0.040 km for negatives. Corresponding medians
  were H 20.6 and 24.1, speed 58,319 and 42,415 km/h, and separation 41.4 and
  37.5 million km. Speed skew was 0.92 and separation skew −0.05.
- **Scatter and interactive encounters** show overlapping speeds and separations.
  The larger median separation among positives cautions against a simple proximity rule.
- **Correlation** gives nearly perfect linear dependence between bounds. U/L
  stays within 0.000001 of √5. The standard deviation of log10(L)+H/5 is
  below 1e-8, consistent with [magnitude-based sizing](https://cneos.jpl.nasa.gov/tools/ast_size_est.html).
  Pearson correlation of L with H (−0.51) masks that nonlinear dependence.

[JPL's definition](https://cneos.jpl.nasa.gov/about/neo_groups.html) uses Earth
MOID ≤ 0.05 au and H ≤ 22. This table lacks MOID. A single encounter separation
cannot replace minimum orbital intersection distance. There are 90 positive rows
above H 22, with no documented explanation here. Retain the historical labels.
H and diameter encode a definition component, so apparent skill partly reflects
reconstructing a rule. These fields must be available at inference.

## Selection and diagnostics

Seed 42, object-disjoint stratified folds, approximately 60/20/20 by row.
All fitting used training rows only. The ablation figure compares validation
average precision (AP) for one addition at a time. Compact retains speed,
separation and H. Logs replaces all inputs with the three logs. Removing both
size and H drops AP from 0.479 to 0.196. Energy proxy raises AP to 0.489.
Unit conversions alone add no information. Small changes can arise from tree
binning or column sampling. These differences lack independent significance tests.

Twelve random configurations competed on mean three-fold grouped training AP.
The selected shallow trees used unit positive weight. Validation F2 optimized
each cutoff, emphasizing recall. The same validation set guided features and
thresholds, and CV informed tuning, so both estimates can be optimistic.
The **fit** plot shows forest AP falling from 0.926 in training to 0.481 in CV,
versus 0.534 to 0.503 for tuned boosting. Limited depth appears to reduce
overfitting while retaining nonlinear size and distance effects.

[Validation](validation.csv) and [test metrics](metrics.csv) include positive-class
scores and confusion counts. The **threshold** plot shows the cost of recall.
Near 0.499 validation precision reached 0.722 but recall fell to 0.161.
The **metrics and confusion** figures show the dummy's constant score flags
everything under F2 optimization. Forest missed three fewer positives than
tuned boosting but produced 167 more false positives. False negatives had median
speed 19,806 km/h and H 22 versus 56,984 and 20.5 for true positives.
False positives resembled true positives in H (20.4) but had larger median
separation (50.4 versus 40.3 million km).

**ROC, PR and calibration** show tuned boosting leads on test AP (0.473) and
ROC AUC (0.907). Brier loss was 0.063 versus 0.088 for the prior. A lower
Brier loss alone cannot guarantee calibration. Validate on fresh data before
displaying probabilities.

**Importance and TreeSHAP** use 1,500 seeded test rows for explanations.
Minimum diameter led normalized gain (0.555). Jointly shuffling bounds and H
preserves their linkage and reduces AP by 0.334 over five repeats, compared
with 0.098 for separation and 0.012 for speed. The energy proxy is recomputed.
Minimum diameter also had the largest mean absolute log-odds contribution (2.14)
and raised the margin by 0.85 at index 11820. Correlated inputs can divide
credit arbitrarily. These explanations describe model behavior only.
