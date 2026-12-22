# ML phase log

1. Audited the existing inspection notebook and restored missing Kaggle data.
   data/Dictionary.md and reports/ml/metadata.json document 90,836 × 10.
2. src/train.py verified zero missing, duplicate or rejected rows. Kept 63,413
   additional observations beyond one per ID. Excluded identifiers and both
   constants on every row. Encoded all targets and kept groups separately.
   reports/ml/splits.csv confirms 16,454 / 5,484 / 5,485 objects across splits.
3. src/report.py produced training EDA and figures. Extreme sizes were retained
   because skew alone gives no evidence of bad measurements.
4. src/asteroid.py computes 12 candidates row by row. Validation AP selected
   the energy proxy alongside original inputs. See reports/ml/ablation.csv.
5. src/train.py fit four baselines. Only logistic regression needed fold-fitted
   scaling. Trees split by order. Balanced weights avoid inventing synthetic
   encounters across dependent size fields. The dummy preserves the prior.
6. reports/ml/search.csv records weighted XGBoost alternatives. Threshold tuning
   selected shallow boosting by validation F2 before held-out scoring.
7. reports/ml/Evaluation.md discusses metrics, diagnostic plots, errors and proxy
   leakage. Native XGBoost contributions avoid a separate SHAP runtime.
8. models/asteroid.joblib and src/example.py support raw inference. Four tests
   in tests/test_asteroid.py passed including reload parity. Executed the new
   notebooks/02_grouped_analysis.ipynb with generated results on macOS arm64.
   Windows and Linux remain untested. Original notebook and dashboard untouched.
