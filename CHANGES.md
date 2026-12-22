# Changes vs. the original notebook

The original notebook (`HOSING_DATA_preprocess.ipynb` — filename typo
corrected in the repo copy) was rebuilt as
`notebooks/housing_price_prediction.ipynb`. The author's code, cleaning
choices, log-transformed count features, `pd.get_dummies` encoding and
Linear Regression model are preserved. Only the targeted fixes and
clearly-marked additions below were applied, then the notebook was
executed cleanly top to bottom (40 code cells, execution counts 1–40,
no errors, 6 plots).

## Investigation findings

- **Original metrics reproduce exactly** on the supplied `housing.csv`:
  R² 0.6639, MSE 4,596,121,607.6877, MAE 48,896.4407, MAPE 28.2235, and
  5-fold CV R² scores [0.6888, 0.6242, 0.6819, 0.6638, 0.6739]
  (mean 0.6665).
- **The "[LOG SCALE METRICS]" heading was a mislabel.** Only three
  *features* (`total_rooms`, `total_bedrooms`, `population`) are
  log-transformed; the target `median_house_value` is modeled on the
  original dollar scale, which is why MSE is ~4.6e9. The heading now
  reads "[ORIGINAL SCALE METRICS - US dollars]" and RMSE ($67,795) was
  added. No metric values changed.
- **No fitted-preprocessing leakage in the original flow.** The log
  transform fits no parameters and `get_dummies` only enumerates
  categories, so transforming train and test separately was safe. The
  imported `StandardScaler` was never used. An added leakage-free
  pipeline CV (per-fold median imputation + scaling + one-hot on all
  20,640 rows, shuffled folds) gives R² 0.6573 ± 0.0258, slightly below
  the author's drop-rows approach (0.6662 on the same folds) — so
  dropping the 207 rows (1.0%) with missing `total_bedrooms` was the
  better choice for this model and is kept.
- **Dummy columns happened to align** (all five `ocean_proximity`
  categories, including the 5-row `ISLAND`, appear on both sides of
  this split), but `get_dummies` run separately on train and test
  breaks whenever a rare category is missing from one side. The test
  call also omitted `columns=['ocean_proximity']` and only worked
  because it was the sole object column.
- **Target capping:** 965 rows (4.7%) sit exactly at the $500,001 cap
  and 1,273 at the `housing_median_age` cap of 52. The 191 capped test
  rows are predicted at $405,783 on average — documented as a
  limitation; the author's data handling is unchanged.
- **Variable shadowing:** the original CV cell assigned its result to
  `r2_score`, shadowing the imported metric function.
- **`df.info` without parentheses** displayed the bound method instead
  of the DataFrame summary.
- **pandas 3 compatibility:** `drop(columns=..., inplace=True)` is
  deprecated.

## Fixes

- **Data path:** `C:/Users/Lenovo/Downloads/Csv_Data/housing.csv`
  replaced with the relative path `../data/housing.csv`; the CSV is in
  `data/`.
- **Metric label corrected** from "[LOG SCALE METRICS]" to
  "[ORIGINAL SCALE METRICS - US dollars]"; RMSE added. Values unchanged.
- **Dummy alignment:** test encoding now passes
  `columns=['ocean_proximity']` explicitly and
  `X_test = X_test.reindex(columns=X_train.columns, fill_value=0)`
  aligns test columns to train (no-op on this split, protective in
  general).
- **`r2_score` shadowing fixed:** CV result renamed to `cv_r2_scores`,
  with mean ± std printed (0.6665 ± 0.0227).
- **`df.info` → `df.info()`**; `inplace=True` drops converted to
  assignments; bare dataframe displays trimmed to `.head()`; plot
  titles/labels and `tight_layout` added to the author's charts
  (histograms, both correlation heatmaps, location scatterplot).
- **Markdown narrative added throughout** (the original had two
  one-line headings): dataset background and capping, cleaning
  rationale, EDA interpretation, encoding baseline (`<1H OCEAN`),
  evaluation explanation and a conclusion with limitations.

## Additions (clearly marked in the notebook)

- **Target-capping check:** 965 rows at $500,001 (4.7%), 1,273 at the
  age cap of 52, with the censoring implication explained.
- **Median baseline:** predicting the training median gives
  R² −0.0559 / MAE $90,013, so the linear model's $48,896 MAE is a
  ~46% error reduction.
- **Coefficient table:** raw and standardized coefficients sorted by
  magnitude (latitude −$65,636, longitude −$63,726, log
  `total_bedrooms` +$94,349, `median_income` +$80,828 per SD;
  `INLAND` −$31,927 vs baseline; `ISLAND` +$171,739 on 3 training
  rows, flagged as meaningless), with the rooms/bedrooms collinearity
  caveat.
- **Residual analysis:** actual-vs-predicted and residuals-vs-predicted
  plots (mean residual +$1,648, largest absolute error $493,184;
  capped test rows predicted at $405,783 on average vs $500,001 actual).
- **Leakage-free pipeline CV:** median imputation + log transform +
  scaling + one-hot inside shuffled 5-fold CV on all 20,640 rows,
  R² 0.6573 ± 0.0258 — validates the author's drop-rows choice.
  (Shuffled folds are essential: the raw file is geographically
  ordered, so unshuffled folds are geographic blocks and score far
  lower for reasons unrelated to preprocessing.)
- **Random Forest comparison** (300 trees, same split/features):
  R² 0.8278, MAE $31,486, MAPE 17.19%, with feature importances
  (`median_income` 0.487, `INLAND` dummy 0.142, longitude 0.111,
  latitude 0.107). Marked as an extra; the main model remains the
  author's Linear Regression.
- **Conclusion section** with results, preprocessing verdicts and
  limitations (censoring, 1990 snapshot, block-group medians, dropped
  `households`, rare `ISLAND`, spatial split optimism, unconfirmed
  dataset licence).

## Verification

- Executed cleanly top to bottom: 40 code cells, counts 1–40, no
  errors, 6 plots rendered (one environment-only matplotlib
  Axes3D warning from the execution machine was stripped from the
  stored outputs; it is not produced by the notebook code itself).
- Author's original metrics and CV fold scores reproduce exactly;
  the only changed outputs are the corrected metric heading, the
  added RMSE, and the marked additions.
- Original notebook and dataset were not modified; the repo copy is
  the only changed artifact. Nothing has been published.
