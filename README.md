# Housing Price Prediction

Predicting the **median house value** of a California census block group
from its location, housing age, room and bedroom counts, population,
median income and ocean proximity, with a plain **Linear Regression**
model — plus a median baseline, coefficient and residual analysis, a
leakage-free pipeline cross-validation check, and a Random Forest
comparison that shows how much of the error is geography a linear model
cannot express.

## Notebook

| Notebook | What it does |
|---|---|
| [`notebooks/housing_price_prediction.ipynb`](notebooks/housing_price_prediction.ipynb) | Data inspection and target-capping check, cleaning (drop `households`, drop 207 rows with missing `total_bedrooms`), 80/20 split, training-set EDA (histograms, correlation heatmaps, price map), log transform of the skewed count features, one-hot encoding of `ocean_proximity` with train/test column alignment, Linear Regression with original-scale dollar metrics, median baseline, standardized coefficients, residual analysis, 5-fold CV, median-imputation pipeline CV, Random Forest comparison and conclusion |

## Dataset

| File | Shape | Contents |
|---|---|---|
| `data/housing.csv` | 20,640 × 10 | `longitude`, `latitude`, `housing_median_age`, `total_rooms`, `total_bedrooms`, `population`, `households`, `median_income`, `median_house_value`, `ocean_proximity` |

One row is one census **block group** (1990 census), so the target is an
area-level median, not an individual house price. Median house values
range from $14,999 to $500,001 with a median of $179,700. Two dataset
quirks are documented in the notebook: the target is **capped at
500,001** (965 rows, 4.7%, sit exactly at the cap, censoring the most
expensive areas) and `housing_median_age` is capped at 52.
`total_bedrooms` is missing in 207 rows (1.0%); `ocean_proximity` has
five categories, of which `ISLAND` has only 5 rows in total.

> **Dataset source/licence:** the file was provided with the project.
> It is the widely circulated California housing dataset derived from
> the 1990 census (Pace & Barry / StatLib lineage, popularized by
> *Hands-On Machine Learning*), but the exact source and licence of
> this copy are unconfirmed. Confirm the terms before redistributing
> the data publicly; if redistribution is not permitted, replace
> `data/` with a download link and keep the same filename.
>
> **The dataset is not included in this repository** (source/licence
> unconfirmed, so it is not redistributed). To run the notebook(s), obtain
> the dataset from its original source and place it under `data/` with the
> filename(s) shown above.

## EDA highlights

- **Income is the strongest single signal:** `median_income` correlates
  ≈ 0.69 with median house value; no other numeric feature exceeds 0.15
  on its own.
- **Geography is everything else:** expensive block groups cluster on
  the coast (Bay Area, Los Angeles, San Diego); the 6,551 `INLAND`
  block groups are far cheaper, and only 5 block groups are `ISLAND`.
- **Count features are heavily skewed:** `total_rooms` reaches 39,320
  and `population` 35,682, which motivates the author's log transform
  of `total_rooms`, `total_bedrooms` and `population`.
- **Censoring is visible:** a spike of 965 rows at exactly $500,001 and
  1,273 rows at the age cap of 52.

## Methods

- **Cleaning (author's design):** drop `households`; drop the 207 rows
  with missing `total_bedrooms` (20,433 rows remain). A median-imputation
  alternative keeping all rows was tested and performed slightly worse
  (see below), so the original choice stands.
- **Split:** random 80/20 train/test split (`random_state=42`):
  16,346 train / 4,087 test block groups.
- **Features:** `longitude`, `latitude`, `housing_median_age`,
  `median_income`, log-transformed `total_rooms` / `total_bedrooms` /
  `population`, and one-hot `ocean_proximity` (`pd.get_dummies`,
  `drop_first=True`, baseline `<1H OCEAN`, test columns aligned to
  train with `reindex`). The **target is not log-transformed**.
- **Model:** plain `LinearRegression`, no regularization or tuning.
- **Evaluation:** R², MSE, RMSE, MAE and MAPE on the original dollar
  scale; comparison against a train-median baseline; 5-fold CV on the
  training set; an added leakage-free `Pipeline` CV (per-fold median
  imputation + scaling + one-hot, all 20,640 rows, shuffled folds);
  and an added Random Forest (300 trees) on the same split/features.

## Key results

Test set: 4,087 block groups. All numbers are from the executed
notebook in this repository.

| Model | R² | MAE | RMSE | MAPE |
|---|---|---|---|---|
| Baseline (train median) | −0.0559 | $90,013 | — | — |
| **Linear Regression (main model)** | **0.6639** | **$48,896** | **$67,795** | **28.22%** |
| Random Forest (added comparison) | 0.8278 | $31,486 | $48,528 | 17.19% |

The linear model cuts the baseline MAE by about 46%. Five-fold CV on
the training set gives R² 0.6665 ± 0.0227, consistent with the test
split. The leakage-free imputation pipeline on all rows gives shuffled
CV R² 0.6573 ± 0.0258 — slightly below the author's drop-rows approach
(0.6662 on the same folds), confirming both that there was no meaningful
preprocessing leakage and that dropping 1% of rows was the better call
here.

Standardized coefficients put location first (latitude ≈ −$65.6k and
longitude ≈ −$63.7k per standard deviation), then log `total_bedrooms`
(+$94.3k, inflated by collinearity with log `total_rooms`, −$35.4k) and
`median_income` (+$80.8k). `INLAND` block groups are predicted $31,927
cheaper than the `<1H OCEAN` baseline; the `ISLAND` coefficient
(+$171,739) rests on 3 training rows and should be ignored. Residuals
fan out with price and the 191 capped test rows (actual $500,001) are
predicted at $405,783 on average — the censoring ceiling in action.
The Random Forest's jump to R² 0.83 (with `median_income` ≈ 49% of
feature importance) shows the linear model's main weakness is pricing
coastal geography with a single plane.

## Repository structure

```
housing-price-prediction/
├── notebooks/
│   └── housing_price_prediction.ipynb   # EDA + modeling, executed top to bottom
├── data/
│   └── housing.csv                      # 20,640 × 10
├── requirements.txt
├── .gitignore
├── CHANGES.md                           # every fix vs. the original notebook
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook housing_price_prediction.ipynb
```

Run all cells top to bottom; the notebook reads `../data/housing.csv`
and needs no other input. Results are deterministic (fixed split and
Random Forest seeds).

## Limitations

- **Censored target:** 4.7% of rows are capped at $500,001 (age at 52),
  so top-end prices are systematically under-predicted and scores are
  not comparable to uncensored data.
- **1990 snapshot:** prices and demographics describe the 1990 market,
  not today's; each row is a block-group median, not a house.
- **Dropped `households`:** per-household ratios (rooms per household,
  population per household) are known strong features for this dataset
  and were not engineered, following the original design.
- **Rare category and spatial leakage:** `ISLAND` has 5 rows total, and
  a random split mixes neighbouring block groups across train/test, so
  scores are optimistic versus predicting a wholly new region.
- **One linear main model:** no regularization or tuning; the Random
  Forest is a comparison extra, not a tuned final model.
- **Dataset provenance:** exact source/licence of this copy are
  unconfirmed (see the dataset note above).
