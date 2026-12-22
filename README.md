# never-out-of-stock-walmart-forecasting
"Predicting weekly sales 4 weeks ahead for 45 Walmart stores to plan inventory and cut safety stock
# Walmart Demand Forecasting for Supply Chain Planning

**MIS444 — Predictive Analytics in Business | BRAC University**

Predicting each Walmart store's weekly sales **4 weeks ahead** (a typical replenishment lead time), so inventory and safety stock can be planned with less guesswork.

## Business problem

If an order takes 4 weeks to arrive, a store manager must order today for demand a month away. Order too little and shelves run empty; order too much and cash is stuck in stock. Forecast error is exactly what safety stock has to cover, so a better forecast means a smaller buffer for the same service level.

**Problem type:** regression (target = `Weekly_Sales` in USD)

## Data

- **Source:** [Walmart Dataset on Kaggle](https://www.kaggle.com/datasets/yasserh/walmart-dataset) (file `Walmart.csv`)
- **Size:** 6,435 rows = 45 stores × 143 weeks (Feb 2010 – Oct 2012), 8 columns, no missing values or duplicates
- **Columns:** `Store`, `Date`, `Weekly_Sales`, `Holiday_Flag`, `Temperature`, `Fuel_Price`, `CPI`, `Unemployment`

## Approach

1. **Preprocessing:** date conversion, missing/duplicate/invalid checks, outlier detection (outliers kept: they are real holiday peaks)
2. **EDA:** store size, seasonality, holiday types, economic features, year-over-year pattern, demand variability by store
3. **Feature engineering** using only data at least 4 weeks old (no leakage): `Sales_LT`, `Avg4`, `LastYear`, `Growth`, `Baseline` (= last year × growth), `Store_Avg`
4. **Feature selection:** correlation, Random Forest importance, and time-series cross-validation of four feature sets
5. **Models:** Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting, plus a "gap" version of each that predicts only the correction to the planner's rule (`Baseline`)
6. **Optimization:** GridSearchCV and RandomizedSearchCV with `TimeSeriesSplit` (5 folds); final model chosen by validation error, not test error
7. **Validation:** chronological 80/20 split, rolling backtest over four time windows, outlier-capping and one-hot-encoding comparisons

## Results

**Final model: Gap + Ridge Regression** (planner's rule + a regularised correction, 6 features)

| Test set (Jul – Oct 2012) | Naive (sales 4 weeks ago) | Planner's rule | **Final model** |
|---|---|---|---|
| MAE | $61,325 | $36,183 | **$33,283** |
| MAPE | 5.88% | 3.60% | **3.46%** |
| RMSE | $87,756 | $58,208 | **$52,590** |
| R² | 97.2% | 98.8% | **99.0%** |

- **Rolling backtest** (4 windows, average MAE): final model $42,179 vs planner's rule $50,022
- **Holiday season window** (Nov 2011 – Jan 2012): $46,467 vs $67,950 for the planner's rule (about 32% lower)
- **Safety stock** (95% service level): about 40% less buffer than a naive forecast, about 10% less than the planner's rule
- Capping outliers made the holiday-window error about 28% worse, so outliers were kept

## Key takeaways

- A store's own history (last year's same week, adjusted for growth) predicts demand far better than temperature, fuel price, CPI or unemployment.
- `Holiday_Flag` alone is a weak feature: it misses the pre-Christmas peak.
- A simple, regularised model that corrects a sensible planner's rule was more robust than tree models, especially in the holiday season.
- Demand variability differs about 5× between stores (about 4% to 24%), so each store needs its own safety stock.

## Limitations

- The test window (Jul – Oct 2012) has no holiday peak because the data ends in October 2012; the backtest covers the 2011 holiday season but trains on only about 7 months of history.
- About 2.8 years of data; the first year of each store is used up by the "last year" features.
- Store-level only; real replenishment is per product (SKU) and warehouse.
- The safety-stock calculation is simplified (normally distributed errors, measured in sales dollars).

## How to run

1. Put `Walmart_Demand_Forecasting_Project.ipynb` and `Walmart_Sales.csv` (the Kaggle `Walmart.csv`, renamed) in the same folder.
2. Install the libraries: `pip install pandas numpy matplotlib seaborn scikit-learn jupyter`
3. Open the notebook and choose **Run All**. Tuning takes a few minutes.

In Google Colab, upload the notebook and run it; it will ask you to upload the CSV if it cannot find it.

## Repository contents

| File | Description |
|---|---|
| `Walmart_Demand_Forecasting_Project.ipynb` | Full analysis with outputs and explanations |
| `Walmart_Sales.csv` | Dataset (Kaggle `Walmart.csv`, unchanged) |
| `README.md` | This file |

## Author

Tausif Fardin Bhuiyan — BBA, BRAC University (Supply Chain Management and Business Analytics & Information Systems)
