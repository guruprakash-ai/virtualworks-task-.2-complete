# VirtualWorks Task 2 — Data Cleaning and Feature Engineering

**Intermediate-level Python / Data Science project using the actual Task 2 dataset supplied in `virtualworks-data-science-task-2.zip`.**

## Objective
Clean the used-car listings data, document every row-count change, create useful features, encode categorical columns, scale numeric columns and provide a reusable cleaning function.

## Repository structure
```text
virtualworks-task-2-complete/
├── data/
│   ├── used_car_listings.csv
│   ├── data_dictionary.csv
│   └── cleaning_log_template.xlsx
├── notebooks/data_cleaning_feature_engineering.ipynb
├── src/cleaning_pipeline.py
├── outputs/used_car_listings_clean.csv
├── outputs/cleaning_log.csv
├── README.md
├── requirements.txt
└── test_cleaning.py
```

## Setup
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook
```
Open `notebooks/data_cleaning_feature_engineering.ipynb` and run all cells.

## Cleaning log

| Step | Rows before | Rows after | Rows removed |
|---|---:|---:|---:|
| 1. Remove exact duplicate rows | 4269 | 4244 | 25 |
| 2. Remove reposted listings | 4244 | 4180 | 64 |
| 3. Standardize categorical labels | 4180 | 4180 | 0 |
| 4. Convert numeric columns | 4180 | 4180 | 0 |
| 5. Handle impossible values and extreme outliers | 4180 | 4180 | 0 |
| 6. Review missing values | 4180 | 4180 | 0 |
| 7. Engineer five features | 4180 | 4180 | 0 |
| 8. Drop rows with missing target price | 4180 | 4175 | 5 |

## Cleaning decisions

1. **Exact duplicates:** removed because identical rows add no new information.
2. **Reposted listings:** removed when every attribute except `listing_id` matches. This follows the task brief's definition of a reposted car.
3. **Categorical labels:** fuel case is normalized; transmission codes M/A become Manual/Automatic; Bangalore/Bengaluru and New Delhi/Delhi are consolidated; whitespace is trimmed.
4. **Data types:** year, mileage, engine capacity, fuel efficiency and price are parsed as numeric.
5. **Invalid values/outliers:** model years outside 1990–2025, negative or over 500,000 km mileage, non-positive prices, prices above 100 lakh and non-positive engine/mileage values are marked missing. The supplied file contains obvious price typos and implausible odometer readings. These explicit limits retain plausible high values rather than clipping every statistical extreme.
6. **Missing features:** rows are retained. Electric cars can legitimately have no engine capacity or km/l mileage. Remaining numeric/categorical feature gaps are imputed using training data only.
7. **Missing target:** rows without valid `price_lakh` are dropped because a supervised model needs a known target.

## Engineered features
- `car_age`: 2025 minus model year.
- `age_group`: 0–3, 4–7, 8–12 or 13+ years.
- `km_per_year`: kilometres driven divided by car age.
- `engine_litres`: engine cc divided by 1,000.
- `price_per_year`: price divided by car age.
- `is_electric`: 1 for electric vehicles, otherwise 0.

## Encoding, scaling and leakage prevention
The notebook splits into training and test sets before fitting learned preprocessing. `build_preprocessor()` uses median imputation and `StandardScaler` for numeric columns, and most-frequent imputation plus `OneHotEncoder(handle_unknown="ignore")` for categorical columns. The preprocessor is fitted only on `X_train`; `X_test` is transformed without refitting.

## Reuse the function
```python
import pandas as pd
from src.cleaning_pipeline import clean_listings

raw = pd.read_csv("data/used_car_listings.csv")
cleaned, log = clean_listings(raw, return_log=True)
cleaned.to_csv("outputs/used_car_listings_clean.csv", index=False)
log.to_csv("outputs/cleaning_log.csv", index=False)
```

## Dataset provenance
The VirtualWorks source README says the dataset is synthetic, generated for practice, and describes no real person or listing. The original data dictionary and cleaning-log template are included under `data/`.
