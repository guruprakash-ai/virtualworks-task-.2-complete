"""Reusable data cleaning and feature engineering for VirtualWorks Task 2."""
from __future__ import annotations
import pandas as pd
import numpy as np

def _log(log, name, before, after, reason):
    log.append({"step": name, "rows_before": int(before), "rows_after": int(after),
                "rows_removed": int(before-after), "reason": reason})

def clean_listings(df: pd.DataFrame, reference_year: int = 2025, return_log: bool = False):
    """
    Clean the Task 2 used-car dataset and add engineered features.
    Returns a DataFrame by default; with return_log=True returns (DataFrame, log_df).
    """
    data=df.copy()
    log=[]

    n=len(data)
    data=data.drop_duplicates()
    _log(log,"1. Remove exact duplicate rows",n,len(data),
         "Exact duplicate records are repeated copies and do not add information.")

    n=len(data)
    # The task defines a repost as equal on every field except listing_id.
    data=data.drop_duplicates(subset=[c for c in data.columns if c!="listing_id"], keep="first")
    _log(log,"2. Remove reposted listings",n,len(data),
         "Rows identical across all listing attributes except listing_id represent the same car reposted.")

    n=len(data)
    for c in ["make","body_type","fuel","transmission","owners","city","seller_type"]:
        data[c]=data[c].astype("string").str.strip()
    data["fuel"]=data["fuel"].str.lower().map({
        "petrol":"Petrol","diesel":"Diesel","cng":"CNG","electric":"Electric"
    }).astype("string")
    data["transmission"]=data["transmission"].str.upper().map({
        "M":"Manual","MANUAL":"Manual","A":"Automatic","AUTOMATIC":"Automatic"
    }).astype("string")
    data["city"]=data["city"].str.lower().str.replace(r"\s+"," ",regex=True).map({
        "bangalore":"Bengaluru","bengaluru":"Bengaluru",
        "new delhi":"Delhi","delhi":"Delhi",
        "ahmedabad":"Ahmedabad","chandigarh":"Chandigarh","chennai":"Chennai",
        "hyderabad":"Hyderabad","jaipur":"Jaipur","kochi":"Kochi","kolkata":"Kolkata",
        "lucknow":"Lucknow","mumbai":"Mumbai","pune":"Pune"
    }).astype("string")
    _log(log,"3. Standardize categorical labels",n,len(data),
         "Normalize fuel case, M/A transmission codes, whitespace and Bangalore/New Delhi city variants.")

    n=len(data)
    for c in ["year","km_driven","engine_cc","mileage_kmpl","price_lakh"]:
        data[c]=pd.to_numeric(data[c],errors="coerce")
    _log(log,"4. Convert numeric columns",n,len(data),
         "Convert numeric fields explicitly; malformed text and blanks become NaN.")

    n=len(data)
    # Clearly impossible / obvious data-entry values, based on task data dictionary and observed scale.
    data.loc[~data["year"].between(1990,reference_year), "year"]=np.nan
    data.loc[(data["km_driven"]<0)|(data["km_driven"]>500_000),"km_driven"]=np.nan
    data.loc[(data["price_lakh"]<=0)|(data["price_lakh"]>100),"price_lakh"]=np.nan
    data.loc[data["engine_cc"]<=0,"engine_cc"]=np.nan
    data.loc[data["mileage_kmpl"]<=0,"mileage_kmpl"]=np.nan
    _log(log,"5. Handle impossible values and extreme outliers",n,len(data),
         "Mark invalid year, negative/over-500k km, non-positive values and >100 lakh price as missing. 500k km and 100 lakh are conservative domain cut-offs; extreme but plausible values below them are retained.")

    n=len(data)
    # Electric cars legitimately have no combustion engine capacity or km/l mileage.
    # Keep those structural nulls; fill other feature gaps in modelling pipeline after split.
    data["owners"]=data["owners"].replace({"":pd.NA," ":pd.NA})
    _log(log,"6. Review missing values",n,len(data),
         "Retain rows with missing features. Electric engine_cc/mileage_kmpl nulls are structural; other feature gaps are imputed on training data only.")

    n=len(data)
    data["car_age"]=reference_year-data["year"]
    data.loc[data["car_age"]<0,"car_age"]=np.nan
    data["age_group"]=pd.cut(data["car_age"],[-1,3,7,12,30],
        labels=["0-3 years","4-7 years","8-12 years","13+ years"]).astype("string")
    data["km_per_year"]=data["km_driven"]/data["car_age"].replace(0,np.nan)
    data["engine_litres"]=data["engine_cc"]/1000
    data["price_per_year"]=data["price_lakh"]/data["car_age"].replace(0,np.nan)
    data["is_electric"]=(data["fuel"].str.lower()=="electric").astype("int8")
    _log(log,"7. Engineer five features",n,len(data),
         "Create six features: car_age, age_group, km_per_year, engine_litres, price_per_year and is_electric.")

    # Return target-missing rows only if target has gaps: avoid silent target invention.
    n=len(data)
    data=data.dropna(subset=["price_lakh"])
    _log(log,"8. Drop rows with missing target price",n,len(data),
         "Price is the supervised target; rows without a valid target cannot train a price model.")

    data=data.reset_index(drop=True)
    log_df=pd.DataFrame(log)
    return (data,log_df) if return_log else data

def build_preprocessor(X):
    """Create train-fitted encoding/scaling pipeline; fit on X_train only."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric=X.select_dtypes(include=["number"]).columns.tolist()
    categorical=X.select_dtypes(include=["object","string","category","bool"]).columns.tolist()
    num_pipe=Pipeline([
        ("imputer",SimpleImputer(strategy="median",add_indicator=True)),
        ("scaler",StandardScaler())
    ])
    cat_pipe=Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("onehot",OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric",num_pipe,numeric),
        ("categorical",cat_pipe,categorical)
    ],remainder="drop")
