import pandas as pd
from src.cleaning_pipeline import clean_listings

def test_duplicates_removed_and_log_available():
    raw=pd.read_csv('data/used_car_listings.csv')
    clean,log=clean_listings(raw,return_log=True)
    assert clean.duplicated().sum()==0
    assert {'rows_before','rows_after','rows_removed','reason'}.issubset(log.columns)

def test_engineered_features_created():
    raw=pd.read_csv('data/used_car_listings.csv')
    clean=clean_listings(raw)
    assert {'car_age','age_group','km_per_year','engine_litres','price_per_year','is_electric'}.issubset(clean.columns)
