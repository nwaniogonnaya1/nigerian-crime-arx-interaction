"""
Script: 02_stationarity_diagnostics.py
Thesis: Dynamic Effect of Economic and Social Determinants on Nigerian Crime Rate
Author: NWANI OGONNAYA (Olabisi Onabanjo University, Ago-Iwoye, 2026)
Purpose: Perform Augmented Dickey-Fuller (ADF) and KPSS unit-root tests on levels & 1st diffs
"""

import os
import warnings
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore")
os.makedirs("results/tables", exist_ok=True)

df = pd.read_csv("data/processed/python_arx_features.csv")
vars_to_test = ["crime_rate", "unemp", "infl", "pov", "urban", "edu", "pop_dens"]

records = []
for var in vars_to_test:
    series = df[var].dropna()
    diff_series = series.diff().dropna()

    adf_lvl = adfuller(series, autolag="AIC")
    kpss_lvl = kpss(series, regression="c", nlags="auto")

    adf_diff = adfuller(diff_series, autolag="AIC")
    kpss_diff = kpss(diff_series, regression="c", nlags="auto")

    records.append({
        "Variable": var,
        "ADF_Level_Stat": round(adf_lvl, 4),
        "ADF_Level_Pval": round(adf_lvl, 4),
        "KPSS_Level_Pval": round(kpss_lvl, 4),
        "ADF_Diff1_Stat": round(adf_diff, 4),
        "ADF_Diff1_Pval": round(adf_diff, 4),
        "KPSS_Diff1_Pval": round(kpss_diff, 4),
    })

diag_df = pd.DataFrame(records)
print("=== Stationarity & Unit-Root Diagnostics ===")
print(diag_df.to_string(index=False))

output_path = "results/tables/python_stationarity_tests.csv"
diag_df.to_csv(output_path, index=False)
print(f"\n[02_stationarity_diagnostics] Saved table -> {output_path}")
