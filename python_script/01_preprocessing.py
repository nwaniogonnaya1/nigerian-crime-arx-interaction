"""
Script: 01_preprocessing.py
Thesis: Dynamic Effect of Economic and Social Determinants on Nigerian Crime Rate
Author: NWANI OGONNAYA (Olabisi Onabanjo University, Ago-Iwoye, 2026)
Purpose: Clean raw macro/social series, construct lagged terms, and generate 3x3 interactions
"""

import os
import pandas as pd

os.makedirs("data/processed", exist_ok=True)

# 1. Load raw time-series dataset
raw_path = "data/raw/nigeria_crime_macro_raw.csv"
df = pd.read_csv(raw_path).sort_values("year").reset_index(drop=True)

economic_vars = ["unemp", "infl", "pov"]
social_vars = ["urban", "edu", "pop_dens"]
all_vars = ["crime_rate"] + economic_vars + social_vars

# 2. Linearly interpolate any isolated missing observations
df[all_vars] = df[all_vars].interpolate(method="linear", limit_direction="both")

# 3. Mean-center exogenous variables to reduce structural multicollinearity in interactions
for col in economic_vars + social_vars:
    df[f"{col}_c"] = df[col] - df[col].mean()

# 4. Generate all 9 pairwise interaction terms (E_it * S_jt)
for e_var in economic_vars:
    for s_var in social_vars:
        df[f"{e_var}_x_{s_var}"] = df[e_var] * df[s_var]

# 5. Construct autoregressive lags Y_{t-1}, Y_{t-2}
for k in:
    df[f"crime_rate_lag{k}"] = df["crime_rate"].shift(k)

output_path = "data/processed/python_arx_features.csv"
df.to_csv(output_path, index=False)
print(f"[01_preprocessing] Saved processed dataset ({df.shape} rows, {df.shape} cols) -> {output_path}")
