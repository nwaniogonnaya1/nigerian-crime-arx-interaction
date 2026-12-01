"""
Script: 04_bayesian_extension_pymc.py
Thesis: Dynamic Effect of Economic and Social Determinants on Nigerian Crime Rate
Author: NWANI OGONNAYA (Olabisi Onabanjo University, Ago-Iwoye, 2026)
Purpose: Bayesian Regularized ARX Extension in PyMC using Hierarchical Shrinkage Priors
"""

import os
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from sklearn.preprocessing import StandardScaler

os.makedirs("results/tables", exist_ok=True)

# 1. Load data & construct standardized design matrix X
df = pd.read_csv("data/processed/python_arx_features.csv").dropna(subset=["crime_rate_lag1"]).reset_index(drop=True)

interaction_cols = [f"{e}_x_{s}" for e in ["unemp", "infl", "pov"] for s in ["urban", "edu", "pop_dens"]]
feature_cols = ["crime_rate_lag1", "unemp", "infl", "pov", "urban", "edu", "pop_dens"] + interaction_cols

scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_std = scaler_X.fit_transform(df[feature_cols])
y_std = scaler_y.fit_transform(df[["crime_rate"]]).ravel()

# 2. Specify Bayesian Regularized ARX Model in PyMC
with pm.Model(coords={"predictor": feature_cols}) as bayesian_arx:
    alpha = pm.Normal("alpha", mu=0.0, sigma=1.0)
    # Global shrinkage scale tau regularizes correlated main & interaction coefficients
    tau = pm.HalfNormal("tau", sigma=0.5)
    beta = pm.Normal("beta", mu=0.0, sigma=tau, dims="predictor")
    sigma = pm.Exponential("sigma", lam=1.0)

    mu = alpha + pm.math.dot(X_std, beta)
    y_obs = pm.Normal("y_obs", mu=mu, sigma=sigma, observed=y_std)

    # Sample posterior via NUTS (Hamiltonian Monte Carlo)
    trace = pm.sample(draws=1500, tune=1000, chains=4, target_accept=0.92, random_seed=2026)

# 3. Export Bayesian Posterior Summary (Mean, SD, 94% HDI, R-hat, ESS)
summary_df = az.summary(trace, var_names=["alpha", "beta", "tau", "sigma"], hdi_prob=0.94)
print("=== Bayesian Regularized ARX Posterior Summary ===")
print(summary_df)
summary_df.to_csv("results/tables/bayesian_pymc_posteriors.csv")
print("\n[04_bayesian_extension_pymc] Saved posterior summary -> results/tables/bayesian_pymc_posteriors.csv")
