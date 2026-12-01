"""
Script: 03_arx_model_selection.py
Thesis: Dynamic Effect of Economic and Social Determinants on Nigerian Crime Rate
Author: NWANI OGONNAYA (Olabisi Onabanjo University, Ago-Iwoye, 2026)
Purpose: Estimate dynamic ARX model with 3x3 interactions, HAC SEs, & diagnostic plots
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan

os.makedirs("results/tables", exist_ok=True)
os.makedirs("results/figures", exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

df = pd.read_csv("data/processed/python_arx_features.csv")
exog_interactions = "(unemp + infl + pov) * (urban + edu + pop_dens)"

# 1. Compare lag orders p = 1 vs. p = 2 via AIC & BIC
lag_records = []
for p in:
    lag_terms = [f"crime_rate_lag{k}" for k in range(1, p + 1)]
    sub_df = df.dropna(subset=lag_terms).reset_index(drop=True)
    formula = f"crime_rate ~ {' + '.join(lag_terms)} + {exog_interactions}"
    fit = smf.ols(formula=formula, data=sub_df).fit(cov_type="HAC", cov_kwds={"maxlags": p})
    lag_records.append({
        "Lag_Order_p": p,
        "AIC": round(fit.aic, 3),
        "BIC": round(fit.bic, 3),
        "R_Squared": round(fit.rsquared, 4),
        "Adj_R_Squared": round(fit.rsquared_adj, 4),
    })

lag_df = pd.DataFrame(lag_records)
print("=== Lag Selection Criteria ===")
print(lag_df.to_string(index=False))
lag_df.to_csv("results/tables/python_lag_selection.csv", index=False)

# 2. Estimate Optimal ARX(1) Model with Newey-West HAC Standard Errors
opt_df = df.dropna(subset=["crime_rate_lag1"]).reset_index(drop=True)
opt_formula = f"crime_rate ~ crime_rate_lag1 + {exog_interactions}"
opt_model = smf.ols(formula=opt_formula, data=opt_df).fit(cov_type="HAC", cov_kwds={"maxlags": 1})

print("\n=== Optimal ARX(1) Estimation Summary ===")
print(opt_model.summary())

# Export parameter table
coef_table = pd.DataFrame({
    "Parameter": opt_model.params.index,
    "Estimate": opt_model.params.values,
    "HAC_Std_Error": opt_model.bse.values,
    "t_Stat": opt_model.tvalues.values,
    "P_Value": opt_model.pvalues.values,
})
coef_table.to_csv("results/tables/python_arx_estimates.csv", index=False)

# 3. Post-Estimation Residual Diagnostics
bg_stat, bg_pval, _, _ = acorr_breusch_godfrey(opt_model, nlags=2)
bp_stat, bp_pval, _, _ = het_breuschpagan(opt_model.resid, opt_model.model.exog)
print(f"\nBreusch-Godfrey Serial Correlation p-value: {bg_pval:.4f}")
print(f"Breusch-Pagan Heteroskedasticity p-value:  {bp_pval:.4f}")

# 4. Plot Actual vs. Fitted Crime Rate
opt_df["fitted_crime_rate"] = opt_model.fittedvalues
plt.figure(figsize=(10, 5))
plt.plot(opt_df["year"], opt_df["crime_rate"], marker="o", linewidth=2, label="Actual Crime Rate ($Y_t$)")
plt.plot(opt_df["year"], opt_df["fitted_crime_rate"], linestyle="--", linewidth=2, label="ARX(1) Fitted ($\\hat{Y}_t$)")
plt.title("Actual vs. Fitted Nigerian Crime Rate (Dynamic ARX Model)", fontweight="bold")
plt.xlabel("Year")
plt.ylabel("Crime Rate")
plt.legend()
plt.tight_layout()
plt.savefig("results/figures/actual_vs_fitted_arx.png", dpi=300)
plt.close()
print("\n[03_arx_model_selection] Saved tables and figure -> results/")
