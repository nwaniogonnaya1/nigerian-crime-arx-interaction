# Dynamic Effect of Economic and Social Determinants on Nigerian Crime Rate: An Autoregressive Model with Exogenous and Interaction Terms

[![Python](https://shields.io)](https://python.org)
[![PyMC](https://shields.io)](https://pymc.io)
[![License: MIT](https://shields.io)](https://opensource.org)

## Overview
This repository contains the reproducible **Python** codebase accompanying my MSc Statistics thesis at **Olabisi Onabanjo University (OOU), Ago-Iwoye, Ogun State, Nigeria (2026)**, supervised by **Dr. Taiwo I. Abass**.

The study investigates how macroeconomic shocks and socio-demographic determinants jointly influence crime dynamics in Nigeria. By combining autoregressive persistence with exogenous predictors and multiplicative interaction terms (**ARX**), the pipeline quantifies both direct lagged effects and state-dependent interactions—and extends the framework to **Bayesian hierarchical shrinkage estimation** in `PyMC`.

---

## Repository Structure

```text
├── data/
│   ├── raw/                             # Raw dataset (nigeria_crime_macro_raw.csv)
│   └── processed/                       # Cleaned data, lagged features, and interaction matrices
├── python_scripts/
│   ├── 01_preprocessing.py              # Data cleaning, centering, lag & 3x3 interaction engineering
│   ├── 02_stationarity_diagnostics.py   # ADF and KPSS unit-root diagnostics
│   ├── 03_arx_model_selection.py        # AIC/BIC lag selection, HAC estimation, & diagnostics
│   └── 04_bayesian_extension_pymc.py    # Bayesian regularized ARX extension via PyMC (NUTS)
├── results/
│   ├── figures/                         # Actual vs. fitted diagnostic figures
│   └── tables/                          # Stationarity, ARX parameter, and Bayesian posterior tables
├── requirements.txt                     # Python package dependencies
└── README.md
```

---

## Econometric Model Specification

$$Y_t = \alpha + \sum_{k=1}^{p} \phi_k Y_{t-k} + \sum_{i=1}^{3} \beta_i E_{it} + \sum_{j=1}^{3} \gamma_j S_{jt} + \sum_{i=1}^{3} \sum_{j=1}^{3} \delta_{ij} (E_{it} \times S_{jt}) + \varepsilon_t, \quad \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} (0, \sigma^2)$$

* **$Y_t$**: Nigerian crime rate at time $t$ (with autoregressive lags $Y_{t-1}, \dots, Y_{t-p}$ and persistence parameters $\phi_k$).
* **$E_{it}$ (Economic Determinants, $\beta_i$)**: `unemp` (Unemployment Rate), `infl` (Inflation Rate), `pov` (Poverty Rate).
* **$S_{jt}$ (Social Determinants, $\gamma_j$)**: `urban` (Urbanization Rate), `edu` (Education Level), `pop_dens` (Population Density).
* **$\delta_{ij}$ (Interaction Effects)**: Captures all $3 \times 3 = 9$ pairwise multiplicative interactions ($E_{it} \times S_{jt}$).

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Dynamic-Effect-of-Economic-and-Social-Determinants-on-Nigerian-Crime-Rate
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Execute the reproducible pipeline:**
   ```bash
   python python_scripts/01_preprocessing.py
   python python_scripts/02_stationarity_diagnostics.py
   python python_scripts/03_arx_model_selection.py
   python python_scripts/04_bayesian_extension_pymc.py
   ```

---

## Citation
```bibtex
@mastersthesis{Nwani2026,
  author  = {Nwani, Ogonnaya},
  title   = {Dynamic Effect of Economic and Social Determinants on Nigerian Crime Rate: An Autoregressive Model with Exogenous and Interaction Terms},
  school  = {Olabisi Onabanjo University},
  address = {Ago-Iwoye, Ogun State, Nigeria},
  note    = {Supervisor: Dr. Taiwo I. Abass},
  year    = {2026}
}
```

## Contact
**NWANI OGONNAYA**  
MSc Statistics | BSc Computer Science with Statistics  
GitHub: [://github.com](https://://github.com) | Email: [nwaniogonnayaabraham@gmail.com](mailto:nwaniogonnayaabraham@gmail.com)

