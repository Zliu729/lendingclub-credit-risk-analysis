# LendingClub P2P Credit Risk & Pricing Visual Analytics

Python visual analytics pipeline evaluating risk-based interest rate pricing against realized default rates and net investor returns across **1,343,257** resolved LendingClub consumer loans (**\$19.35B** funded principal, 2007-2018).

---

## Overview

Marketplace lending platforms price consumer credit across tiered risk grades (`Grade A` to `Grade G`, subdivided into 35 sub-grades from `A1` to `G5`) with nominal annual rates ranging from ~5% to ~30%. This repository provides an end-to-end data engineering and visualization pipeline that examines where nominal pricing diverges from realized repayment performance across loan maturities, borrower debt burdens, and U.S. states.

### Key Empirical Highlights
- **Sample Scope**: The source file contains `2,260,701` rows. After data-quality and loan-status filters, the analysis includes `1,343,257` loans classified as `Fully Paid`, `Charged Off`, or `Default`. The observed default rate in this sample was `19.95%`. Restricting the analysis to loans with known outcomes may introduce selection bias, particularly for recent origination cohorts.
- **Loan Term & Returns**: Among resolved loans, the default rate was `32.45%` for `60-month` loans and `15.99%` for `36-month` loans. Mean cumulative returns per loan were `+0.26%` and `+4.40%`, respectively. `Grade B` had the highest mean loan-level return (`+5.39%`), followed by `Grade A` (`+5.27%`). Mean returns were negative for `Grades E` (`-0.79%`), `F` (`-2.98%`), and `G` (`-8.72%`). These returns are not annualized.
- **Within-Grade Leverage Exposure**: Assigned sub-grades track interest rates almost linearly (`r = 0.98`) and correlate moderately with `FICO` (`r = -0.42`), while weighting `DTI` lightly (`r = 0.19`). Consequently, default rates climb steeply with `DTI` inside every credit grade.
- **Regional Excess Default Clusters**: Benchmarking state default rates against national `sub_grade x term` averages separates high-volume population centers from regional excess-default pockets (`MS +5.05%`, `NE +4.54%` vs. `ME -5.37%`, `DC -5.24%`), partitioning 50 U.S. jurisdictions into 4 Louvain risk clusters.

---

## Repository Structure

```text
.
├── p2p_risk_pricing_analysis.ipynb   # Step-by-step Jupyter Notebook (10 modular sections)
├── p2p_risk_pricing_pipeline.py      # Standalone end-to-end Python script
├── figures/                          # 9 PNG previews and 3 interactive Plotly HTML files
├── requirements.txt                  # Python package dependencies
├── .gitignore                        # Git ignore rules (excludes raw CSVs and local artifacts)
└── LICENSE                           # MIT + NO CLAUDE License (MITNC-1.0)
```

---

## Quickstart

### 1. Install Dependencies

Requires **Python 3.9+**:

```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline

The pipeline uses `kagglehub` to automatically download and cache [`wordsforthewise/lending-club`](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (`accepted_2007_to_2018Q4.csv.gz`, ~374 MB) on first execution.

Run as a standalone script:

```bash
python p2p_risk_pricing_pipeline.py
```

Alternatively, open `p2p_risk_pricing_analysis.ipynb` in VS Code or JupyterLab and select **Run All**. Both entry points write six PNG files (Figures 1, 3, 4, 5, 6, and 9) and three interactive HTML files (Figures 2, 7, and 8) to `figures/`. The repository also includes static PNG previews of Figures 2, 7, and 8. The pipeline does not regenerate these three previews.

---

## Data Processing & Engineered Metrics

1. **Dual-Table Filtering**:
   - `df_raw`: Contains `2,260,668` loans issued from 2007 through 2018 with nonmissing issue dates, funded amounts, and loan purposes. Figure 1 displays quarterly funded volume from 2008 through 2018 across six purpose categories.
   - `df`: Excludes ongoing `Current` and transitional grace/late accounts, retaining `1,343,257` resolved loans with `funded_amnt > 0`, `annual_inc > $1,000`, valid `grade`, and `0 <= dti <= 60`.
2. **Derived Features**:
   - `fico_mid`: Midpoint of `fico_range_low` and `fico_range_high`.
   - `loan_to_income`: `loan_amnt / annual_inc` (clipped at `1.5` in correlation views).
   - `net_return_pct`: Measures each loan's cumulative return as `100 * (total_pymnt - funded_amnt) / funded_amnt`. The summary above gives each loan equal weight.
   - `portfolio_roi` (Figure 4): Weights loans by funded principal within each sub-grade and term, calculated as `100 * (sum(total_pymnt) - sum(funded_amnt)) / sum(funded_amnt)`. Both metrics are cumulative and are not annualized.
   - `expected_def` & `excess_def`: National mean default rate per `sub_grade x term` cell, subtracted from state-level observed default rate across the 50 U.S. jurisdictions with `>= 500` resolved loans.

---

## Visualization Gallery

### 1. Macro Origination Dynamics & Capital Exposure

![Figure 1](figures/fig1_streamgraph_purpose.png)

![Figure 2](figures/fig2_treemap_risk.png)
> Interactive version: [`figures/fig2_treemap_risk.html`](figures/fig2_treemap_risk.html)

---

### 2. Nominal Rate Pricing vs. Realized Portfolio Net Return

![Figure 3](figures/fig3_violin_pricing.png)

![Figure 4](figures/fig4_pricing_paradox_aligned.png)

---

### 3. Multivariate Drivers & Non-Linear FICO x DTI Risk Surface

![Figure 5](figures/fig5_clustered_correlation_heatmap.png)

![Figure 6](figures/fig6_faceted_dti_vulnerability.png)

![Figure 7](figures/fig7_3d_risk_surface.png)
> Interactive 3D surface: [`figures/fig7_3d_risk_surface.html`](figures/fig7_3d_risk_surface.html)

---

### 4. Spatial Disparities & State Credit-Risk Similarity Network

![Figure 8](figures/fig8_spatial_choropleth_comparison.png)
> Interactive choropleth comparison: [`figures/fig8_spatial_choropleth_comparison.html`](figures/fig8_spatial_choropleth_comparison.html)

![Figure 9](figures/fig9_network_and_adjacency_matrix.png)

---

## Data Source & License

- **Dataset**: LendingClub public loan data hosted on Kaggle ([`wordsforthewise/lending-club`](https://www.kaggle.com/datasets/wordsforthewise/lending-club)).
- **Code License**: Released under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).
