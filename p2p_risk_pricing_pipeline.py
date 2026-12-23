import os
import kagglehub
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import FuncFormatter
import seaborn as sns
import networkx as nx
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import pdist, squareform
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# 1. Global Style & Data Ingestion / Cleaning
# ==============================================================================
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
})

DATA_PATH = kagglehub.dataset_download(
    "wordsforthewise/lending-club",
    path="accepted_2007_to_2018Q4.csv.gz",
)

USE_COLS = [
    "issue_d", "loan_amnt", "funded_amnt", "term", "int_rate",
    "grade", "sub_grade", "annual_inc", "loan_status", "purpose",
    "addr_state", "dti", "fico_range_low", "fico_range_high",
    "revol_util", "total_pymnt",
]
PURPOSE_MAP = {
    "debt_consolidation": "Debt Consolidation",
    "credit_card": "Credit Card Refinancing",
    "home_improvement": "Home Improvement",
    "major_purchase": "Major Purchase",
    "small_business": "Small Business",
}
GRADE_ORDER = list("ABCDEFG")
SUBGRADE_ORDER = [f"{g}{i}" for g in GRADE_ORDER for i in range(1, 6)]

df_raw = pd.read_csv(DATA_PATH, usecols=USE_COLS, low_memory=False)
df_raw = df_raw.dropna(subset=["issue_d", "funded_amnt", "purpose"]).copy()
df_raw["issue_date"] = pd.to_datetime(df_raw["issue_d"], format="%b-%Y")
df_raw["purpose_group"] = df_raw["purpose"].map(PURPOSE_MAP).fillna("Other Purposes")

df = df_raw[df_raw["loan_status"].isin(["Fully Paid", "Charged Off", "Default"])].copy()
df["term"] = df["term"].str.strip()
df["is_default"] = df["loan_status"].isin(["Charged Off", "Default"]).astype(int)
df = df[
    (df["funded_amnt"] > 0)
    & (df["annual_inc"] > 1000)
    & (df["dti"].between(0, 60))
    & (df["grade"].notna())
].copy()

df["fico_mid"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
df["net_return_pct"] = (df["total_pymnt"] - df["funded_amnt"]) / df["funded_amnt"] * 100
df["loan_to_income"] = df["loan_amnt"] / df["annual_inc"]
df["expected_def"] = df.groupby(["sub_grade", "term"])["is_default"].transform("mean")

# ==============================================================================
# 2. Figure 1: Quarterly Loan Origination Streamgraph by Purpose
# ==============================================================================
order_cols = [
    "Debt Consolidation", "Credit Card Refinancing", "Home Improvement",
    "Other Purposes", "Major Purchase", "Small Business",
]
q_vol = (
    df_raw.assign(quarter=df_raw["issue_date"].dt.to_period("Q").dt.to_timestamp())
    .groupby(["quarter", "purpose_group"])["funded_amnt"]
    .sum()
    .unstack(fill_value=0)[order_cols]
    .loc["2008-01-01":] / 1e6
)

x_num = mdates.date2num(q_vol.index.to_pydatetime())
x_smooth = np.linspace(x_num.min(), x_num.max(), 350)
y_smooth = [PchipInterpolator(x_num, q_vol[col].values)(x_smooth) for col in order_cols]

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.stackplot(
    x_smooth, y_smooth,
    labels=order_cols,
    colors=["#1f4e78", "#2e75b6", "#5b9bd5", "#9dc3e6", "#ed7d31", "#a5a5a5"],
    baseline="sym", alpha=0.92, edgecolor="white", linewidth=0.5,
)

event_x = mdates.date2num(pd.Timestamp("2016-05-01").to_pydatetime())
ax.axvline(event_x, color="#c00000", linestyle="--", linewidth=1.2, alpha=0.85)
ax.text(
    event_x + 35, ax.get_ylim()[1] * 0.76,
    "2016 Q2: Governance Crisis\n& Origination Drop",
    color="#c00000", fontsize=9.5, fontweight="bold",
)

ax.xaxis_date()
ax.xaxis.set_major_locator(mdates.YearLocator(1))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${abs(v):,.0f}M"))
ax.spines["left"].set_alpha(0.3)
ax.grid(axis="x", linestyle=":", alpha=0.4)
ax.set_title("Figure 1: Quarterly Loan Origination Streamgraph by Purpose (2008–2018)", fontsize=13, fontweight="bold", pad=14, loc="left")
ax.set_xlabel("Origination Year (Quarterly)", fontsize=10.5)
ax.set_ylabel("Symmetric Stream Height (Quarterly Volume, $M)", fontsize=10.5)
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5)

plt.tight_layout()
plt.savefig("figures/fig1_streamgraph_purpose.png", bbox_inches="tight")
plt.show()

# ==============================================================================
# 3. Figure 2: Hierarchical Capital Exposure & Default Rate Treemap
# ==============================================================================
leaf = (
    df.groupby(["grade", "purpose_group"], as_index=False)
    .agg(funded_sum=("funded_amnt", "sum"), loan_count=("funded_amnt", "count"), default_sum=("is_default", "sum"))
)
leaf["funded_int"] = leaf["funded_sum"].round().astype("int64")
leaf["default_rate"] = leaf["default_sum"] / leaf["loan_count"] * 100
leaf["grade_id"] = "Grade " + leaf["grade"]

grade_agg = (
    leaf.groupby("grade_id", as_index=False)
    .agg(funded_int=("funded_int", "sum"), loan_count=("loan_count", "sum"), default_sum=("default_sum", "sum"))
)
grade_agg["default_rate"] = grade_agg["default_sum"] / grade_agg["loan_count"] * 100

tot_int = int(grade_agg["funded_int"].sum())
tot_def = grade_agg["default_sum"].sum() / grade_agg["loan_count"].sum() * 100

ids = ["ROOT"] + grade_agg["grade_id"].tolist() + (leaf["grade_id"] + " - " + leaf["purpose_group"]).tolist()
parents = [""] + ["ROOT"] * len(grade_agg) + leaf["grade_id"].tolist()
values = [tot_int] + grade_agg["funded_int"].tolist() + leaf["funded_int"].tolist()
colors = [tot_def] + grade_agg["default_rate"].tolist() + leaf["default_rate"].tolist()
labels = (
    [f"<b>All Resolved Loans (${tot_int/1e9:.1f}B | Overall Default: {tot_def:.1f}%)</b>"]
    + [f"<b>{r.grade_id} (${r.funded_int/1e6:,.0f}M | Def: {r.default_rate:.1f}%)</b>" for r in grade_agg.itertuples()]
    + [f"<b>{r.purpose_group}</b>" for r in leaf.itertuples()]
)
texts = [""] * (1 + len(grade_agg)) + [f"${r.funded_int/1e6:,.0f}M<br>Def: {r.default_rate:.1f}%" for r in leaf.itertuples()]

fig2 = go.Figure(
    go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, text=texts,
        branchvalues="total", textinfo="label+text",
        marker=dict(
            colors=colors, colorscale="YlOrRd", cmin=5, cmax=45,
            colorbar=dict(title="Default<br>Rate (%)"),
            line=dict(width=1.2, color="white"),
        ),
        hovertemplate="<b>%{label}</b><br>%{text}<extra></extra>",
    )
)
fig2.update_layout(
    title="<b>Figure 2: Hierarchical Capital Exposure ($M) and Default Rate (%) across Grade & Purpose</b>",
    width=1050, height=620, margin=dict(t=55, l=15, r=15, b=15), font=dict(family="Arial", size=12),
)
fig2.write_html("figures/fig2_treemap_risk.html")
fig2.show()

# ==============================================================================
# 4. Figure 3: Split Violin Plot of Interest Rate by Grade, Term, and Outcome
# ==============================================================================
plot_sample = df.sample(n=200_000, random_state=42).assign(
    Outcome=lambda d: np.where(d["is_default"] == 1, "Defaulted", "Fully Paid")
)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)
for ax, term_val, panel_title in zip(
    axes,
    ["36 months", "60 months"],
    ["(a) Short-Term Loans (36 Months)", "(b) Long-Term Loans (60 Months)"],
):
    sns.violinplot(
        data=plot_sample[plot_sample["term"] == term_val],
        x="grade", y="int_rate", hue="Outcome",
        order=GRADE_ORDER, hue_order=["Fully Paid", "Defaulted"],
        split=True, inner="quart", cut=0, linewidth=0.9,
        palette={"Fully Paid": "#2b6cb0", "Defaulted": "#e53e3e"}, ax=ax,
    )
    ax.set_title(panel_title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Credit Grade (Ordered Risk Tier)", fontsize=10.5)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    if ax is axes[0]:
        ax.set_ylabel("Nominal Interest Rate (%)", fontsize=10.5)
        ax.legend(title="Loan Outcome", loc="upper left", frameon=True)
    else:
        ax.set_ylabel("")
        ax.get_legend().remove()

fig.suptitle("Figure 3: Interest Rate Distribution & Quartiles by Grade, Term, and Outcome", fontsize=13, fontweight="bold", x=0.02, ha="left", y=1.02)
plt.tight_layout()
plt.savefig("figures/fig3_violin_pricing.png", bbox_inches="tight")
plt.show()

# ==============================================================================
# 5. Figure 4: Aligned Two-Panel Analysis of Default & Realized Net Return
# ==============================================================================
sub_stats = (
    df.groupby(["sub_grade", "term"], as_index=False)
    .agg(
        n_loans=("funded_amnt", "count"),
        default_sum=("is_default", "sum"),
        total_funded=("funded_amnt", "sum"),
        total_paid=("total_pymnt", "sum"),
    )
    .query("n_loans >= 50")
    .copy()
)
sub_stats["default_rate"] = sub_stats["default_sum"] / sub_stats["n_loans"] * 100
sub_stats["portfolio_roi"] = (sub_stats["total_paid"] - sub_stats["total_funded"]) / sub_stats["total_funded"] * 100
sub_stats["x_idx"] = sub_stats["sub_grade"].map({sg: i for i, sg in enumerate(SUBGRADE_ORDER)})
sub_stats = sub_stats.sort_values("x_idx")

pricing_curve = df.groupby("sub_grade")["int_rate"].mean().reindex(SUBGRADE_ORDER)
s36 = sub_stats[sub_stats["term"] == "36 months"]
s60 = sub_stats[sub_stats["term"] == "60 months"]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.1, 1]})

ax1.plot(range(len(SUBGRADE_ORDER)), pricing_curve.values, color="#595959", linestyle="--", linewidth=1.8, label="Avg Nominal Interest Rate (%)")
ax1.plot(s36["x_idx"], s36["default_rate"], color="#1f6feb", marker="o", markersize=4, linewidth=2.2, label="36-Month Default Rate (%)")
ax1.plot(s60["x_idx"], s60["default_rate"], color="#d93025", marker="s", markersize=4, linewidth=2.2, label="60-Month Default Rate (%)")
ax1.fill_between(
    s60["x_idx"], np.interp(s60["x_idx"], s36["x_idx"], s36["default_rate"]), s60["default_rate"],
    color="#d93025", alpha=0.12, label="Excess Default Penalty (60M vs 36M)",
)
ax1.set_ylabel("Rate / Probability (%)", fontsize=10.5)
ax1.set_title("(a) Nominal Interest Rate Pricing vs. Realized Default Probability across 35 Sub-Grades", fontsize=11, fontweight="bold", loc="left")
ax1.legend(loc="upper left", frameon=True, ncol=2, fontsize=9.2)
ax1.grid(axis="y", linestyle=":", alpha=0.45)

ymin = min(sub_stats["portfolio_roi"].min() - 3, -12)
ymax = max(sub_stats["portfolio_roi"].max() + 3, 12)
ax2.set_ylim(ymin, ymax)
ax2.axhline(0, color="black", linewidth=1.3)
ax2.axhspan(0, ymax, color="#e6f4ea", alpha=0.45)
ax2.axhspan(ymin, 0, color="#fce8e6", alpha=0.55)
ax2.plot(s36["x_idx"], s36["portfolio_roi"], color="#1f6feb", marker="o", markersize=4, linewidth=2.2, label="36-Month Realized Net Return (%)")
ax2.plot(s60["x_idx"], s60["portfolio_roi"], color="#d93025", marker="s", markersize=4, linewidth=2.2, label="60-Month Realized Net Return (%)")
ax2.text(33.8, ymax * 0.78, "Profit Zone (> 0%)", color="#137333", fontsize=9.5, fontweight="bold", ha="right")
ax2.text(33.8, ymin * 0.78, "Principal Loss Zone (< 0%)", color="#c5221f", fontsize=9.5, fontweight="bold", ha="right")

for boundary in range(5, 35, 5):
    ax1.axvline(boundary - 0.5, color="grey", linestyle=":", alpha=0.35)
    ax2.axvline(boundary - 0.5, color="grey", linestyle=":", alpha=0.35)

ax2.set_xticks(range(len(SUBGRADE_ORDER)))
ax2.set_xticklabels(SUBGRADE_ORDER, rotation=45, fontsize=8.5)
ax2.set_ylabel("Cumulative Net Return (%)", fontsize=10.5)
ax2.set_xlabel("Ordered Credit Sub-Grade (A1 = Lowest Risk → G5 = Highest Risk)", fontsize=10.5)
ax2.set_title("(b) Realized Portfolio Net Return (%) — Revealing the Subprime Long-Term Loss Trap", fontsize=11, fontweight="bold", loc="left")
ax2.legend(loc="lower left", frameon=True, fontsize=9.5)
ax2.grid(axis="y", linestyle=":", alpha=0.45)

fig.suptitle("Figure 4: Pricing Risk vs. Reality — Aligned Two-Panel Analysis of Default & Net Return", fontsize=13, fontweight="bold", x=0.01, ha="left", y=1.01)
plt.tight_layout()
plt.savefig("figures/fig4_pricing_paradox_aligned.png", bbox_inches="tight")
plt.show()

# ==============================================================================
# 6. Figure 5: Hierarchically Clustered Correlation Heatmap
# ==============================================================================
subgrade_map = {sg: i + 1 for i, sg in enumerate(SUBGRADE_ORDER)}
corr_mat = pd.DataFrame({
    "Default (0/1)": df["is_default"],
    "Net Return (%)": df["net_return_pct"],
    "Interest Rate (%)": df["int_rate"],
    "Sub-Grade (1-35)": df["sub_grade"].map(subgrade_map),
    "Long Term (60M)": (df["term"] == "60 months").astype(int),
    "Revolving Util (%)": df["revol_util"],
    "Debt-to-Income (DTI)": df["dti"],
    "Loan-to-Income": df["loan_to_income"].clip(upper=1.5),
    "Loan Amount ($)": df["loan_amnt"],
    "Log Annual Income": np.log10(df["annual_inc"]),
    "FICO Score": df["fico_mid"],
}).dropna().corr(method="pearson")

g = sns.clustermap(
    corr_mat, method="ward", cmap="RdBu_r", vmin=-0.85, vmax=0.85, center=0,
    annot=True, fmt=".2f", annot_kws={"size": 8.5}, linewidths=0.6,
    figsize=(9.5, 8.5), dendrogram_ratio=(0.14, 0.14),
    cbar_pos=(0.02, 0.83, 0.025, 0.13), cbar_kws={"label": "Pearson r"},
)
g.ax_heatmap.set_xticklabels(g.ax_heatmap.get_xticklabels(), rotation=38, ha="right", fontsize=9.5)
g.ax_heatmap.set_yticklabels(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=9.5)
g.fig.suptitle("Figure 5: Hierarchically Clustered Correlation Heatmap of Borrower & Loan Features", fontsize=12.5, fontweight="bold", y=1.02)
g.savefig("figures/fig5_clustered_correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.show()

# ==============================================================================
# 7. Figure 6: Within-Grade Default Escalation across DTI & Term (Small Multiples)
# ==============================================================================
sub_dti = df[df["dti"].between(0, 40)].assign(
    grade_panel=lambda d: d["grade"].replace({"F": "F–G", "G": "F–G"}),
    dti_bin=lambda d: pd.cut(d["dti"], bins=np.arange(0, 42, 2), include_lowest=True),
)
binned = (
    sub_dti.groupby(["grade_panel", "term", "dti_bin"], observed=True, as_index=False)
    .agg(dti_mean=("dti", "mean"), default_rate=("is_default", lambda s: s.mean() * 100), n_loans=("is_default", "count"))
    .query("n_loans >= 30")
)

panels = ["A", "B", "C", "D", "E", "F–G"]
panel_titles = [
    "Grade A (Prime)", "Grade B (Near-Prime)", "Grade C (Mid-Tier)",
    "Grade D (Subprime)", "Grade E (High Risk)", "Grade F–G (Deep Subprime)",
]

fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
for ax, gp, ptitle in zip(axes.flat, panels, panel_titles):
    for term_val, color, label in [("36 months", "#1f6feb", "36 Months"), ("60 months", "#d93025", "60 Months")]:
        g_sub = binned[(binned["grade_panel"] == gp) & (binned["term"] == term_val)]
        ax.scatter(
            g_sub["dti_mean"], g_sub["default_rate"], s=np.sqrt(g_sub["n_loans"]) * 1.3,
            color=color, alpha=0.65, edgecolors="white", linewidth=0.6, label=label,
        )
        coef = np.polyfit(g_sub["dti_mean"], g_sub["default_rate"], 1, w=np.sqrt(g_sub["n_loans"]))
        x_line = np.linspace(g_sub["dti_mean"].min(), g_sub["dti_mean"].max(), 50)
        ax.plot(x_line, np.polyval(coef, x_line), color=color, linewidth=2.0)

    ax.set_title(ptitle, fontsize=11, fontweight="bold")
    ax.grid(linestyle=":", alpha=0.45)
    if gp in ["D", "E", "F–G"]:
        ax.set_xlabel("Debt-to-Income Ratio, DTI (%)", fontsize=10)
    if gp in ["A", "D"]:
        ax.set_ylabel("Realized Default Rate (%)", fontsize=10)

axes[0, 0].legend(title="Loan Term (Bubble = Volume)", loc="upper left", frameon=True, fontsize=8.8)
fig.suptitle("Figure 6: Within-Grade Default Escalation across DTI Ratio & Loan Term (Small Multiples)", fontsize=13, fontweight="bold", x=0.01, ha="left", y=1.01)
plt.tight_layout()
plt.savefig("figures/fig6_faceted_dti_vulnerability.png", bbox_inches="tight")
plt.show()

# ==============================================================================
# 8. Figure 7: 3D Credit Risk Surface & Isoline Contour Projection
# ==============================================================================
fico_edges = np.arange(660, 801, 10)
dti_edges = np.arange(0, 37, 3)
grid_sub = df[df["fico_mid"].between(660, 800) & df["dti"].between(0, 36)].assign(
    fico_bin=lambda d: pd.cut(d["fico_mid"], bins=fico_edges, include_lowest=True),
    dti_bin=lambda d: pd.cut(d["dti"], bins=dti_edges, include_lowest=True),
)
pivot_def = grid_sub.groupby(["fico_bin", "dti_bin"], observed=True)["is_default"].mean().unstack() * 100
Z_smooth = gaussian_filter(pivot_def.interpolate(axis=1).interpolate(axis=0).bfill().ffill().values, sigma=0.65)

fig7 = go.Figure(
    go.Surface(
        x=0.5 * (dti_edges[:-1] + dti_edges[1:]),
        y=0.5 * (fico_edges[:-1] + fico_edges[1:]),
        z=Z_smooth,
        colorscale="YlOrRd", cmin=3, cmax=30,
        colorbar=dict(title="Default<br>Rate (%)", len=0.72, x=0.90),
        contours=dict(z=dict(show=True, usecolormap=True, highlightcolor="white", project=dict(z=True), start=5, end=30, size=5)),
        hovertemplate="<b>FICO Score:</b> %{y:.0f}<br><b>DTI Ratio:</b> %{x:.1f}%<br><b>Default Rate:</b> %{z:.2f}%<extra></extra>",
    )
)
fig7.update_layout(
    title="<b>Figure 7: 3D Credit Risk Surface & Isoline Contour Projection (FICO × DTI → Default Rate)</b>",
    width=980, height=680, margin=dict(t=55, l=15, r=15, b=20), font=dict(family="Arial", size=11.5),
    scene=dict(
        xaxis=dict(title="Debt-to-Income, DTI (%)", backgroundcolor="#f5f7fa", gridcolor="white", showbackground=True),
        yaxis=dict(title="FICO Credit Score", backgroundcolor="#f5f7fa", gridcolor="white", showbackground=True),
        zaxis=dict(title="Default Rate (%)", range=[0, 33], backgroundcolor="#f5f7fa", gridcolor="white", showbackground=True),
        camera=dict(eye=dict(x=-1.65, y=1.65, z=1.12)),
        aspectratio=dict(x=1.1, y=1.1, z=0.82),
    ),
)
fig7.write_html("figures/fig7_3d_risk_surface.html")
fig7.show()

# ==============================================================================
# 9. Figure 8: Spatial Disparities Across U.S. States (Dual Choropleth Maps)
# ==============================================================================
state_df = (
    df.groupby("addr_state", as_index=False)
    .agg(
        n_loans=("funded_amnt", "count"),
        funded_M=("funded_amnt", lambda s: s.sum() / 1e6),
        obs_def=("is_default", lambda s: s.mean() * 100),
        exp_def=("expected_def", lambda s: s.mean() * 100),
        avg_int=("int_rate", "mean"),
        avg_dti=("dti", "mean"),
        avg_fico=("fico_mid", "mean"),
        share_60m=("term", lambda s: (s == "60 months").mean() * 100),
    )
    .query("n_loans >= 500")
    .copy()
)
state_df["excess_def"] = state_df["obs_def"] - state_df["exp_def"]
max_abs = np.ceil(state_df["excess_def"].abs().max() * 10) / 10

fig8 = make_subplots(
    rows=1, cols=2, specs=[[{"type": "choropleth"}, {"type": "choropleth"}]],
    subplot_titles=[
        "<b>(a) Total Funded Volume ($M) — Population Confound</b>",
        "<b>(b) Risk-Adjusted Excess Default (%) — Regional Surprise</b>",
    ],
    horizontal_spacing=0.08,
)
fig8.add_trace(
    go.Choropleth(
        locations=state_df["addr_state"], locationmode="USA-states", z=state_df["funded_M"],
        colorscale="Blues", colorbar=dict(title="Volume<br>($M)", len=0.65, thickness=13, x=0.465, y=0.5),
        hovertemplate="<b>State: %{location}</b><br>Funded Volume: $%{z:,.0f}M<extra></extra>",
    ),
    row=1, col=1,
)
fig8.add_trace(
    go.Choropleth(
        locations=state_df["addr_state"], locationmode="USA-states", z=state_df["excess_def"],
        colorscale="RdBu_r", zmin=-max_abs, zmax=max_abs,
        colorbar=dict(title="Excess<br>Def (%)", len=0.65, thickness=13, x=1.01, y=0.5),
        customdata=state_df[["obs_def", "exp_def", "n_loans"]].values,
        hovertemplate="<b>State: %{location}</b><br>Observed: %{customdata[0]:.2f}%<br>Expected: %{customdata[1]:.2f}%<br>Excess: %{z:+.2f}%<extra></extra>",
    ),
    row=1, col=2,
)
fig8.update_geos(scope="usa", projection_type="albers usa", lakecolor="white")
fig8.update_layout(
    title="<b>Figure 8: Spatial Disparities Across U.S. States — Raw Volume Trap vs. Risk-Adjusted Excess Default</b>",
    width=1180, height=520, margin=dict(t=75, l=10, r=45, b=15), font=dict(family="Arial", size=11.5),
)
fig8.write_html("figures/fig8_spatial_choropleth_comparison.html")
fig8.show()

# ==============================================================================
# 10. Figure 9: State Credit-Risk Similarity Network & Adjacency Matrix
# ==============================================================================
feat_cols = ["obs_def", "excess_def", "avg_int", "avg_dti", "avg_fico", "share_60m"]
st = state_df.reset_index(drop=True)
X_std = (st[feat_cols].values - st[feat_cols].values.mean(axis=0)) / st[feat_cols].values.std(axis=0)

dist_mat = squareform(pdist(X_std, metric="euclidean"))
sigma = np.median(dist_mat[np.triu_indices_from(dist_mat, k=1)])
sim_mat = np.exp(-(dist_mat ** 2) / (2 * sigma ** 2))
np.fill_diagonal(sim_mat, 0)

states = st["addr_state"].tolist()
n_st = len(states)
G = nx.Graph()
G.add_nodes_from(states)
for i in range(n_st):
    for j in np.argsort(sim_mat[i])[::-1][:6]:
        G.add_edge(states[i], states[j], weight=float(sim_mat[i, j]))

exc_lookup = st.set_index("addr_state")["excess_def"].to_dict()
raw_comms = [list(c) for c in nx.community.louvain_communities(G, weight="weight", resolution=1.05, seed=42)]
sorted_comms = sorted(raw_comms, key=lambda c: np.mean([exc_lookup[u] for u in c]))
K = len(sorted_comms)

comm_palette = ["#2b6cb0", "#2a9d8f", "#f4a261", "#d93025"] if K == 4 else sns.color_palette("RdYlBu_r", K).as_hex()
node_comm = {u: cid for cid, comm in enumerate(sorted_comms) for u in comm}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.8), gridspec_kw={"width_ratios": [1.05, 1]})

pos = nx.spring_layout(G, k=0.58, iterations=200, seed=42, weight="weight")
intra_edges = [(u, v) for u, v in G.edges() if node_comm[u] == node_comm[v]]
inter_edges = [(u, v) for u, v in G.edges() if node_comm[u] != node_comm[v]]

nx.draw_networkx_edges(G, pos, edgelist=inter_edges, ax=ax1, edge_color="#ced4da", width=0.8, alpha=0.5)
for cid, comm in enumerate(sorted_comms):
    c_edges = [(u, v) for u, v in intra_edges if node_comm[u] == cid]
    avg_exc = np.mean([exc_lookup[u] for u in comm])
    nx.draw_networkx_edges(G, pos, edgelist=c_edges, ax=ax1, edge_color=comm_palette[cid], width=1.4, alpha=0.6)
    nx.draw_networkx_nodes(
        G, pos, nodelist=comm, node_size=[190 + G.degree(u) * 20 for u in comm],
        node_color=comm_palette[cid], edgecolors="white", linewidths=1.2,
        label=f"Cluster {cid+1} (n={len(comm)}, Excess: {avg_exc:+.2f}%)", ax=ax1,
    )
nx.draw_networkx_labels(G, pos, font_size=7.5, font_weight="bold", font_color="white", ax=ax1)
ax1.set_title("(a) Force-Directed Node-Link Network (Size = Degree)", fontsize=11.5, fontweight="bold")
ax1.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.04),
    ncol=2,
    fontsize=8.8,
    frameon=False,
    title="Risk-Homogeneous State Clusters",
)
ax1.axis("off")

ordered_states = [u for comm in sorted_comms for u in sorted(comm, key=lambda x: exc_lookup[x])]
idx_map = {u: i for i, u in enumerate(ordered_states)}
adj_plot = np.zeros((n_st, n_st), dtype=int)
for u, v in G.edges():
    i, j = idx_map[u], idx_map[v]
    adj_plot[i, j] = adj_plot[j, i] = (node_comm[u] + 2) if node_comm[u] == node_comm[v] else 1

cmap = ListedColormap(["#f8f9fa", "#ced4da"] + list(comm_palette[:K]))
norm = BoundaryNorm(np.arange(-0.5, K + 2.5, 1), cmap.N)
ax2.imshow(adj_plot, cmap=cmap, norm=norm, aspect="equal")

start = 0
for cid, comm in enumerate(sorted_comms):
    sz = len(comm)
    ax2.add_patch(patches.Rectangle((start - 0.5, start - 0.5), sz, sz, linewidth=1.8, edgecolor=comm_palette[cid], facecolor="none", linestyle="--"))
    start += sz

ax2.set_xticks(range(n_st))
ax2.set_yticks(range(n_st))
ax2.set_xticklabels(ordered_states, rotation=90, fontsize=6.8)
ax2.set_yticklabels(ordered_states, fontsize=6.8)
ax2.set_title("(b) Community-Reordered Adjacency Matrix (Grey = Inter-Cluster)", fontsize=11.5, fontweight="bold")

fig.suptitle("Figure 9: U.S. State Credit-Risk Similarity Network — Node-Link Topology vs. Adjacency Matrix", fontsize=13, fontweight="bold", x=0.01, ha="left", y=1.01)
plt.tight_layout()
plt.savefig("figures/fig9_network_and_adjacency_matrix.png", dpi=300, bbox_inches="tight")
plt.show()
