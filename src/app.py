import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

# Make sure the figures folder exists
os.makedirs("figures", exist_ok=True)
st.set_page_config(page_title="Atlantic Cyclone Trends (1975 to 2024)", layout="wide")
sns.set_theme(style="whitegrid")

# ==============================================================================
# HEADER & SUMMARY
# ==============================================================================
st.title("50-Year Trends in North Atlantic Hurricanes (1975 to 2024)")
st.subheader("Storm Strength, Size, and Early Severity Prediction")
st.markdown(
    "**Author:** Melinda Garren | "
    "**Repository:** `atlantic-cyclone-trends` | "
    "**Data Source:** NOAA / Kaggle `storms.csv`"
)

with st.container(border=True):
    st.markdown("### Summary")
    st.markdown("""
    **Problem Statement:** Figuring out whether North Atlantic hurricanes are getting stronger over recent 
    decades, and how storm strength connects to storm size and early forecasting, is important for protecting 
    coastal communities and planning for emergency responses.

    **Data & Methodology:** Using 50 years of 6-hour storm tracking data (1975 to 2024), I cleaned out invalid 
    negative values and grouped the records by individual storm so each row represents one independent system. 
    The **Primary Analysis (1975 to 2024)** compares peak wind speeds and the share of Category 4 and 5 
    hurricanes between 1975-1999 and 2000-2024. The **Secondary Analysis (2004 to 2024)** looks at how storm 
    size relates to intensity and compares Logistic Regression and Random Forest models for predicting severe 
    storms early on, along with a LangChain and Gemini API assistant.

     **Key Takeaways:**
    * **Primary (Peak Wind Speed):** Storm-level average peak winds increased significantly from `58.39 kt` (1975-1999) to `68.82 kt` (2000-2024) ($t = 4.62$, one-tailed $p = 2.27 \\times 10^{-6}$).
    * **Primary (Category 4-5 Share):** The share of Category 4-5 hurricanes rose significantly from `8.06%` (30/372) in 1975-1999 to `13.07%` (57/436) in 2000-2024 ($z = 2.29$, one-tailed $p = 0.0110$).
    * **Secondary (Size & Modeling):** Storm diameter did not differ significantly across Categories 1-5 (ANOVA $F = 1.57$, $p = 0.1855$), though rank correlation showed a moderate-to-strong link between size and peak wind ($\\rho = 0.70$). For early `is_major_hurricane` prediction, Logistic Regression achieved `0.7866` ROC-AUC (`0.3891` PR-AUC) while Random Forest achieved `0.7765` ROC-AUC (`0.4489` PR-AUC).
    """)


# ==============================================================================
# 1. DATA LOADING, CLEANING & GROUPING BY STORM
# ==============================================================================
@st.cache_data
def load_and_clean_data():
    df = pd.read_csv("data/storms.csv")
    raw_rows, raw_cols = df.shape

    sentinel_cols = ["pressure", "tropicalstorm_force_diameter", "hurricane_force_diameter"]
    sentinel_counts = {col: int((df[col] < 0).sum()) for col in sentinel_cols}

    for col in sentinel_cols:
        df[col] = df[col].where(df[col] >= 0, np.nan)

    df["date"] = pd.to_datetime(df[["year", "month", "day"]], errors="coerce")
    df["day_of_season"] = df["date"].dt.dayofyear
    df = df.sort_values(["year", "name", "month", "day", "hour"])

    # Group 6-hour track records into one row per storm so each storm is independent
    storms = df.groupby(["year", "name"], as_index=False).agg(
        peak_wind=("wind", "max"),
        min_pressure=("pressure", "min"),
        peak_category=("category", "max"),
        max_ts_diameter=("tropicalstorm_force_diameter", "max"),
        max_hu_diameter=("hurricane_force_diameter", "max"),
        init_lat=("lat", "first"),
        init_long=("long", "first"),
        init_pressure=("pressure", "first"),
        init_day_of_season=("day_of_season", "first"),
        track_points=("wind", "count"),
    )

    storms["era"] = np.where(
        storms["year"] <= 1999, "Historical (1975-1999)", "Modern (2000-2024)"
    )
    storms["decade"] = (storms["year"] // 10) * 10
    storms["is_major_hurricane"] = (storms["peak_category"] >= 3).astype(int)
    storms["is_cat4_5"] = (storms["peak_category"] >= 4).astype(int)

    # Keep size-based checks strictly in 2004-2024
    storms_size = storms[
        (storms["year"] >= 2004) & (storms["max_ts_diameter"].notna())
    ].copy()
    expansive_thresh = storms_size["max_ts_diameter"].quantile(0.75)
    storms_size["is_expansive_storm"] = (
        storms_size["max_ts_diameter"] >= expansive_thresh
    ).astype(int)

    return storms, storms_size, raw_rows, raw_cols, sentinel_counts, expansive_thresh


storms, storms_size, raw_rows, raw_cols, sentinel_counts, expansive_thresh = load_and_clean_data()

st.header("1. Dataset Overview, Cleaning, and Grouping by Storm")
c1, c2, c3 = st.columns(3)
c1.metric("6-Hour Track Records", f"{raw_rows:,} rows x {raw_cols} cols")
c2.metric("Unique Storms (1975 to 2024)", f"{len(storms):,}")
c3.metric("Size-Tracked Storms (2004 to 2024)", f"{len(storms_size):,}")

st.markdown("""
* **Keeping Storms Independent:** Because `storms.csv` records updates every 6 hours, rows from the same storm depend on each other. Grouping by `["year", "name"]` into storm-level summaries (`peak_wind`, `min_pressure`, `max_ts_diameter`) ensures each row represents one independent storm before running statistical tests.
* **Handling Missing Values:** Negative placeholder values in `pressure`, `tropicalstorm_force_diameter`, and `hurricane_force_diameter` were converted to `NaN` instead of dropping entire storms. Since storm wind diameter was only recorded consistently starting in 2004, all size-related checks use 2004 to 2024 data.
""")
st.write("**Negative Values Converted to NaN:**", sentinel_counts)

# ==============================================================================
# 2. PRIMARY ANALYSIS (1975 TO 2024): WIND SPEED & CATEGORY 4-5 SHARE
# ==============================================================================
st.header("2. Primary Analysis (1975 to 2024): Wind Speed and Category 4-5 Share")

st.subheader("2.1 Summary Statistics and Outlier Check (1.5 x IQR Rule)")
desc_cols = ["peak_wind", "min_pressure", "max_ts_diameter", "max_hu_diameter"]
st.dataframe(storms[desc_cols].describe().round(2))

outlier_summary = []
for col in ["peak_wind", "min_pressure", "max_ts_diameter"]:
    series = storms[col].dropna()
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((series < lower) | (series > upper)).sum())
    outlier_summary.append({
        "Variable": col,
        "Q1": round(q1, 2),
        "Q3": round(q3, 2),
        "Lower Fence": round(lower, 2),
        "Upper Fence": round(upper, 2),
        "Outliers Detected": n_out,
    })
st.table(pd.DataFrame(outlier_summary))
st.markdown("""
**Outlier Decision:** The flagged outliers are real extreme weather events (such as Category 5 hurricanes with very high winds and very low central pressure), not data entry mistakes. **These outliers are kept** so the analysis and models do not undercount severe storms.
""")

# Figure 1: 50-Year Rolling Averages
annual = storms.groupby("year", as_index=False).agg(
    mean_peak_wind=("peak_wind", "mean"),
    mean_min_pressure=("min_pressure", "mean"),
    cat4_5_pct=("is_cat4_5", lambda s: s.mean() * 100),
)
annual["wind_roll"] = annual["mean_peak_wind"].rolling(5, center=True).mean()
annual["press_roll"] = annual["mean_min_pressure"].rolling(5, center=True).mean()
annual["cat45_roll"] = annual["cat4_5_pct"].rolling(5, center=True).mean()

fig1, axes1 = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
axes1[0].plot(annual["year"], annual["mean_peak_wind"], alpha=0.35, label="Annual Mean")
axes1[0].plot(annual["year"], annual["wind_roll"], color="crimson", lw=2.5, label="5-Yr Rolling Avg")
axes1[0].set_ylabel("Peak Wind (kt)")
axes1[0].set_title("50-Year Trends in Atlantic Storm Strength (1975 to 2024)")
axes1[0].legend()

axes1[1].plot(annual["year"], annual["mean_min_pressure"], alpha=0.35, label="Annual Mean")
axes1[1].plot(annual["year"], annual["press_roll"], color="navy", lw=2.5, label="5-Yr Rolling Avg")
axes1[1].set_ylabel("Min Pressure (mb)")
axes1[1].legend()

axes1[2].plot(annual["year"], annual["cat4_5_pct"], alpha=0.35, label="Annual %")
axes1[2].plot(annual["year"], annual["cat45_roll"], color="darkorange", lw=2.5, label="5-Yr Rolling Avg")
axes1[2].set_ylabel("Cat 4-5 (%)")
axes1[2].set_xlabel("Year")
axes1[2].legend()
plt.tight_layout()
fig1.savefig("figures/fig1_intensity_trends.png", dpi=200)
st.pyplot(fig1)
st.caption("**Figure 1:** Yearly averages and 5-year rolling trends for storm peak wind, minimum pressure, and Category 4-5 share (1975 to 2024).")
st.markdown("**Interpretation:** The 5-year rolling averages show a noticeable upward shift in mean peak wind speed (from ~50-60 kt in the late 1970s-1980s to ~65-73 kt after the mid-1990s) and a higher baseline share of Category 4-5 storms, while minimum central pressure shows wider year-to-year swings without a steady downward drop.")

# Figure 2: Decadal Boxplots
fig2, axes2 = plt.subplots(1, 2, figsize=(12, 4.5))
sns.boxplot(data=storms, x="decade", y="peak_wind", ax=axes2[0], palette="Reds")
axes2[0].set_title("Peak Wind Speed by Decade")
axes2[0].set_ylabel("Peak Wind (kt)")
axes2[0].set_xlabel("Decade")
sns.boxplot(data=storms, x="decade", y="min_pressure", ax=axes2[1], palette="Blues_r")
axes2[1].set_title("Minimum Central Pressure by Decade")
axes2[1].set_ylabel("Min Pressure (mb)")
axes2[1].set_xlabel("Decade")
plt.tight_layout()
fig2.savefig("figures/fig2_decadal_boxplots.png", dpi=200)
st.pyplot(fig2)
st.caption("**Figure 2:** Storm-level peak wind speed and minimum central pressure grouped by decade.")
st.markdown("**Interpretation:** Decadal boxplots show median peak winds rising from the 1970s-1980s into the 1990s-2020s, while central pressure medians remain relatively stable around ~988-992 mb with extreme Category 4-5 outliers appearing across multiple decades.")

# Hypothesis Test 1: Welch's One-Tailed t-Test on Peak Wind
hist_storms = storms[storms["era"] == "Historical (1975-1999)"]
mod_storms = storms[storms["era"] == "Modern (2000-2024)"]

hist_wind = hist_storms["peak_wind"].dropna()
mod_wind = mod_storms["peak_wind"].dropna()
t_stat, p_val_t = stats.ttest_ind(mod_wind, hist_wind, equal_var=False, alternative="greater")

st.subheader("2.2 Welch's Two-Sample t-Test: Peak Wind Speed (1975-1999 vs. 2000-2024)")
st.markdown(f"""
* **Null Hypothesis ($H_0$):** Average storm peak wind speed in 2000-2024 is less than or equal to 1975-1999 ($\\mu_{{\\text{{modern}}}} \\le \\mu_{{\\text{{hist}}}}$).
* **Alternative Hypothesis ($H_1$):** Average storm peak wind speed is higher in 2000-2024 ($\\mu_{{\\text{{modern}}}} > \\mu_{{\\text{{hist}}}}$).
* **Why This Test Fits:** It compares the average of a continuous number (wind speed) between two separate time periods without assuming both periods have the same spread.
* **Results:** 1975-1999 Mean = `{hist_wind.mean():.2f} kt` ($n={len(hist_wind)}$) | 2000-2024 Mean = `{mod_wind.mean():.2f} kt` ($n={len(mod_wind)}$) | $t = {t_stat:.4f}$, one-tailed $p = {p_val_t:.4e}$.
* **What It Means:** {"Reject $H_0$ ($p < 0.05$): Storms in 2000-2024 have significantly higher average peak wind speeds." if p_val_t < 0.05 else "Fail to reject $H_0$ ($p \\ge 0.05$): There is not enough evidence of a significant increase in average peak wind speed between the two periods."}
""")

# Hypothesis Test 2: Two-Proportion z-Test on Category 4-5 Share
n1, x1 = len(hist_storms), int(hist_storms["is_cat4_5"].sum())
n2, x2 = len(mod_storms), int(mod_storms["is_cat4_5"].sum())
p1, p2 = x1 / n1, x2 / n2
p_pool = (x1 + x2) / (n1 + n2)
se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
z_stat = (p2 - p1) / se_pool
p_val_prop = 1 - stats.norm.cdf(z_stat)

st.subheader("2.3 Two-Proportion z-Test: Share of Category 4-5 Storms (1975-1999 vs. 2000-2024)")
st.markdown(f"""
* **Null Hypothesis ($H_0$):** The share of Category 4-5 storms in 2000-2024 is less than or equal to 1975-1999 ($p_{{\\text{{modern}}}} \\le p_{{\\text{{hist}}}}$).
* **Alternative Hypothesis ($H_1$):** The share of Category 4-5 storms is higher in 2000-2024 ($p_{{\\text{{modern}}}} > p_{{\\text{{hist}}}}$).
* **Why This Test Fits:** It compares a yes/no outcome (Category 4-5 vs. everything else) across two independent time periods with large sample sizes.
* **Results:** 1975-1999 = `{x1}/{n1} ({p1*100:.2f}%)` | 2000-2024 = `{x2}/{n2} ({p2*100:.2f}%)` | $z = {z_stat:.4f}$, one-tailed $p = {p_val_prop:.4e}$.
* **What It Means:** {"Reject $H_0$ ($p < 0.05$): The share of Category 4-5 hurricanes is significantly higher in 2000-2024." if p_val_prop < 0.05 else "Fail to reject $H_0$ ($p \\ge 0.05$): There is not enough evidence that the share of Category 4-5 storms increased between the two periods."}
""")

# ==============================================================================
# 3. SECONDARY ANALYSIS (2004 TO 2024): STORM SIZE, STRENGTH & ML PREDICTION
# ==============================================================================
st.header("3. Secondary Analysis (2004 to 2024): Storm Size, Strength, and Machine Learning")

# Figure 3: Boxplot + Stripplot Across Categories
cat_storms = storms_size[storms_size["peak_category"].between(1, 5)]
fig3, ax3 = plt.subplots(figsize=(9, 4.5))
sns.boxplot(data=cat_storms, x="peak_category", y="max_ts_diameter", palette="viridis", showfliers=False, ax=ax3)
sns.stripplot(data=cat_storms, x="peak_category", y="max_ts_diameter", color="black", alpha=0.45, size=4, jitter=True, ax=ax3)
ax3.set_title("Storm Wind Diameter Across Hurricane Categories (2004 to 2024)")
ax3.set_xlabel("Saffir-Simpson Category")
ax3.set_ylabel("Max Tropical Storm Force Diameter (nmi)")
plt.tight_layout()
fig3.savefig("figures/fig3_diameter_by_category.png", dpi=200)
st.pyplot(fig3)
st.caption("**Figure 3:** Boxplots and individual storm points showing maximum tropical-storm-force wind diameter across Categories 1 to 5 (2004 to 2024).")
st.markdown("**Interpretation:** While median tropical-storm-force diameter drifts upward slightly from Category 1 (~240 nmi) to Category 4-5 (~400-425 nmi), the wide spread and overlapping boxes explain why the one-way ANOVA does not find a statistically significant difference across categories.")

# One-Way ANOVA
cat_groups = [
    storms_size[storms_size["peak_category"] == c]["max_ts_diameter"].dropna()
    for c in range(1, 6)
]
f_stat, p_val_anova = stats.f_oneway(*cat_groups)

st.subheader("3.1 One-Way ANOVA: Storm Diameter Across Categories 1-5")
st.markdown(f"""
* **Null Hypothesis ($H_0$):** Average maximum tropical-storm-force diameter is the same across all five hurricane categories.
* **Why This Test Fits:** It compares a continuous measurement (`max_ts_diameter`) across more than two separate groups (Categories 1 through 5).
* **Results:** $F = {f_stat:.4f}$, $p = {p_val_anova:.4e}$.
* **What It Means:** {"Reject $H_0$ ($p < 0.05$): Storm size differs significantly across hurricane categories." if p_val_anova < 0.05 else "Fail to reject $H_0$ ($p \\ge 0.05$): No significant difference in storm size across categories."}
""")

# Correlation Matrices
corr_cols = ["min_pressure", "peak_wind", "max_ts_diameter"]
st.subheader("3.2 Pearson and Spearman Correlations (2004 to 2024)")
col_p, col_s = st.columns(2)
col_p.write("**Pearson Correlation ($r$)**")
col_p.dataframe(storms_size[corr_cols].corr(method="pearson").round(4))
col_s.write("**Spearman Rank Correlation ($\\rho$)**")
col_s.dataframe(storms_size[corr_cols].corr(method="spearman").round(4))

# Machine Learning: Baseline vs. Advanced
st.subheader("3.3 Machine Learning Models and Threshold Tuning")
st.markdown("Here I compared a simple baseline model (**Logistic Regression**) with a tree-based model (**Random Forest**) to see how well a storm's starting location, timing, and pressure predict extreme severity.")

for target_choice in ["is_major_hurricane", "is_expansive_storm"]:
    st.markdown(f"#### Target: `{target_choice}`")
    features = ["init_lat", "init_long", "init_day_of_season", "init_pressure"]

    ml_df = storms_size[features + [target_choice]].dropna()
    X_train, X_test, y_train, y_test = train_test_split(
        ml_df[features],
        ml_df[target_choice],
        test_size=0.25,
        random_state=42,
        stratify=ml_df[target_choice],
    )

    models = {
        "Baseline: Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", random_state=42)
        ),
        "Advanced: Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, class_weight="balanced", random_state=42
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
        f1s = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
        best_idx = int(np.argmax(f1s))
        best_thresh = thresholds[best_idx]
        preds = (probs >= best_thresh).astype(int)

        st.markdown(f"**{name}**")
        st.write(
            f"**ROC-AUC:** `{roc_auc_score(y_test, probs):.4f}` | "
            f"**PR-AUC:** `{average_precision_score(y_test, probs):.4f}` | "
            f"**Tuned Threshold:** `{best_thresh:.3f}`"
        )
        st.text(classification_report(y_test, preds, zero_division=0))

# ==============================================================================
# 4. AI-ASSISTED INTERPRETATION (LANGCHAIN + GEMINI API)
# ==============================================================================
st.header("4. AI-Assisted Interpretation (LangChain + Gemini API)")
user_prompt = st.text_area(
    "Enter a prompt for the Gemini assistant:",
    value=(
        f"Given Welch's t-test (t={t_stat:.2f}, p={p_val_t:.2e}) on peak winds, "
        f"the Two-Proportion z-test (z={z_stat:.2f}, p={p_val_prop:.4e}) on Category 4-5 share, "
        f"and ANOVA (F={f_stat:.2f}, p={p_val_anova:.4e}) on storm diameter, "
        "what data or weather measurement limits should I mention in my conclusion?"
    ),
)

if st.button("Run LangChain Analysis"):
    if not os.getenv("GOOGLE_API_KEY"):
        st.warning("Set GOOGLE_API_KEY in your terminal before running the Gemini API call.")
    else:
        try:
            with st.spinner("Waiting for Gemini..."):
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.1-flash-lite",
                    temperature=0.2,
                    timeout=60,
                    max_retries=3,
                )
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful data science assistant. Keep your answer clear, concise, and point out any statistical caveats."),
                    ("human", "{question}"),
                ])
                chain = prompt | llm
                
                raw_content = chain.invoke({"question": user_prompt}).content
                if isinstance(raw_content, list):
                    ai_response = "\n\n".join(
                        block["text"]
                        for block in raw_content
                        if isinstance(block, dict) and block.get("type") == "text"
                    )
                else:
                    ai_response = raw_content
                st.info(ai_response)
        except Exception as e:
            st.error(f"Gemini API error: {e}")

# ==============================================================================
# 5. FINAL CONCLUSIONS & LIMITATIONS
# ==============================================================================
st.header("5. Final Conclusions and Limitations")
st.markdown("""
### Summary of Findings
* **Storm Intensity (1975 to 2024):** North Atlantic tropical cyclones in 2000-2024 recorded significantly higher storm-level peak winds (`68.82 kt` vs. `58.39 kt`, $p = 2.27 \\times 10^{-6}$) and a significantly higher share of Category 4-5 hurricanes (`13.07%` vs. `8.06%`, $p = 0.0110$) compared to 1975-1999. Both findings remain statistically significant even under a stricter Bonferroni-adjusted threshold ($\\alpha = 0.05 / 3 = 0.0167$).
* **Storm Size vs. Strength (2004 to 2024):** Physical wind diameter did not differ significantly across Categories 1-5 in the one-way ANOVA ($F = 1.57$, $p = 0.1855$), showing that compact storms can still reach high wind categories and wide storms are not limited to Category 4-5. However, rank correlation shows a clear monotonic relationship between `max_ts_diameter` and `peak_wind` ($\\rho = 0.6971$) and `min_pressure` ($\\rho = -0.7623$).
* **Early Severity Prediction:** Using only initial storm coordinates, day of season, and initial central pressure, both Logistic Regression (`0.7866` ROC-AUC) and Random Forest (`0.7765` ROC-AUC, higher `0.4489` PR-AUC) captured meaningful early signal for `is_major_hurricane` after tuning thresholds for class imbalance.

### Limitations & Future Work
* **Historical Detection Bias:** Storms in the 1970s and 1980s over the open ocean had sparser satellite and aircraft coverage than modern storms, which may understate historical peak winds.
* **Category Threshold ("Cliff") Effect:** Grouping storms into Category 4-5 vs. all others treats 129 kt and 130 kt differently despite minimal physical difference, which is why testing continuous `peak_wind` alongside Category 4-5 share was essential.
* **Confounding Environmental Drivers:** This dataset tracks storm attributes without sea surface temperatures, vertical wind shear, or El Nino/La Nina indices, so results describe observed trends rather than direct causal mechanisms.
""")

st.markdown("""Link to GitHub Repository: https://github.com/ShinyFerret84/atlantic-cyclone-trends""")