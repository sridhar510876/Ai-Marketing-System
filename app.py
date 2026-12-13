
```python
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Marketing Optimization System",
    page_icon="📊",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================

st.title("🤖 AI Marketing Optimization System")
st.caption(
    "AI-driven campaign analytics, prediction, anomaly detection, "
    "segmentation, creative analysis and budget optimization"
)

# =========================================================
# DATA GENERATION
# =========================================================

@st.cache_data
def generate_data():

    np.random.seed(42)

    campaigns = [
        "Google Ads",
        "Facebook Ads",
        "Instagram Ads"
    ]

    rows = []

    for day in range(1, 91):

        for campaign in campaigns:

            impressions = np.random.randint(7000, 18000)

            if campaign == "Google Ads":
                ctr_base = 0.065
                conversion_rate = 0.095
                cost_base = 190

            elif campaign == "Facebook Ads":
                ctr_base = 0.045
                conversion_rate = 0.065
                cost_base = 175

            else:
                ctr_base = 0.055
                conversion_rate = 0.082
                cost_base = 160

            ctr = max(
                0.01,
                np.random.normal(ctr_base, 0.008)
            )

            clicks = max(
                1,
                int(impressions * ctr)
            )

            cost = max(
                50,
                np.random.normal(cost_base, 30)
            )

            conversions = max(
                1,
                int(
                    clicks
                    * np.random.normal(
                        conversion_rate,
                        0.015
                    )
                )
            )

            cpc = cost / clicks
            cpm = (cost / impressions) * 1000
            cpa = cost / conversions

            revenue = conversions * np.random.normal(
                98,
                12
            )

            roas = revenue / cost

            rows.append([
                day,
                campaign,
                impressions,
                clicks,
                cost,
                conversions,
                revenue,
                ctr,
                cpc,
                cpm,
                cpa,
                roas
            ])

    return pd.DataFrame(
        rows,
        columns=[
            "Day",
            "Campaign",
            "Impressions",
            "Clicks",
            "Cost",
            "Conversions",
            "Revenue",
            "CTR",
            "CPC",
            "CPM",
            "CPA",
            "ROAS"
        ]
    )


df = generate_data()

# =========================================================
# CAMPAIGN SUMMARY
# =========================================================

summary = (
    df.groupby("Campaign")
    .agg({
        "Impressions": "sum",
        "Clicks": "sum",
        "Cost": "sum",
        "Conversions": "sum",
        "Revenue": "sum"
    })
    .reset_index()
)

summary["CTR"] = (
    summary["Clicks"] /
    summary["Impressions"]
)

summary["CPC"] = (
    summary["Cost"] /
    summary["Clicks"]
)

summary["CPA"] = (
    summary["Cost"] /
    summary["Conversions"]
)

summary["ROAS"] = (
    summary["Revenue"] /
    summary["Cost"]
)

# =========================================================
# KPI SECTION
# =========================================================

total_cost = summary["Cost"].sum()
total_revenue = summary["Revenue"].sum()
total_clicks = summary["Clicks"].sum()
total_conversions = summary["Conversions"].sum()

overall_roas = total_revenue / total_cost

best_campaign = (
    summary.loc[
        summary["ROAS"].idxmax(),
        "Campaign"
    ]
)

underperforming = summary[
    summary["ROAS"] < summary["ROAS"].median()
]["Campaign"].tolist()

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Campaigns",
    len(summary)
)

col2.metric(
    "Total Spend",
    f"₹{total_cost:,.0f}"
)

col3.metric(
    "Clicks",
    f"{total_clicks:,.0f}"
)

col4.metric(
    "Conversions",
    f"{total_conversions:,.0f}"
)

col5.metric(
    "Overall ROAS",
    f"{overall_roas:.2f}x"
)

st.divider()

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.header("⚙️ Controls")

selected_campaign = st.sidebar.selectbox(
    "Select Campaign",
    ["All"] + summary["Campaign"].tolist()
)

# =========================================================
# TABS
# =========================================================

tabs = st.tabs([
    "📊 Analytics",
    "🤖 ML Prediction",
    "🚨 Anomaly Detection",
    "👥 Segmentation",
    "🎨 Creative Analysis",
    "💰 Budget Optimization",
    "💡 AI Recommendations",
    "📄 Reports"
])

# =========================================================
# TAB 1 - ANALYTICS
# =========================================================

with tabs[0]:

    st.header("Campaign Performance Analytics")

    if selected_campaign == "All":
        display_data = summary.copy()
    else:
        display_data = summary[
            summary["Campaign"] == selected_campaign
        ]

    st.dataframe(
        display_data.style.format({
            "Cost": "₹{:,.0f}",
            "Revenue": "₹{:,.0f}",
            "CTR": "{:.2%}",
            "CPC": "₹{:.2f}",
            "CPA": "₹{:.2f}",
            "ROAS": "{:.2f}x"
        }),
        use_container_width=True
    )

    st.subheader("ROAS Comparison")

    fig, ax = plt.subplots()

    ax.bar(
        summary["Campaign"],
        summary["ROAS"]
    )

    ax.set_ylabel("ROAS")
    ax.set_xlabel("Campaign")
    ax.set_title("Campaign ROAS")

    st.pyplot(fig)

    st.subheader("Conversions Comparison")

    fig, ax = plt.subplots()

    ax.bar(
        summary["Campaign"],
        summary["Conversions"]
    )

    ax.set_ylabel("Conversions")
    ax.set_xlabel("Campaign")
    ax.set_title("Campaign Conversions")

    st.pyplot(fig)

    st.subheader("CTR Comparison")

    fig, ax = plt.subplots()

    ax.bar(
        summary["Campaign"],
        summary["CTR"]
    )

    ax.set_ylabel("CTR")
    ax.set_xlabel("Campaign")
    ax.set_title("Campaign CTR")

    st.pyplot(fig)

    st.subheader("Cost vs Revenue")

    fig, ax = plt.subplots()

    x = np.arange(len(summary))

    ax.bar(
        x - 0.2,
        summary["Cost"],
        width=0.4,
        label="Cost"
    )

    ax.bar(
        x + 0.2,
        summary["Revenue"],
        width=0.4,
        label="Revenue"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(summary["Campaign"])
    ax.legend()

    st.pyplot(fig)

# =========================================================
# TAB 2 - ML PREDICTION
# =========================================================

with tabs[1]:

    st.header("🤖 Machine Learning Conversion Prediction")

    features = [
        "Impressions",
        "Clicks",
        "Cost",
        "CTR",
        "CPC",
        "CPA",
        "ROAS"
    ]

    X = df[features]
    y = df["Conversions"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=150,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "MAE",
        f"{mae:.2f}"
    )

    c2.metric(
        "RMSE",
        f"{rmse:.2f}"
    )

    c3.metric(
        "R² Score",
        f"{r2:.2f}"
    )

    st.subheader("Feature Importance")

    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    st.bar_chart(
        importance.set_index("Feature")
    )

    st.dataframe(
        importance,
        use_container_width=True
    )

# =========================================================
# TAB 3 - ANOMALY DETECTION
# =========================================================

with tabs[2]:

    st.header("🚨 Campaign Anomaly Detection")

    anomaly_features = [
        "CTR",
        "Conversions",
        "ROAS"
    ]

    anomaly_model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    df_anomaly = df.copy()

    df_anomaly["Anomaly"] = anomaly_model.fit_predict(
        df_anomaly[anomaly_features]
    )

    df_anomaly["Status"] = np.where(
        df_anomaly["Anomaly"] == -1,
        "Anomaly",
        "Normal"
    )

    anomaly_count = (
        df_anomaly["Status"] == "Anomaly"
    ).sum()

    st.metric(
        "Detected Anomalies",
        int(anomaly_count)
    )

    st.dataframe(
        df_anomaly[
            df_anomaly["Status"] == "Anomaly"
        ],
        use_container_width=True
    )

    st.info(
        "Anomalies indicate unusual campaign behaviour "
        "and should be investigated before making budget decisions."
    )

# =========================================================
# TAB 4 - SEGMENTATION
# =========================================================

with tabs[3]:

    st.header("👥 Campaign Segmentation & Audience Analysis")

    segmentation = summary.copy()

    segmentation["Performance Segment"] = np.where(
        segmentation["ROAS"] >= segmentation["ROAS"].median(),
        "High Performer",
        "Needs Improvement"
    )

    segmentation["Audience Strategy"] = segmentation[
        "Campaign"
    ].map({
        "Google Ads": "High Intent Search Audience",
        "Facebook Ads": "Interest Based Audience",
        "Instagram Ads": "Lookalike / Social Audience"
    })

    segmentation["Audience Recommendation"] = segmentation[
        "Campaign"
    ].map({
        "Google Ads":
            "Focus on high-intent keywords and remarketing.",
        "Facebook Ads":
            "Test interest clusters and retargeting audiences.",
        "Instagram Ads":
            "Test lookalike audiences and engaging visual creatives."
    })

    st.dataframe(
        segmentation[
            [
                "Campaign",
                "Performance Segment",
                "Audience Strategy",
                "Audience Recommendation"
            ]
        ],
        use_container_width=True
    )

# =========================================================
# TAB 5 - CREATIVE ANALYSIS
# =========================================================

with tabs[4]:

    st.header("🎨 Creative Performance Analysis")

    np.random.seed(100)

    creative_rows = []

    creative_types = [
        "Image",
        "Video",
        "Carousel"
    ]

    for campaign in summary["Campaign"]:

        for i in range(4):

            creative_type = np.random.choice(
                creative_types
            )

            headline_length = np.random.randint(
                20,
                80
            )

            cta_present = np.random.choice(
                [0, 1]
            )

            image_quality = np.random.uniform(
                0.55,
                0.98
            )

            engagement = np.random.uniform(
                0.40,
                0.95
            )

            conversion_rate = np.random.uniform(
                0.03,
                0.12
            )

            text_score = (
                0.6 * cta_present
                + 0.4 * min(
                    headline_length / 70,
                    1
                )
            )

            image_score = image_quality

            performance_score = (
                0.30 * text_score
                + 0.30 * image_score
                + 0.40 * engagement
            )

            creative_rows.append([
                campaign,
                creative_type,
                headline_length,
                cta_present,
                image_quality,
                engagement,
                conversion_rate,
                text_score,
                image_score,
                performance_score
            ])

    creative_df = pd.DataFrame(
        creative_rows,
        columns=[
            "Campaign",
            "Creative Type",
            "Headline Length",
            "CTA Present",
            "Image Quality",
            "Engagement Score",
            "Conversion Rate",
            "Text Feature Score",
            "Image Feature Score",
            "Creative Performance Score"
        ]
    )

    creative_df["Creative Segment"] = np.where(
        creative_df["Creative Performance Score"]
        >= creative_df["Creative Performance Score"].median(),
        "Strong Creative",
        "Needs Improvement"
    )

    creative_df["AI Recommendation"] = np.where(
        creative_df["Creative Segment"]
        == "Strong Creative",
        "Scale similar creative concepts and test variations.",
        "Improve hook, CTA and visual engagement."
    )

    st.dataframe(
        creative_df,
        use_container_width=True
    )

    st.subheader("Creative Performance by Type")

    creative_summary = (
        creative_df
        .groupby("Creative Type")[
            "Creative Performance Score"
        ]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    st.bar_chart(
        creative_summary
    )

    st.info(
        "Creative analysis uses synthetic text and image-feature "
        "scores for demonstration. Actual image-vision analysis "
        "can be integrated in a production version."
    )

# =========================================================
# TAB 6 - BUDGET OPTIMIZATION
# =========================================================

with tabs[5]:

    st.header("💰 AI Budget Optimization")

    total_budget = st.number_input(
        "Total Available Budget",
        min_value=1000,
        value=30000,
        step=1000
    )

    budget_df = summary[
        ["Campaign", "Cost", "Revenue", "ROAS"]
    ].copy()

    budget_df["ROAS Weight"] = (
        budget_df["ROAS"] /
        budget_df["ROAS"].sum()
    )

    budget_df["Recommended Budget"] = (
        budget_df["ROAS Weight"]
        * total_budget
    )

    budget_df["Budget Change"] = (
        budget_df["Recommended Budget"]
        - budget_df["Cost"]
    )

    budget_df["Expected Impact"] = np.where(
        budget_df["Budget Change"] > 0,
        "Potential opportunity for additional scale",
        "Consider efficiency improvements before scaling"
    )

    budget_df["Uncertainty"] = np.where(
        budget_df["ROAS"] > budget_df["ROAS"].median(),
        "Medium",
        "High"
    )

    st.dataframe(
        budget_df.style.format({
            "Cost": "₹{:,.0f}",
            "Revenue": "₹{:,.0f}",
            "ROAS": "{:.2f}x",
            "Recommended Budget": "₹{:,.0f}",
            "Budget Change": "₹{:,.0f}"
        }),
        use_container_width=True
    )

    st.subheader("Recommended Budget Allocation")

    fig, ax = plt.subplots()

    ax.bar(
        budget_df["Campaign"],
        budget_df["Recommended Budget"]
    )

    ax.set_ylabel("Recommended Budget")
    ax.set_title("ROAS-Based Budget Allocation")

    st.pyplot(fig)

    st.warning(
        "Budget recommendations are directional estimates. "
        "They do not guarantee conversions or revenue."
    )

# =========================================================
# TAB 7 - AI RECOMMENDATIONS
# =========================================================

with tabs[6]:

    st.header("💡 AI Campaign Recommendations")

    median_roas = summary["ROAS"].median()
    median_ctr = summary["CTR"].median()
    median_cpa = summary["CPA"].median()

    for _, row in summary.iterrows():

        campaign = row["Campaign"]

        if (
            row["ROAS"] >= median_roas
            and row["CTR"] >= median_ctr
            and row["CPA"] <= median_cpa
        ):

            status = "🟢 Performing Well"

            recommendation = (
                "Maintain the campaign strategy and "
                "test controlled budget scaling."
            )

        else:

            status = "🟠 Needs Improvement"

            reasons = []

            if row["ROAS"] < median_roas:
                reasons.append("Low ROAS")

            if row["CTR"] < median_ctr:
                reasons.append("Low CTR")

            if row["CPA"] > median_cpa:
                reasons.append("High CPA")

            recommendation = (
                "Possible reasons: "
                + ", ".join(reasons)
                + ". Test audience, creative and landing-page improvements."
            )

        st.subheader(
            f"{campaign} — {status}"
        )

        st.write(
            recommendation
        )

        st.write(
            "Suggested strategy: review audience targeting, "
            "creative messaging, bidding and budget allocation "
            "before making major changes."
        )

    st.info(
        "Responsible AI: These recommendations are decision-support "
        "suggestions and do not guarantee conversions, revenue or ROI."
    )

# =========================================================
# TAB 8 - REPORTS
# =========================================================

with tabs[7]:

    st.header("📄 Automated Campaign Reporting")

    report_text = f"""
AI MARKETING OPTIMIZATION SYSTEM
=================================

CAMPAIGN PERFORMANCE REPORT

Total Campaigns: {len(summary)}
Total Spend: ₹{total_cost:,.2f}
Total Revenue: ₹{total_revenue:,.2f}
Total Clicks: {total_clicks:,.0f}
Total Conversions: {total_conversions:,.0f}
Overall ROAS: {overall_roas:.2f}x

Best Campaign:
{best_campaign}

Underperforming Campaigns:
{", ".join(underperforming) if underperforming else "None"}

Campaign Summary
----------------

{summary.to_string(index=False)}

Responsible AI Notice
---------------------

Recommendations are decision-support suggestions.
They do not guarantee conversions, revenue or ROI.

The dataset used in this prototype is synthetic.
Production deployment should use validated real campaign data.
"""

    st.download_button(
        label="⬇️ Download Performance Report",
        data=report_text,
        file_name="AI_Marketing_Performance_Report.txt",
        mime="text/plain"
    )

    csv_data = summary.to_csv(
        index=False
    )

    st.download_button(
        label="⬇️ Download Campaign CSV",
        data=csv_data,
        file_name="Campaign_Performance_Report.csv",
        mime="text/csv"
    )

    st.subheader("Final Campaign Summary")

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.success(
        "Automated reporting module is ready."
    )

# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI Marketing Optimization System | "
    "Prototype for campaign analytics and decision support | "
    "Synthetic data used for demonstration"
)
```
