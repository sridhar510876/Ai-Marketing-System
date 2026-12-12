import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Marketing System",
    page_icon="📊",
    layout="wide"
)

st.title("🚀 AI Marketing Optimization System")
st.write("Campaign Performance Dashboard")

# Demo campaign data
data = {
    "Campaign": [
        "Google Ads",
        "Facebook Ads",
        "Instagram Ads"
    ],
    "Impressions": [85000, 72000, 91000],
    "Clicks": [5200, 4100, 5800],
    "Cost": [12000, 10000, 13500],
    "Conversions": [420, 350, 510],
    "Revenue": [42000, 31500, 53550]
}

df = pd.DataFrame(data)

# Calculate ROAS
df["ROAS"] = df["Revenue"] / df["Cost"]

# Dashboard metrics
total_clicks = df["Clicks"].sum()
total_conversions = df["Conversions"].sum()
total_revenue = df["Revenue"].sum()
total_cost = df["Cost"].sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Campaigns", len(df))
col2.metric("Total Clicks", f"{total_clicks:,}")
col3.metric("Conversions", f"{total_conversions:,}")
col4.metric("Revenue", f"₹{total_revenue:,.0f}")

st.divider()

st.subheader("📊 Campaign Performance")

st.dataframe(
    df,
    use_container_width=True
)

st.subheader("📈 ROAS Comparison")

st.bar_chart(
    df.set_index("Campaign")["ROAS"]
)

# Best campaign
best_campaign = df.loc[df["ROAS"].idxmax(), "Campaign"]
best_roas = df["ROAS"].max()

st.success(
    f"🏆 Best Performing Campaign: {best_campaign} "
    f"(ROAS: {best_roas:.2f})"
)

st.subheader("🤖 AI Recommendation")

st.info(
    f"Based on the current demo data, {best_campaign} "
    "has the highest ROAS. Consider testing a higher budget "
    "for this campaign while monitoring performance."
)

st.subheader("💰 Budget Summary")

st.write(f"Total Ad Spend: ₹{total_cost:,.0f}")
st.write(f"Total Revenue: ₹{total_revenue:,.0f}")

st.success("AI Marketing Dashboard Loaded Successfully! 🎉")
