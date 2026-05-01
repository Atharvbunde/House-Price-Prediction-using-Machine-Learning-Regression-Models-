import streamlit as st
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="House Price AI", layout="wide")

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("models/model.pkl")
le = joblib.load("models/location_encoder.pkl")

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    "<h1 style='text-align: center;'>🏠 Smart House Price Prediction System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>AI-powered pricing, insights & affordability analysis</p>",
    unsafe_allow_html=True
)
st.divider()

# -----------------------------
# SIDEBAR INPUT
# -----------------------------
st.sidebar.header("Property Details")

area = st.sidebar.slider("Area (sq ft)", 500, 3000, 1200)
bedrooms = st.sidebar.slider("Bedrooms", 1, 5, 2)
bathrooms = st.sidebar.slider("Bathrooms", 1, 4, 2)
age = st.sidebar.slider("Age", 0, 30, 5)
location = st.sidebar.selectbox("Location", le.classes_)

location_encoded = le.transform([location])[0]
input_data = np.array([[area, bedrooms, bathrooms, age, location_encoded]])

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Prediction",
    "💸 Affordability",
    "📈 Insights",
    "⚙ Simulator"
])

# -----------------------------
# TAB 1: PREDICTION
# -----------------------------
with tab1:
    price = model.predict(input_data)[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Estimated Price", f"₹ {price:,.0f}")
    col2.metric("Price / Sq Ft", f"₹ {price/area:.0f}")
    col3.metric("Location", location)

    st.divider()

    st.subheader("Property Profile (Normalized Comparison)")

    # -----------------------------
# MEANINGFUL VISUALS
# -----------------------------
st.subheader("📊 Price Breakdown")

area_contrib = area * 300
bedroom_contrib = bedrooms * 50000
bathroom_contrib = bathrooms * 30000
age_contrib = -age * 2000

df_breakdown = pd.DataFrame({
    "Component": ["Area", "Bedrooms", "Bathrooms", "Age Impact"],
    "Contribution": [area_contrib, bedroom_contrib, bathroom_contrib, age_contrib]
})

fig = px.bar(
    df_breakdown,
    x="Component",
    y="Contribution",
    color="Component",
    title="Estimated Price Contribution"
)

st.plotly_chart(fig, use_container_width=True)


# -----------------------------
# AREA VS PRICE TREND
# -----------------------------
st.subheader("📈 Market Trend: Area vs Price")

areas = np.linspace(500, 3000, 50)

prices = [
    model.predict([[a, bedrooms, bathrooms, age, location_encoded]])[0]
    for a in areas
]

df_trend = pd.DataFrame({
    "Area": areas,
    "Predicted Price": prices
})

fig2 = px.line(
    df_trend,
    x="Area",
    y="Predicted Price",
    title="Price Trend Based on Area"
)

st.plotly_chart(fig2, use_container_width=True)


# -----------------------------
# PROPERTY VS AVERAGE
# -----------------------------
st.subheader("🏠 Property vs Market Average")

avg_price = np.mean(prices)

df_compare = pd.DataFrame({
    "Type": ["Your Property", "Market Average"],
    "Price": [price, avg_price]
})

fig3 = px.bar(
    df_compare,
    x="Type",
    y="Price",
    color="Type",
    title="Your Property vs Market Average"
)

st.plotly_chart(fig3, use_container_width=True)

# -----------------------------
# TAB 2: EMI CALCULATOR
# -----------------------------
with tab2:
    st.subheader("Loan & EMI Calculator")

    col1, col2, col3 = st.columns(3)

    down_payment = col1.slider("Down Payment (%)", 10, 50, 20)
    interest = col2.slider("Interest Rate (%)", 5.0, 12.0, 8.5)
    years = col3.slider("Loan Tenure (Years)", 5, 30, 20)

    loan_amount = price * (1 - down_payment/100)
    monthly_rate = interest / 12 / 100
    months = years * 12

    emi = (loan_amount * monthly_rate * (1 + monthly_rate)**months) / ((1 + monthly_rate)**months - 1)

    st.metric("Estimated EMI", f"₹ {emi:,.0f}")

    # Pie chart
    labels = ["Principal", "Interest"]
    values = [loan_amount, (emi * months - loan_amount)]

    fig = px.pie(values=values, names=labels, title="Loan Breakdown")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# TAB 3: INSIGHTS
# -----------------------------
with tab3:
    st.subheader("Feature Importance")

    df = pd.read_csv("models/feature_importance.csv")

    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        title="Feature Importance"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info("""
    Insights:
    - Area and location heavily influence pricing  
    - Older properties reduce value  
    - Bedrooms & bathrooms moderately impact price  
    """)

# -----------------------------
# TAB 4: SIMULATOR
# -----------------------------
with tab4:
    st.subheader("Compare Two Properties")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Property A")
        a_area = st.slider("Area A", 500, 3000, 1000)
        a_bed = st.slider("Bedrooms A", 1, 5, 2)

    with col2:
        st.markdown("### Property B")
        b_area = st.slider("Area B", 500, 3000, 1500)
        b_bed = st.slider("Bedrooms B", 1, 5, 3)

    price_a = model.predict([[a_area, a_bed, 2, 5, location_encoded]])[0]
    price_b = model.predict([[b_area, b_bed, 2, 5, location_encoded]])[0]

    df_compare = pd.DataFrame({
        "Property": ["A", "B"],
        "Price": [price_a, price_b]
    })

    fig = px.bar(
        df_compare,
        x="Property",
        y="Price",
        color="Property",
        title="Price Comparison"
    )

    st.plotly_chart(fig, use_container_width=True)