import joblib
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="AQI Dashboard", page_icon="🌫️", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data/cities_clean.csv", parse_dates=["Date"])


@st.cache_resource
def load_model():
    bundle = joblib.load("models/rf_nextday.joblib")
    return bundle["model"], bundle["features"]


def build_features(city_df):
    # same steps as train_model.py
    g = city_df[["Date", "AQI", "PM2.5", "PM10"]].set_index("Date").asfreq("D")
    g[["AQI", "PM2.5", "PM10"]] = g[["AQI", "PM2.5", "PM10"]].interpolate(limit=3)
    g["AQI_lag1"] = g["AQI"].shift(1)
    g["AQI_lag2"] = g["AQI"].shift(2)
    g["AQI_roll7"] = g["AQI"].rolling(7).mean()
    g["Month"] = g.index.month
    return g


def get_category(aqi):
    if aqi <= 50:
        return "Good", "#009966"
    elif aqi <= 100:
        return "Satisfactory", "#55a84f"
    elif aqi <= 200:
        return "Moderate", "#f5c518"
    elif aqi <= 300:
        return "Poor", "#ff7e00"
    elif aqi <= 400:
        return "Very Poor", "#e53935"
    return "Severe", "#7e0023"


def get_advice(aqi, group):
    level = 0 if aqi <= 100 else 1 if aqi <= 200 else 2
    advice = {
        "Children": [
            "Air is fine. Normal outdoor play is okay.",
            "Limit long, heavy outdoor play. Take breaks.",
            "Keep children indoors. Avoid outdoor sports and wear a mask if you must go out.",
        ],
        "Senior citizens": [
            "Air is fine. Normal walks are okay.",
            "Prefer short walks and avoid busy roads.",
            "Stay indoors, keep windows closed and avoid morning and evening walks.",
        ],
        "Asthma / lung patients": [
            "Air is fine, but keep your inhaler handy.",
            "Reduce outdoor time and keep your medicines with you.",
            "Stay indoors, avoid exertion and follow your doctor's advice.",
        ],
        "Athletes / outdoor workers": [
            "Good for outdoor exercise.",
            "Reduce intense outdoor exercise. Prefer indoor workouts.",
            "Avoid outdoor exercise. Use a well-fitted N95 mask if outdoors is unavoidable.",
        ],
    }
    return advice[group][level]


df = load_data()
model, model_features = load_model()
cities = sorted(df["City"].unique())

st.title("🌫️ AQI Dashboard: India")
st.caption("Data: CPCB via Kaggle (2015 to 2020). Health advice is general guidance, not medical advice.")

# Sidebar
st.sidebar.header("Choose")
default_city = cities.index("Delhi") if "Delhi" in cities else 0
city = st.sidebar.selectbox("City", cities, index=default_city)
group = st.sidebar.selectbox(
    "Who are you?",
    ["Children", "Senior citizens", "Asthma / lung patients", "Athletes / outdoor workers"],
)

city_df = df[df["City"] == city]
min_d, max_d = city_df["Date"].min().date(), city_df["Date"].max().date()
date = st.sidebar.date_input("Date", value=max_d, min_value=min_d, max_value=max_d)

tab1, tab2, tab3 = st.tabs(["📍 City view", "⚖️ Compare cities", "🏭 Most polluted"])

# ---------- Tab 1: single city ----------
with tab1:
    row = city_df[city_df["Date"].dt.date == date]

    if row.empty:
        st.warning("No data for this date. Please pick another date.")
    else:
        row = row.iloc[0]
        aqi = float(row["AQI"])
        label, color = get_category(aqi)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(
                f"""
                <div style="background-color:{color}; padding:24px; border-radius:12px; text-align:center; color:white;">
                    <div style="font-size:18px;">{city}: AQI on {date}</div>
                    <div style="font-size:64px; font-weight:bold;">{aqi:.0f}</div>
                    <div style="font-size:24px;">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.subheader(f"Advice for: {group}")
            st.info(get_advice(aqi, group))

        st.subheader("Pollutants on this day")
        pols = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]
        cols = st.columns(len(pols))
        for c, p in zip(cols, pols):
            value = row[p]
            c.metric(p, "N/A" if pd.isna(value) else f"{value:.1f}")

        # ---------- Forecast for the next day ----------
        st.subheader("🔮 Tomorrow's forecast")
        feat = build_features(city_df)
        ts = pd.Timestamp(date)
        forecast = None
        if ts in feat.index:
            x = feat.loc[[ts], model_features]
            if not x.isna().values.any():
                forecast = float(model.predict(x)[0])

        if forecast is None:
            st.info("Not enough recent data to forecast for this date. Try another date.")
        else:
            f_label, f_color = get_category(forecast)
            tomorrow = ts + pd.Timedelta(days=1)
            actual = city_df[city_df["Date"] == tomorrow]

            f1, f2 = st.columns(2)
            f1.metric(f"Predicted AQI ({f_label})", f"{forecast:.0f}")
            if actual.empty:
                f2.metric("Actual AQI", "N/A")
            else:
                f2.metric("Actual AQI", f"{float(actual.iloc[0]['AQI']):.0f}")

            if forecast >= 300:
                st.error("🚨 ALERT: Very Poor or Severe air quality expected tomorrow. Avoid outdoor activity.")
            elif forecast >= 200:
                st.warning("⚠️ Poor air quality expected tomorrow. Take precautions.")
            else:
                st.success("✅ No severe pollution expected tomorrow.")
            st.caption("Model: Random Forest trained on past data. Forecasts can be off, especially around sudden events.")

    st.subheader(f"AQI over time: {city}")
    st.plotly_chart(px.line(city_df, x="Date", y="AQI"))

# ---------- Tab 2: compare cities ----------
with tab2:
    st.subheader("Compare cities (monthly average AQI)")
    chosen = st.multiselect("Pick cities", cities, default=[c for c in ["Delhi", "Mumbai", "Chennai"] if c in cities])
    if chosen:
        comp = df[df["City"].isin(chosen)].copy()
        comp["Month"] = comp["Date"].dt.to_period("M").dt.to_timestamp()
        monthly = comp.groupby(["City", "Month"], as_index=False)["AQI"].mean()
        st.plotly_chart(
            px.line(monthly, x="Month", y="AQI", color="City",
                    color_discrete_sequence=px.colors.qualitative.Bold)
        )
    else:
        st.info("Select at least one city.")

# ---------- Tab 3: most polluted ----------
with tab3:
    st.subheader("Average AQI by city (2015 to 2020)")
    avg = df.groupby("City", as_index=False)["AQI"].mean().sort_values("AQI", ascending=False)
    top_n = st.slider("How many cities?", 5, len(avg), 10)
    st.plotly_chart(px.bar(avg.head(top_n), x="City", y="AQI"))