import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="AQI Dashboard", page_icon="🌫️", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data/delhi_clean.csv", parse_dates=["Date"])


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

st.title("🌫️ AQI Dashboard: Delhi")
st.caption("Data: CPCB via Kaggle (2015 to 2020)")

# Sidebar
st.sidebar.header("Choose")
min_d, max_d = df["Date"].min().date(), df["Date"].max().date()
date = st.sidebar.date_input("Date", value=max_d, min_value=min_d, max_value=max_d)
group = st.sidebar.selectbox(
    "Who are you?",
    ["Children", "Senior citizens", "Asthma / lung patients", "Athletes / outdoor workers"],
)

row = df[df["Date"].dt.date == date]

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
                <div style="font-size:18px;">AQI on {date}</div>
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
        c.metric(p, f"{row[p]:.1f}")

st.subheader("AQI over time")
fig = px.line(df, x="Date", y="AQI")
st.plotly_chart(fig, use_container_width=True)