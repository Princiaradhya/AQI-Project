import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

st.set_page_config(page_title="Why this forecast?", page_icon="🔍", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data/cities_clean.csv", parse_dates=["Date"])


@st.cache_resource
def load_model():
    bundle = joblib.load("models/rf_nextday.joblib")
    model = bundle["model"]
    return model, bundle["features"], shap.TreeExplainer(model)


def build_features(city_df):
    g = city_df[["Date", "AQI", "PM2.5", "PM10"]].set_index("Date").asfreq("D")
    g[["AQI", "PM2.5", "PM10"]] = g[["AQI", "PM2.5", "PM10"]].interpolate(limit=3)
    g["AQI_lag1"] = g["AQI"].shift(1)
    g["AQI_lag2"] = g["AQI"].shift(2)
    g["AQI_roll7"] = g["AQI"].rolling(7).mean()
    g["Month"] = g.index.month
    return g


df = load_data()
model, features, explainer = load_model()
cities = sorted(df["City"].unique())

st.title("🔍 Why did the model forecast this AQI?")
st.caption("SHAP shows how much each feature pushed tomorrow's forecast up or down, compared with the average forecast.")

default_city = cities.index("Delhi") if "Delhi" in cities else 0
city = st.selectbox("City", cities, index=default_city)

feat = build_features(df[df["City"] == city]).dropna(subset=features)
if feat.empty:
    st.warning("Not enough data for this city.")
    st.stop()

date = st.date_input(
    "Date",
    value=feat.index.max().date(),
    min_value=feat.index.min().date(),
    max_value=feat.index.max().date(),
)
ts = pd.Timestamp(date)
if ts not in feat.index:
    st.warning("No usable data for this date. Pick another date.")
    st.stop()

x = feat.loc[[ts], features]
pred = float(model.predict(x)[0])
base = float(np.ravel(explainer.expected_value)[0])
shap_vals = np.ravel(explainer.shap_values(x))

c1, c2 = st.columns(2)
c1.metric("Predicted AQI for next day", f"{pred:.0f}")
c2.metric("Average forecast (baseline)", f"{base:.0f}")

contrib = pd.DataFrame({
    "Feature": features,
    "Value today": x.iloc[0].round(1).values,
    "Effect on forecast": shap_vals.round(1),
}).sort_values("Effect on forecast", key=abs, ascending=True)
contrib["Direction"] = np.where(contrib["Effect on forecast"] >= 0, "Pushes AQI up", "Pushes AQI down")

fig = px.bar(
    contrib, x="Effect on forecast", y="Feature", orientation="h",
    color="Direction",
    color_discrete_map={"Pushes AQI up": "#e53935", "Pushes AQI down": "#009966"},
)
fig.update_yaxes(categoryorder="array", categoryarray=contrib["Feature"].tolist())
st.plotly_chart(fig)

top = contrib.iloc[-1]
st.info(
    f"The biggest factor was **{top['Feature']}** (value {top['Value today']}), "
    f"which pushed the forecast {'up' if top['Effect on forecast'] >= 0 else 'down'} "
    f"by about {abs(top['Effect on forecast']):.0f} AQI points."
)
st.dataframe(contrib.sort_values("Effect on forecast", key=abs, ascending=False), hide_index=True)
