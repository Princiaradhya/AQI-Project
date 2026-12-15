import calendar
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AQI Trends", page_icon="📈", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv("data/cities_clean.csv", parse_dates=["Date"])


df = load_data()
cities = sorted(df["City"].unique())

st.title("📈 Why does AQI rise? Seasonal trends")
default_city = cities.index("Delhi") if "Delhi" in cities else 0
city = st.selectbox("City", cities, index=default_city)
city_df = df[df["City"] == city].copy()
city_df["Year"] = city_df["Date"].dt.year
city_df["Month"] = city_df["Date"].dt.month

st.subheader(f"Average AQI by month: {city}")
monthly = city_df.groupby("Month", as_index=False)["AQI"].mean()
monthly["Month name"] = monthly["Month"].apply(lambda m: calendar.month_abbr[m])
st.plotly_chart(px.bar(monthly, x="Month name", y="AQI"))

st.subheader("Heatmap: average AQI by year and month")
pivot = city_df.pivot_table(index="Year", columns="Month", values="AQI", aggfunc="mean")
pivot.columns = [calendar.month_abbr[m] for m in pivot.columns]
st.plotly_chart(
    px.imshow(pivot, aspect="auto", color_continuous_scale="YlOrRd",
              labels=dict(color="AQI"))
)

st.subheader("AQI around Diwali (7 days before and after)")
diwali = {
    2015: "2015-11-11",
    2016: "2016-10-30",
    2017: "2017-10-19",
    2018: "2018-11-07",
    2019: "2019-10-27",
}
frames = []
for year, d in diwali.items():
    d = pd.Timestamp(d)
    w = city_df[(city_df["Date"] >= d - pd.Timedelta(days=7)) & (city_df["Date"] <= d + pd.Timedelta(days=7))].copy()
    w["Days from Diwali"] = (w["Date"] - d).dt.days
    w["Diwali year"] = str(year)
    frames.append(w)
around = pd.concat(frames)

if around.empty:
    st.info("No data around Diwali for this city.")
else:
    fig = px.line(around, x="Days from Diwali", y="AQI", color="Diwali year",
                  color_discrete_sequence=px.colors.qualitative.Bold)
    fig.add_vline(x=0, line_dash="dash")
    st.plotly_chart(fig)
    st.caption("The dashed line is Diwali day. Winter weather, stubble burning and firecrackers all overlap in this period.")
    
