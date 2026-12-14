import pandas as pd

df = pd.read_csv("data/city_day.csv", parse_dates=["Date"])
df = df.sort_values(["City", "Date"])

# Rows without AQI are not useful
df = df.dropna(subset=["AQI"])

# Fill missing pollutant values city by city (never mix data of two cities)
cols = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]
df[cols] = df.groupby("City")[cols].transform(
    lambda s: s.interpolate(method="linear", limit_direction="both")
)

df.to_csv("data/cities_clean.csv", index=False)
print("Saved data/cities_clean.csv", df.shape)
print("Cities:", df["City"].nunique())