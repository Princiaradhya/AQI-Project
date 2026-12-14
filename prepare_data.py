import pandas as pd

df = pd.read_csv("data/city_day.csv")

delhi = df[df["City"] == "Delhi"].copy()
delhi["Date"] = pd.to_datetime(delhi["Date"])
delhi = delhi.sort_values("Date")

# Rows without AQI are not useful
delhi = delhi.dropna(subset=["AQI"])

# Fill missing pollutant values from neighbouring days
cols = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "CO", "SO2", "O3"]
delhi[cols] = delhi[cols].interpolate(method="linear", limit_direction="both")

delhi.to_csv("data/delhi_clean.csv", index=False)
print("Saved data/delhi_clean.csv", delhi.shape)
print(delhi[cols + ["AQI"]].isnull().sum())