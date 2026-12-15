import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

MODEL_PATH = "models/rf_nextday.joblib"
FEATURES = ["AQI", "AQI_lag1", "AQI_lag2", "AQI_roll7", "PM2.5", "PM10", "Month"]


def _add_features(g):
    g = g.set_index("Date").asfreq("D")
    g["City"] = g["City"].ffill().bfill()
    g[["AQI", "PM2.5", "PM10"]] = g[["AQI", "PM2.5", "PM10"]].interpolate(limit=3)
    g["AQI_lag1"] = g["AQI"].shift(1)
    g["AQI_lag2"] = g["AQI"].shift(2)
    g["AQI_roll7"] = g["AQI"].rolling(7).mean()
    g["Month"] = g.index.month
    g["Target"] = g["AQI"].shift(-1)
    return g.reset_index()


def _train():
    df = pd.read_csv("data/cities_clean.csv", parse_dates=["Date"])
    data = df.groupby("City", group_keys=False)[["Date", "City", "AQI", "PM2.5", "PM10"]].apply(_add_features)
    data = data.dropna(subset=FEATURES + ["Target"])
    train = data[data["Date"] < pd.Timestamp("2019-07-01")]
    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train["Target"])
    return model


def get_model():
    """Load the saved model, or train it if it does not exist (e.g. on Streamlit Cloud)."""
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        return bundle["model"], bundle["features"]
    model = _train()
    try:
        os.makedirs("models", exist_ok=True)
        joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    except OSError:
        pass
    return model, FEATURES