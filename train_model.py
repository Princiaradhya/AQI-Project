import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("data/cities_clean.csv", parse_dates=["Date"])


def add_features(g):
    # make every city a continuous daily series (small gaps filled)
    g = g.set_index("Date").asfreq("D")
    g["City"] = g["City"].ffill().bfill()
    g[["AQI", "PM2.5", "PM10"]] = g[["AQI", "PM2.5", "PM10"]].interpolate(limit=3)

    g["AQI_lag1"] = g["AQI"].shift(1)
    g["AQI_lag2"] = g["AQI"].shift(2)
    g["AQI_roll7"] = g["AQI"].rolling(7).mean()
    g["Month"] = g.index.month
    g["Target"] = g["AQI"].shift(-1)  # tomorrow's AQI
    return g.reset_index()


data = df.groupby("City", group_keys=False)[["Date", "City", "AQI", "PM2.5", "PM10"]].apply(add_features)

features = ["AQI", "AQI_lag1", "AQI_lag2", "AQI_roll7", "PM2.5", "PM10", "Month"]
data = data.dropna(subset=features + ["Target"])

# Time-based split: train on the past, test on the last year
cutoff = pd.Timestamp("2019-07-01")
train = data[data["Date"] < cutoff]
test = data[data["Date"] >= cutoff]
print("Train rows:", len(train), "| Test rows:", len(test))

X_train, y_train = train[features], train["Target"]
X_test, y_test = test[features], test["Target"]

# Baseline: tomorrow's AQI = today's AQI
base_pred = test["AQI"]

# Random Forest
rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)


def report(name, pred):
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    print(f"{name:<22} RMSE: {rmse:7.2f} | MAE: {mae:7.2f} | R2: {r2:.3f}")


print()
report("Baseline (today=tomorrow)", base_pred)
report("Random Forest", rf_pred)

# Which features matter most
imp = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature importance:")
print(imp.round(3))

# Save the model for the dashboard
os.makedirs("models", exist_ok=True)
joblib.dump({"model": rf, "features": features}, "models/rf_nextday.joblib")
print("\nSaved models/rf_nextday.joblib")