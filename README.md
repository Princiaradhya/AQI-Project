# AQI Project

A machine learning project to predict the Air Quality Index (AQI) in Indian cities.
It is being built version by version, growing into a multilingual
(English / Hindi / Hinglish) AQI website with forecasts and health advice.

## Dataset
Air Quality Data in India (2015-2020) from Kaggle, originally published by CPCB
(Central Pollution Control Board, Government of India).
Download it separately and place `city_day.csv` in the `data/` folder.

## Project Structure
- `notebooks/aqi_v1.ipynb`: v1 analysis and models (Delhi)
- `prepare_data.py`: cleans the data for all cities
- `train_model.py`: trains the next-day AQI forecast model
- `app.py`: Streamlit dashboard
- `pages/1_Trends.py`: seasonal trends page
- `requirements.txt`: Python libraries needed

## v1: Delhi AQI Prediction
- City: Delhi (daily data, 2015 to mid-2020)
- Cleaning: removed rows with no AQI value, filled missing pollutant values by interpolation
- Models: Linear Regression and Random Forest
- Split: first 80% of dates for training, last 20% for testing (no shuffling, since this is time series data)
- PM2.5 and PM10 were the most important features.

Note: AQI is calculated from pollutant concentrations, so predicting same-day AQI
from same-day pollutants is relatively easy. The harder task, forecasting future
AQI, is done in v3.

## v2: Streamlit Dashboard
- Select a date and see the AQI with its CPCB category and colour
- Health advice for children, senior citizens, asthma patients and athletes
- Pollutant values and AQI trend graph
- Supports 26 cities, with a city comparison tab and a most-polluted-cities ranking

## v3: Next-Day AQI Forecast
- Predicts tomorrow's AQI using lag features (today's and previous days' AQI,
  7-day average, PM2.5, PM10, month)
- Compared against a simple baseline (tomorrow = today)
- Dashboard shows predicted vs actual AQI and an alert if the forecast is high

| Model | RMSE | MAE | R2 |
|---|---|---|---|
| Baseline (today = tomorrow) | 47.93 | 21.73 | 0.796 |
| Random Forest | 42.89 | 19.75 | 0.837 |

Test period: July 2019 to July 2020 (includes the COVID lockdown, when AQI
dropped suddenly, which no model could predict from past data).

## v4 (in progress): Trends
- Trends page: average AQI by month, year-month heatmap, and AQI around Diwali
- Planned: explain why the model predicted a certain AQI (SHAP)

## How to Run
1. Download `city_day.csv` from Kaggle and place it in `data/`
2. `pip install -r requirements.txt`
3. `python prepare_data.py`
4. `python train_model.py`
5. `python -m streamlit run app.py`

## Limitations
- Today's AQI is by far the most important feature, so the forecast improves
  only modestly over the baseline.
- The dataset ends in July 2020, so forecasts are shown for past dates only.
  Live forecasts are planned for v5.
- Health advice is general guidance, not medical advice.

## What I Learned
- Loading, cleaning and exploring data with Pandas
- Handling missing values in time series data
- Why time series data is split by date instead of randomly
- Creating lag features and comparing a model against a baseline
- Comparing models using RMSE, MAE and R2
- Building an interactive dashboard with Streamlit
- Using Git and GitHub to document the project

## Roadmap
- [x] v1: Basic AQI prediction model (Delhi)
- [x] v2: Streamlit dashboard with health advice and multiple cities
- [x] v3: Next-day AQI forecast and alert
- [ ] v4: Trends and explainability (SHAP)
- [ ] v5: Live API data, multilingual interface and deployment
