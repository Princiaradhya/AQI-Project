# AQI Project

A machine learning project to predict the Air Quality Index (AQI) in Indian cities.
It is being built version by version, growing into a multilingual
(English / Hindi / Hinglish) AQI website with forecasts and health advice.

## Dataset
Air Quality Data in India (2015-2020) from Kaggle, originally published by CPCB
(Central Pollution Control Board, Government of India).
Download it separately and place `city_day.csv` in the `data/` folder.

## v1: Delhi AQI Prediction
- **City:** Delhi (daily data, 2015 to mid-2020)
- **Cleaning:** removed rows with no AQI value and filled missing pollutant
  values using linear interpolation
- **Features:** PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3
- **Models:** Linear Regression and Random Forest
- **Split:** first 80% of dates for training, last 20% for testing (no shuffling,
  since this is time series data)

## Results
| Model | RMSE | R2 |
|---|---|---|
| Linear Regression | (add your value) | (add your value) |
| Random Forest | (add your value) | (add your value) |

PM2.5 and PM10 were the most important features in the Random Forest model.

Note: AQI is calculated from pollutant concentrations, so predicting same-day AQI
from same-day pollutants is relatively easy. The harder task, forecasting future
AQI, comes in v3.

## What I Learned
- Loading, cleaning and exploring data with Pandas
- Handling missing values in time series data
- Why time series data is split by date instead of randomly
- Comparing models using RMSE and R2
- Using feature importance to see which pollutant matters most
- Using Git and GitHub to document the project

## Roadmap
- [x] v1: Basic AQI prediction model (Delhi)
- [ ] v2: Streamlit dashboard with health advice
- [ ] v3: AQI forecasting and alerts
- [ ] v4: Explainability (SHAP) and trend analysis
- [ ] v5: Live API data, multilingual interface and deployment
- [ ] ## v2: Streamlit Dashboard
- Select a date and see the AQI with its CPCB category and colour
- Health advice for children, senior citizens, asthma patients and athletes
- Pollutant values and AQI trend graph

### How to run
1. Download `city_day.csv` from Kaggle and place it in `data/`
2. `pip install -r requirements.txt`
3. `python prepare_data.py`
4. `python -m streamlit run app.py`
Note: the health advice is general guidance, not medical advice.****
Supports 26 cities with comparison and ranking tabs."
