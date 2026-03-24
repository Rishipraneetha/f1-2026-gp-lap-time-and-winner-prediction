# 🏎️ F1 2026 GP Lap Time & Winner Prediction using Machine Learning

## 📌 Overview

This project uses Machine Learning to analyze Formula 1 race data and predict lap times as well as estimate the likely winner of the upcoming 2026 Grand Prix. It leverages telemetry and lap-level data to uncover performance patterns and driver trends.

---

## 🚀 Features

* 📊 Lap time prediction using ML models
* 🏁 Estimated race winner based on predicted performance
* ⚡ Telemetry-based analysis (speed, compound, etc.)
* 📉 Data preprocessing and feature engineering
* 📈 Visualization of driver performance

---

## 🛠️ Tech Stack

* Python
* FastF1
* Pandas
* Scikit-learn
* Matplotlib
* Google Colab

---

## ⚙️ How It Works

### 1. Data Collection

Race data is fetched using FastF1:

* Lap times
* Driver information
* Tire compounds
* Speed data

### 2. Data Preprocessing

* Handle missing values
* Convert lap times to seconds
* Encode categorical features (Driver, Compound)

### 3. Model Training

* Train a regression model to predict lap times
* Algorithm used: Random Forest Regressor

### 4. Prediction

* Predict lap times for each driver
* Aggregate predictions to estimate race performance

### 5. Winner Estimation

* Driver with lowest average predicted lap time is considered the likely winner

---

## 📂 Project Structure

```
├── f1_2026_prediction.ipynb
├── cache/                # Cached FastF1 data
├── images/               # Plots and visualizations
└── README.md
```

---

## 📊 Example Code

```python
import fastf1 as ff1
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Enable cache
ff1.Cache.enable_cache('cache')

# Load session
session = ff1.get_session(2024, 'Monaco', 'R')
session.load()

# Prepare data
laps = session.laps
df = laps[['Driver', 'LapTime', 'Compound', 'SpeedST']].dropna()
df['LapTime'] = df['LapTime'].dt.total_seconds()

# Save original
df_original = df.copy()

# Encode
df_encoded = pd.get_dummies(df, columns=['Driver', 'Compound'])

X = df_encoded.drop('LapTime', axis=1)
y = df_encoded['LapTime']

# Train model
model = RandomForestRegressor()
model.fit(X, y)

# Predict
df_original['PredictedLap'] = model.predict(X)

# Winner prediction
winner = df_original.groupby('Driver')['PredictedLap'].mean().idxmin()

print("Predicted Winner:", winner)
```

---

## 🧠 Key Learnings

* Working with real-world sports data
* Feature engineering for ML models
* Data visualization and analysis
* Predictive modeling using Scikit-learn

---

## ⚠️ Limitations

* Predictions are based on historical data only
* Real race outcomes depend on unpredictable factors:

  * Weather conditions
  * Pit strategies
  * Mechanical failures

---

## 📈 Future Improvements

* Add more features (sector times, weather data)
* Use advanced models (XGBoost, Neural Networks)
* Build interactive dashboard (Streamlit)
* Analyze multiple races for better accuracy

---

## 🎯 Use Cases

* Data science portfolio project
* Sports analytics exploration
* Machine learning practice

---

## ⭐ Acknowledgements

* FastF1 for providing F1 data access
* Official Formula 1 data sources

---

## 📬 Contact

If you like this project, consider giving it a ⭐ on GitHub!
