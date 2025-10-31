# -*- coding: utf-8 -*-
"""
Accident Severity Prediction Model
Author: Derick Mwangi
Description:
    A Linear Regression model for predicting road accident severity
    based on synthetic data simulating vehicle, driver, and environment conditions.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
import joblib
import os
import pickle

# -----------------------------------------------------
# STEP 1: CREATE SYNTHETIC DATASET
# -----------------------------------------------------

np.random.seed(42)
n = 2000

vehicle_speed = np.clip(np.random.normal(70, 20, n), 10, 180)
driver_age = np.clip(np.random.normal(35, 12, n), 16, 85)
weather = np.random.choice([1,2,3,4], size=n, p=[0.6, 0.25, 0.1, 0.05])
road_surface = np.random.choice([1,2,3], size=n, p=[0.75,0.2,0.05])
light_condition = np.random.choice([1,2,3], size=n, p=[0.6,0.25,0.15])
seatbelt = np.random.choice([0,1], size=n, p=[0.2, 0.8])

base = 1.0
severity = (base
           + 0.03 * vehicle_speed
           + 0.6 * (weather-1)
           + 0.4 * (road_surface-1)
           + 0.5 * (light_condition-1)
           - 0.01 * (driver_age - 30)**0.5
           - 0.8 * seatbelt
           + np.random.normal(0, 0.8, n)
          )

severity = np.clip(severity, 1.0, 5.0)

df = pd.DataFrame({
    'Vehicle_Speed': vehicle_speed,
    'Driver_Age': driver_age,
    'Weather': weather,
    'Road_Surface': road_surface,
    'Light_Condition': light_condition,
    'Seatbelt_Used': seatbelt,
    'Accident_Severity': severity
})

print("✅ Dataset created successfully. Shape:", df.shape)

# -----------------------------------------------------
# STEP 2: TRAIN MODEL
# -----------------------------------------------------

X = df[['Vehicle_Speed', 'Driver_Age', 'Weather', 'Road_Surface', 'Light_Condition', 'Seatbelt_Used']]
y = df['Accident_Severity']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LinearRegression())
])

pipeline.fit(X_train, y_train)
print("✅ Model trained successfully.")

# -----------------------------------------------------
# STEP 3: EVALUATE MODEL
# -----------------------------------------------------

y_pred = pipeline.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"📊 Model Evaluation:")
print(f"   MSE: {mse:.4f}")
print(f"   RMSE: {rmse:.4f}")
print(f"   R²: {r2:.4f}")

plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred, alpha=0.4)
plt.plot([1,5],[1,5], color='k', linestyle='--')
plt.xlabel('Actual Severity')
plt.ylabel('Predicted Severity')
plt.title('Actual vs Predicted Severity')
plt.show()

# -----------------------------------------------------
# STEP 4: SAVE MODEL (.joblib and .pkl)
# -----------------------------------------------------

out_dir = '/content/drive/MyDrive/road_accident_model'
os.makedirs(out_dir, exist_ok=True)

joblib_path = os.path.join(out_dir, 'road_accident_severity_pipeline.joblib')
pkl_path = os.path.join(out_dir, 'road_accident_severity_pipeline.pkl')

joblib.dump(pipeline, joblib_path)
with open(pkl_path, "wb") as f:
    pickle.dump(pipeline, f)

print("💾 Models saved successfully:")
print("   - Joblib:", joblib_path)
print("   - Pickle:", pkl_path)

# -----------------------------------------------------
# STEP 5: LOAD MODEL AND TEST PREDICTION
# -----------------------------------------------------

loaded = joblib.load(joblib_path)

sample_data = pd.DataFrame({
    'Vehicle_Speed': [90],
    'Driver_Age': [23],
    'Weather': [2],
    'Road_Surface': [2],
    'Light_Condition': [3],
    'Seatbelt_Used': [0]
})

predicted = loaded.predict(sample_data)
predicted_clipped = np.clip(predicted[0], 1, 5)

print(f"🚗 Predicted Accident Severity: {predicted[0]:.3f} (raw)")
print(f"🚦 Adjusted Severity (1–5 scale): {predicted_clipped:.3f}")

# -----------------------------------------------------
# STEP 6: CONCLUSION
# -----------------------------------------------------

print("""
Conclusion:
The Accident Severity Prediction Model successfully predicts how severe an accident
could be based on key environmental and driver-related factors.
It demonstrates that speed, weather, lighting, and seatbelt use strongly
influence accident severity.

Future improvements could involve using real-world traffic data,
non-linear models, or neural networks for higher predictive accuracy.

""")
