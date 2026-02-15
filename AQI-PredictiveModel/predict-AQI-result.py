# ===========================
# BreatheWise: Indoor Air Safety System
# Beginner-friendly Python Simulation
# ===========================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import random

# ---------------------------
# 1️⃣ Load Indoor Air Data
# ---------------------------
# Replace with your CSV path
indoor_csv = "C:/Projects-3M/data/Indoor_Air_Data_Dummy.csv"
indoor_df = pd.read_csv(indoor_csv)

# Convert Time to minutes for regression
def time_to_minutes(t):
    h, m = map(int, t.split(":"))
    return h*60 + m

indoor_df["Time_Minutes"] = indoor_df["Time"].apply(time_to_minutes)

# ---------------------------
# 2️⃣ Simulate Outdoor AQI Data (dummy API)
# ---------------------------
# In real project, replace this with actual AQI API call
outdoor_aqi = [random.randint(40, 150) for _ in range(len(indoor_df))]
indoor_df["Outdoor_AQI"] = outdoor_aqi

# ---------------------------
# 3️⃣ Predict PM2.5 with Linear Regression
# ---------------------------
X = indoor_df[["Time_Minutes", "Temperature", "Humidity"]]
y = indoor_df["PM2.5"]

model = LinearRegression()
model.fit(X, y)

# Predict next 1 hour (6 future points every 10 min)
future_times = [indoor_df["Time_Minutes"].max() + 10*i for i in range(1, 7)]
future_temp = [indoor_df["Temperature"].iloc[-1]]*6
future_humidity = [indoor_df["Humidity"].iloc[-1]]*6

X_future = pd.DataFrame({
    "Time_Minutes": future_times,
    "Temperature": future_temp,
    "Humidity": future_humidity
})

predicted_pm25 = model.predict(X_future)

# ---------------------------
# 4️⃣ Decision Logic: Safe Action
# ---------------------------
def decide_action(indoor_pm, outdoor_aqi, co2):
    if indoor_pm > 150 and outdoor_aqi < 100:
        return "Open Window (Outdoor Air Safe)"
    elif indoor_pm > 150 and outdoor_aqi >= 100:
        return "Run Air Filter / Stay Indoors"
    elif co2 > 1200 and outdoor_aqi < 100:
        return "Ventilate briefly"
    else:
        return "Air is safe, normal activity"

# Apply decision to current indoor data
indoor_df["Action"] = indoor_df.apply(lambda row: decide_action(row["PM2.5"], row["Outdoor_AQI"], row["CO2"]), axis=1)

# ---------------------------
# 5️⃣ Visualization
# ---------------------------
plt.figure(figsize=(10,5))
plt.plot(indoor_df["Time"], indoor_df["PM2.5"], marker='o', label="Indoor PM2.5")
plt.plot([f"{t//60:02d}:{t%60:02d}" for t in future_times], predicted_pm25, marker='x', linestyle='--', color='r', label="Predicted PM2.5")
plt.xlabel("Time")
plt.ylabel("PM2.5 (µg/m³)")
plt.title("Indoor PM2.5 & Predicted Levels")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# 6️⃣ Output Recommendations
# ---------------------------
print("\nCurrent Indoor Air Status & Recommendations:\n")
for i, row in indoor_df.iterrows():
    print(f"Time {row['Time']}: PM2.5={row['PM2.5']}, CO2={row['CO2']}, Outdoor AQI={row['Outdoor_AQI']} -> Action: {row['Action']}")

print("\nPredicted PM2.5 for next 1 hour:")
for t, pm in zip([f"{t//60:02d}:{t%60:02d}" for t in future_times], predicted_pm25):
    print(f"Time {t}: Predicted PM2.5 = {pm:.1f} µg/m³")
