# ===========================
# BreatheWise: Indoor Air Safety System (with color-coded actions)
# ===========================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import random

# ---------------------------
# 1️⃣ Load Indoor Air Data
# ---------------------------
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
outdoor_aqi = [random.randint(40, 150) for _ in range(len(indoor_df))]
indoor_df["Outdoor_AQI"] = outdoor_aqi

# ---------------------------
# 3️⃣ Predict PM2.5 with Linear Regression
# ---------------------------
X = indoor_df[["Time_Minutes", "Temperature", "Humidity"]]
y = indoor_df["PM2.5"]

model = LinearRegression()
model.fit(X, y)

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
# 4️⃣ Decision Logic with Colors
# ---------------------------
def decide_action(indoor_pm, outdoor_aqi, co2):
    if indoor_pm > 150 and outdoor_aqi < 100:
        return "Open Window (Outdoor Air Safe)", "lightblue"
    elif indoor_pm > 150 and outdoor_aqi >= 100:
        return "Run Air Filter / Stay Indoors", "red"
    elif co2 > 1200 and outdoor_aqi < 100:
        return "Ventilate briefly", "yellow"
    else:
        return "Air is safe, normal activity", "green"

# Apply decision to current indoor data
indoor_df[["Action", "Color"]] = indoor_df.apply(lambda row: pd.Series(decide_action(row["PM2.5"], row["Outdoor_AQI"], row["CO2"])), axis=1)

# ---------------------------
# 5️⃣ Visualization with Color Coding
# ---------------------------
plt.figure(figsize=(10,5))

# Plot PM2.5 with colored markers based on action
for action, color in indoor_df.groupby("Action")["Color"].first().items():
    mask = indoor_df["Action"] == action
    plt.scatter(indoor_df["Time"][mask], indoor_df["PM2.5"][mask], color=color, label=action, s=50)

# Plot predicted PM2.5
plt.plot([f"{t//60:02d}:{t%60:02d}" for t in future_times], predicted_pm25, marker='x', linestyle='--', color='black', label="Predicted PM2.5")

plt.xlabel("Time")
plt.ylabel("PM2.5 (µg/m³)")
plt.title("Indoor PM2.5 & Predicted Levels (Color-coded Actions)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# 6️⃣ Output Recommendations with Colors
# ---------------------------
print("\nCurrent Indoor Air Status & Recommendations (Color-coded):\n")
for i, row in indoor_df.iterrows():
    print(f"Time {row['Time']}: PM2.5={row['PM2.5']}, CO2={row['CO2']}, Outdoor AQI={row['Outdoor_AQI']} -> Action: {row['Action']} [{row['Color']}]")

print("\nPredicted PM2.5 for next 1 hour:")
for t, pm in zip([f"{t//60:02d}:{t%60:02d}" for t in future_times], predicted_pm25):
    print(f"Time {t}: Predicted PM2.5 = {pm:.1f} µg/m³")
