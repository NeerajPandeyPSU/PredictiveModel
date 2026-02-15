# ===========================
# BreatheWise: Indoor Air Safety System (with Kid Health Risk Score)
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
# 5️⃣ Kid Health Risk Score
# ---------------------------
def health_risk_score(pm25, co2):
    # PM2.5 contributes 70% of risk, CO2 30%
    pm_score = min(pm25 / 200 * 70, 70)  # capped at 70
    co2_score = min(co2 / 2000 * 30, 30) # capped at 30
    total_score = pm_score + co2_score
    return round(total_score)

# Apply to dataframe
indoor_df["Health_Risk_Score"] = indoor_df.apply(lambda row: health_risk_score(row["PM2.5"], row["CO2"]), axis=1)

def risk_category(score):
    if score <= 20:
        return "Low"
    elif score <= 50:
        return "Moderate"
    elif score <= 80:
        return "High"
    else:
        return "Very High"

indoor_df["Risk_Level"] = indoor_df["Health_Risk_Score"].apply(risk_category)

# ---------------------------
# 6️⃣ Visualization with Color Coding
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
plt.title("Indoor PM2.5 & Predicted Levels (Color-coded Actions + Health Risk)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# 7️⃣ Output Recommendations & Health Risk
# ---------------------------
print("\nIndoor Air Status, Recommendations & Kid Health Risk Score:\n")
for i, row in indoor_df.iterrows():
    print(f"Time {row['Time']}: PM2.5={row['PM2.5']}, CO2={row['CO2']}, Outdoor AQI={row['Outdoor_AQI']} -> Action: {row['Action']} [{row['Color']}], Health Risk Score={row['Health_Risk_Score']} ({row['Risk_Level']})")

print("\nPredicted PM2.5 for next 1 hour:")
for t, pm in zip([f"{t//60:02d}:{t%60:02d}" for t in future_times], predicted_pm25):
    score = health_risk_score(pm, indoor_df["CO2"].iloc[-1])
    level = risk_category(score)
    print(f"Time {t}: Predicted PM2.5 = {pm:.1f} µg/m³, Health Risk Score={score} ({level})")
