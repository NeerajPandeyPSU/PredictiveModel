# ===========================
# BreatheWise: Indoor Air Safety System (6th Grade Version)
# ===========================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

# ---------------------------
# 1️⃣ Load Indoor Air Data
# ---------------------------
indoor_csv = "C:/Projects-3M/data/Indoor_Air_Data_Dummy.csv"
indoor_df = pd.read_csv(indoor_csv)

def time_to_minutes(t):
    h, m = map(int, t.split(":"))
    return h*60 + m

indoor_df["Time_Minutes"] = indoor_df["Time"].apply(time_to_minutes)

# ---------------------------
# 2️⃣ Predict PM2.5 with Linear Regression
# ---------------------------
X = indoor_df[["Time_Minutes", "Temperature", "Humidity"]]
y = indoor_df["PM2.5"]

model = LinearRegression()
model.fit(X, y)

# Predict next 1 hour (6 points every 10 min)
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
# 3️⃣ Indoor Action Logic (Color-coded)
# ---------------------------
def decide_action(pm, co2):
    if pm > 150:
        return "Run Air Filter / Stay Indoors", "red"
    elif co2 > 1200:
        return "Ventilate briefly", "yellow"
    else:
        return "Air is safe / Normal activity", "green"

indoor_df[["Action", "Color"]] = indoor_df.apply(
    lambda row: pd.Series(decide_action(row["PM2.5"], row["CO2"])),
    axis=1
)

# ---------------------------
# 4️⃣ Visualization
# ---------------------------
plt.figure(figsize=(10,5))

for action, color in indoor_df.groupby("Action")["Color"].first().items():
    mask = indoor_df["Action"] == action
    plt.scatter(indoor_df["Time"][mask], indoor_df["PM2.5"][mask], color=color, label=action, s=50)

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
# 5️⃣ Display Recommendations
# ---------------------------
print("\nIndoor Air Status & Recommendations:\n")
for i, row in indoor_df.iterrows():
    print(f"Time {row['Time']}: PM2.5={row['PM2.5']}, CO2={row['CO2']} -> Action: {row['Action']} [{row['Color']}]")

print("\nPredicted PM2.5 for next 1 hour:")
for t, pm in zip([f"{t//60:02d}:{t%60:02d}" for t in future_times], predicted_pm25):
    print(f"Time {t}: Predicted PM2.5 = {pm:.1f} µg/m³")
