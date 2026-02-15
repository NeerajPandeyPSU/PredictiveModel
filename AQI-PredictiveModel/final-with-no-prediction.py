# ===========================
# BreatheWise: Indoor Air Safety System (6th Grade Version, No Prediction)
# ===========================

import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------
# 1️⃣ Load Indoor Air Data
# ---------------------------
indoor_csv = "C:/Projects-3M/data/Indoor_Air_Data_Dummy.csv"
indoor_df = pd.read_csv(indoor_csv)

# ---------------------------
# 2️⃣ Indoor Action Logic (Color-coded)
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
# 3️⃣ Visualization of PM2.5 (Color-coded)
# ---------------------------
plt.figure(figsize=(10,5))

for action, color in indoor_df.groupby("Action")["Color"].first().items():
    mask = indoor_df["Action"] == action
    plt.scatter(indoor_df["Time"][mask], indoor_df["PM2.5"][mask], color=color, label=action, s=50)

plt.xlabel("Time")
plt.ylabel("PM2.5 (µg/m³)")
plt.title("Indoor PM2.5 Levels (Color-coded Actions)")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ---------------------------
# 4️⃣ Display Recommendations
# ---------------------------
print("\nIndoor Air Status & Recommendations:\n")
for i, row in indoor_df.iterrows():
    print(f"Time {row['Time']}: PM2.5={row['PM2.5']}, CO2={row['CO2']} -> Action: {row['Action']} [{row['Color']}]")
