
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Load dataset
df = pd.read_csv("annual_flood_prediction_dataset.csv")
df = df.sort_values("Year").reset_index(drop=True)

# 2. Add previous CALENDAR year's flood extent
previous = df[["Year", "Flooded_Area_SqKm"]].copy()
previous["Year"] = previous["Year"] + 1
previous = previous.rename(
    columns={"Flooded_Area_SqKm": "Previous_Year_Flooded_Area"}
)

df = df.merge(previous, on="Year", how="inner")

# 3. Select features and target
features = [
    "Mean_Annual_Rainfall_mm",
    "Max_Station_Annual_Rainfall_mm",
    "Previous_Year_Flooded_Area"
]

X = df[features]
y = df["Flooded_Area_SqKm"]

# 4. Chronological train/test split
split = int(len(df) * 0.8)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

# 5. Train improved model
model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# 6. Compare with previous-year baseline
baseline = X_test["Previous_Year_Flooded_Area"]

print("RECORDS:", len(df))
print("\nIMPROVED MODEL")
print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2:", r2_score(y_test, predictions))

print("\nPREVIOUS-YEAR BASELINE")
print("MAE:", mean_absolute_error(y_test, baseline))

# 7. Save model and feature names
joblib.dump(
    {"model": model, "features": features},
    "improved_flood_model.pkl"
)

print("\nSaved: improved_flood_model.pkl")
