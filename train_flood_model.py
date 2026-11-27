
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import numpy as np

# 1. Load historical flood dataset
df = pd.read_csv("annual_flood_prediction_dataset.csv")

# 2. Select input features and prediction target
X = df[
    [
        "Mean_Annual_Rainfall_mm",
        "Max_Station_Annual_Rainfall_mm"
    ]
]

y = df["Flooded_Area_SqKm"]

# 3. Split chronologically (older years for training, newer for testing)
split = int(len(df) * 0.8)

X_train = X.iloc[:split]
X_test = X.iloc[split:]
y_train = y.iloc[:split]
y_test = y.iloc[split:]

# 4. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate model
predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
print("R2:", r2_score(y_test, predictions))

# 6. Save trained model
joblib.dump(model, "flood_area_model.pkl")

print("\nModel saved as flood_area_model.pkl")
