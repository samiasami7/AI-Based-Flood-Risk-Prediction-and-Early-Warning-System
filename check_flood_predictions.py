
import pandas as pd
import joblib

df = pd.read_csv("annual_flood_prediction_dataset.csv")

X = df[
    [
        "Mean_Annual_Rainfall_mm",
        "Max_Station_Annual_Rainfall_mm"
    ]
]

split = int(len(df) * 0.8)

model = joblib.load("flood_area_model.pkl")

test = df.iloc[split:].copy()
test["Predicted_Flooded_Area_SqKm"] = model.predict(X.iloc[split:])

print(
    test[
        [
            "Year",
            "Flooded_Area_SqKm",
            "Predicted_Flooded_Area_SqKm"
        ]
    ].round(2).to_string(index=False)
)
