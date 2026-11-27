
import pandas as pd

# Load the original rainfall data and station mapping
rainfall = pd.read_csv(
    "Final-Rainfall_Report.csv",
    low_memory=False
)

mapping = pd.read_csv("station_district_mapping.csv")

# Clean station names
rainfall["Station"] = rainfall["Station"].astype(str).str.strip()
mapping["Station"] = mapping["Station"].astype(str).str.strip()

# Attach district names to rainfall records
df = rainfall.merge(
    mapping,
    on="Station",
    how="left",
    validate="many_to_one"
)

# Convert rainfall measurements to numbers
numeric_columns = [
    "Total_Rainfall_(mm)",
    "Cloud Coverage (Octs)",
    "Humidity",
    "Maximum_Temperature",
    "Minimum_Temperature",
    "Sunshine",
    "Windspeed",
    "Eto",
    "PET",
    "Pressure",
    "WindGustSpeed"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep records with valid rainfall and district information
df = df.dropna(
    subset=["District", "Year", "Month", "Total_Rainfall_(mm)"]
)

# Aggregate station records into district-month records
district_rainfall = (
    df.groupby(["District", "Year", "Month"])
    .agg(
        Mean_Rainfall_mm=("Total_Rainfall_(mm)", "mean"),
        Max_Rainfall_mm=("Total_Rainfall_(mm)", "max"),
        Number_of_Stations=("Station", "nunique"),
        Mean_Humidity=("Humidity", "mean"),
        Mean_Max_Temperature=("Maximum_Temperature", "mean"),
        Mean_Min_Temperature=("Minimum_Temperature", "mean"),
        Mean_Sunshine=("Sunshine", "mean"),
        Mean_Windspeed=("Windspeed", "mean"),
        Mean_Eto=("Eto", "mean"),
        Mean_PET=("PET", "mean"),
        Mean_Pressure=("Pressure", "mean"),
        Mean_WindGustSpeed=("WindGustSpeed", "mean")
    )
    .reset_index()
)

# Sort and save
district_rainfall = district_rainfall.sort_values(
    ["District", "Year", "Month"]
)

district_rainfall.to_csv(
    "district_monthly_rainfall.csv",
    index=False
)

print("DISTRICT RAINFALL DATASET CREATED")
print("Total records:", len(district_rainfall))
print("Districts:", district_rainfall["District"].nunique())
print("Year range:",
      district_rainfall["Year"].min(),
      "-",
      district_rainfall["Year"].max())

print("\nRecords per district:")
print(district_rainfall.groupby("District").size())

print("\nFirst five records:")
print(district_rainfall.head())

print("\nSaved: district_monthly_rainfall.csv")
