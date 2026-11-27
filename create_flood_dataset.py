
import pandas as pd

# Load rainfall data
rain = pd.read_csv("Final-Rainfall_Report.csv", low_memory=False)

# Keep valid monthly rainfall observations
rain = rain[rain["Total_Rainfall_(mm)"].notna()].copy()

rain["Year"] = pd.to_numeric(rain["Year"], errors="coerce")
rain["Total_Rainfall_(mm)"] = pd.to_numeric(
    rain["Total_Rainfall_(mm)"], errors="coerce"
)

rain = rain.dropna(subset=["Year", "Total_Rainfall_(mm)"])
rain["Year"] = rain["Year"].astype(int)

# Calculate annual rainfall for each station
station_year = (
    rain.groupby(["Year", "Station"])["Total_Rainfall_(mm)"]
    .sum()
    .reset_index(name="Annual_Rainfall_mm")
)

# Calculate annual rainfall statistics across stations
annual_rainfall = (
    station_year.groupby("Year")
    .agg(
        Mean_Annual_Rainfall_mm=("Annual_Rainfall_mm", "mean"),
        Max_Station_Annual_Rainfall_mm=("Annual_Rainfall_mm", "max"),
        Number_of_Stations=("Station", "nunique")
    )
    .reset_index()
)

# Load historical inundation data
flood = pd.read_csv("historical_inundation_annual.csv")
flood["Year"] = pd.to_numeric(flood["Year"], errors="coerce")
flood = flood.dropna(subset=["Year"])
flood["Year"] = flood["Year"].astype(int)

# Match rainfall and historical inundation by year
combined = pd.merge(
    annual_rainfall,
    flood,
    on="Year",
    how="inner"
)

# Sort and save
combined = combined.sort_values("Year")
combined.to_csv("annual_flood_prediction_dataset.csv", index=False)

# Display results
print("DATASET CREATED SUCCESSFULLY!")
print("\nDATASET SHAPE:", combined.shape)
print("\nCOLUMNS:")
print(combined.columns.tolist())

print("\nFIRST 10 RECORDS:")
print(combined.head(10).to_string(index=False))

print("\nYEAR RANGE:")
print(combined["Year"].min(), "-", combined["Year"].max())

print("\nNUMBER OF RECORDS:", len(combined))

print("\nMISSING VALUES:")
print(combined.isna().sum())

print("\nSAVED: annual_flood_prediction_dataset.csv")