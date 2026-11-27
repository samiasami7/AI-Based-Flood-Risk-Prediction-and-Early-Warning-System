
import pandas as pd

FILE = "bwdb_flood_history.xlsx"

# 1. Annual inundation data
inundation = pd.read_excel(FILE, sheet_name="Sheet1")
inundation.columns = [
    "Year",
    "Flooded_Area_SqKm",
    "Flooded_Area_Percent"
]
inundation.to_csv("historical_inundation_annual.csv", index=False)

# 2. Extract basin-level peak water levels
def extract_basin_levels():
    raw = pd.read_excel(FILE, sheet_name="Sheet4", header=None)
    records = []
    basin = None
    headers = None

    for _, row in raw.iterrows():
        first = row.iloc[0]

        if isinstance(first, str) and "BASIN" in first.upper():
            basin = first.strip().title()
        elif isinstance(first, str) and first.strip().lower() == "year":
            headers = [str(v).strip() for v in row]
        elif basin and headers and pd.notna(first):
            record = dict(zip(headers, row.tolist()))
            record["Basin"] = basin
            records.append(record)

    return pd.DataFrame(records)

basin_levels = extract_basin_levels()
basin_levels.to_csv("basin_peak_water_levels.csv", index=False)

# 3. Extract river water levels in long format
def extract_river_levels():
    raw = pd.read_excel(FILE, sheet_name="Sheet5", header=None)
    records = []
    basin = None
    headers = None

    for _, row in raw.iterrows():
        first = row.iloc[0]

        if isinstance(first, str) and "BASIN" in first.upper():
            basin = first.strip().title()
            headers = None
            continue

        if isinstance(first, str) and first.strip().lower() == "year":
            headers = [
                str(v).strip() if pd.notna(v) else None
                for v in row
            ]
            continue

        if basin and headers and pd.notna(first):
            year = first

            for river, value in zip(headers[1:], row.tolist()[1:]):
                if river and pd.notna(value):
                    records.append({
                        "Year": year,
                        "Basin": basin,
                        "River": river,
                        "Peak_Water_Level_m": value
                    })

    return pd.DataFrame(records)

river_levels = extract_river_levels()
river_levels.to_csv("river_peak_water_levels_long.csv", index=False)

# 4. Report results
print("EXTRACTION COMPLETED")
print("Annual inundation:", inundation.shape)
print("Basin water levels:", basin_levels.shape)
print("River water levels:", river_levels.shape)

print("\nBASINS FOUND:")
print(river_levels["Basin"].unique())

print("\nRIVER DATA SAMPLE:")
print(river_levels.head(10).to_string(index=False))

print("\nFILES CREATED:")
print("historical_inundation_annual.csv")
print("basin_peak_water_levels.csv")
print("river_peak_water_levels_long.csv")
