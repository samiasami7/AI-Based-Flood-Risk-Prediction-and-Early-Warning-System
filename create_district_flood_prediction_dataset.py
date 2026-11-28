from pathlib import Path

import pandas as pd


APP_DIR = Path(__file__).resolve().parent
RAINFALL_PATH = APP_DIR / "district_monthly_rainfall.csv"
EVIDENCE_PATH = APP_DIR / "flood_event_evidence_reviewed.csv"
NON_FLOOD_EVIDENCE_PATH = APP_DIR / "flood_non_flood_evidence_reviewed.csv"
OUTPUT_PATH = APP_DIR / "district_monthly_flood_prediction_dataset.csv"

KEY_COLUMNS = ["District", "Year", "Month"]
RAINFALL_FEATURES = [
    "Mean_Rainfall_mm",
    "Max_Rainfall_mm",
    "Number_of_Stations",
    "Mean_Humidity",
    "Mean_Max_Temperature",
    "Mean_Min_Temperature",
    "Mean_Sunshine",
    "Mean_Windspeed",
    "Mean_Eto",
    "Mean_PET",
    "Mean_Pressure",
    "Mean_WindGustSpeed",
]


def build_prediction_dataset(
    rainfall: pd.DataFrame,
    evidence: pd.DataFrame,
    non_flood_evidence: pd.DataFrame | None = None,
) -> pd.DataFrame:
    required_rainfall = set(KEY_COLUMNS + RAINFALL_FEATURES)
    required_evidence = set(
        KEY_COLUMNS + ["Label_Status", "Report_Source", "Source_URL"]
    )
    missing_rainfall = required_rainfall - set(rainfall.columns)
    missing_evidence = required_evidence - set(evidence.columns)
    if missing_rainfall:
        raise ValueError(f"Rainfall data is missing columns: {sorted(missing_rainfall)}")
    if missing_evidence:
        raise ValueError(f"Flood evidence is missing columns: {sorted(missing_evidence)}")

    monthly = rainfall[KEY_COLUMNS + RAINFALL_FEATURES].copy()
    events = evidence[
        KEY_COLUMNS + ["Label_Status", "Report_Source", "Source_URL"]
    ].copy()
    if not events["Label_Status"].isin(["Reported", "Preliminary"]).all():
        raise ValueError("Flood-event evidence must be marked Reported or Preliminary.")
    events["Flood"] = 1

    if non_flood_evidence is None:
        non_flood_evidence = pd.DataFrame(columns=KEY_COLUMNS + [
            "Label_Status", "Report_Source", "Source_URL"
        ])
    missing_non_flood = required_evidence - set(non_flood_evidence.columns)
    if missing_non_flood:
        raise ValueError(
            f"Non-flood evidence is missing columns: {sorted(missing_non_flood)}"
        )
    non_events = non_flood_evidence[
        KEY_COLUMNS + ["Label_Status", "Report_Source", "Source_URL"]
    ].copy()
    if not non_events["Label_Status"].eq("Verified non-flood").all():
        raise ValueError(
            "Non-flood records must have Label_Status 'Verified non-flood'."
        )
    non_events["Flood"] = 0

    for frame in (monthly, events, non_events):
        frame["District"] = frame["District"].astype("string").str.strip()
        frame["Year"] = pd.to_numeric(frame["Year"], errors="coerce")
        frame["Month"] = pd.to_numeric(frame["Month"], errors="coerce")
        if frame[KEY_COLUMNS].isna().any().any():
            raise ValueError("District, Year, and Month must be present in all rows.")
        if not frame["Month"].between(1, 12).all():
            raise ValueError("Month values must be between 1 and 12.")
        frame["Year"] = frame["Year"].astype(int)
        frame["Month"] = frame["Month"].astype(int)

    if monthly.duplicated(KEY_COLUMNS).any():
        raise ValueError("Rainfall data contains duplicate district-month rows.")
    all_evidence = pd.concat([events, non_events], ignore_index=True)
    if all_evidence.duplicated(KEY_COLUMNS).any():
        raise ValueError("Flood evidence contains duplicate district-month labels.")

    matched_events = all_evidence.merge(
        monthly[KEY_COLUMNS], on=KEY_COLUMNS, how="left", indicator=True
    )
    unmatched = matched_events["_merge"] != "both"
    if unmatched.any():
        missing_keys = matched_events.loc[unmatched, KEY_COLUMNS].to_dict("records")
        raise ValueError(f"Reviewed flood events have no rainfall row: {missing_keys}")

    monthly = monthly.merge(
        all_evidence,
        on=KEY_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    monthly = monthly.sort_values(KEY_COLUMNS).reset_index(drop=True)
    monthly["_Month_Index"] = monthly["Year"] * 12 + monthly["Month"] - 1

    groups = monthly.groupby("District", sort=False)
    next_month_index = groups["_Month_Index"].shift(-1)
    has_next_month = next_month_index.eq(monthly["_Month_Index"] + 1)

    result = monthly.loc[has_next_month, ["District"] + RAINFALL_FEATURES].copy()
    result["Observation_Year"] = monthly.loc[has_next_month, "Year"].astype(int)
    result["Observation_Month"] = monthly.loc[has_next_month, "Month"].astype(int)
    for column in ["Mean_Rainfall_mm", "Max_Rainfall_mm"]:
        for lag in (1, 2):
            lagged = groups[column].shift(lag)
            result[f"{column}_Lag_{lag}_Month"] = lagged.loc[has_next_month]

    target_month_index = monthly.loc[has_next_month, "_Month_Index"] + 1
    result["Target_Year"] = (target_month_index // 12).astype(int)
    result["Target_Month"] = (target_month_index % 12 + 1).astype(int)
    for source_column, target_column in [
        ("Flood", "Flood_Next_Month"),
        ("Label_Status", "Target_Label_Status"),
        ("Report_Source", "Target_Report_Source"),
        ("Source_URL", "Target_Source_URL"),
    ]:
        next_values = groups[source_column].shift(-1).loc[has_next_month]
        result[target_column] = next_values.to_numpy()

    result["Flood_Next_Month"] = pd.to_numeric(
        result["Flood_Next_Month"], errors="coerce"
    ).astype("Int64")
    result["Target_Label_Status"] = result["Target_Label_Status"].fillna("Unknown")
    result["Target_Report_Source"] = result["Target_Report_Source"].fillna("")
    result["Target_Source_URL"] = result["Target_Source_URL"].fillna("")

    columns = (
        ["District", "Observation_Year", "Observation_Month"]
        + RAINFALL_FEATURES
        + [
            "Mean_Rainfall_mm_Lag_1_Month",
            "Mean_Rainfall_mm_Lag_2_Month",
            "Max_Rainfall_mm_Lag_1_Month",
            "Max_Rainfall_mm_Lag_2_Month",
            "Target_Year",
            "Target_Month",
            "Flood_Next_Month",
            "Target_Label_Status",
            "Target_Report_Source",
            "Target_Source_URL",
        ]
    )
    return result[columns].sort_values(
        ["District", "Target_Year", "Target_Month"]
    ).reset_index(drop=True)


def main() -> None:
    rainfall = pd.read_csv(RAINFALL_PATH)
    evidence = pd.read_csv(EVIDENCE_PATH)
    non_flood_evidence = pd.read_csv(NON_FLOOD_EVIDENCE_PATH)
    prediction_data = build_prediction_dataset(
        rainfall, evidence, non_flood_evidence
    )
    prediction_data.to_csv(OUTPUT_PATH, index=False)

    labels = prediction_data["Flood_Next_Month"]
    print(f"Saved: {OUTPUT_PATH.name}")
    print(f"District-month prediction rows: {len(prediction_data):,}")
    print(f"Documented flood months: {int(labels.eq(1).sum()):,}")
    print(f"Verified non-flood months: {int(labels.eq(0).sum()):,}")
    print(f"Unknown target months: {int(labels.isna().sum()):,}")
    if not labels.eq(0).any():
        print(
            "No classifier can be trained yet: the evidence contains no verified "
            "non-flood months. Unknown months were kept unlabeled."
        )


if __name__ == "__main__":
    main()
