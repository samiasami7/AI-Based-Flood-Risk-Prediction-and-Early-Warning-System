# Bangladesh District Flood Prediction Research Prototype

This project is being refocused on **district-level flood occurrence one month ahead**. It is not an operational early-warning system. The app prepares and displays the flood target, but a flood classifier cannot yet be trained responsibly because the available evidence has no verified non-flood examples.

## Current flood-label status

`create_district_flood_prediction_dataset.py` joins district-month rainfall with `flood_event_evidence_reviewed.csv` and shifts the documented flood target one month forward. Each input row uses a completed month's weather observations to describe the following month's flood status.

The generated `district_monthly_flood_prediction_dataset.csv` currently contains:

- 24,500 district-month rows
- 27 documented flood target months (22 Reported, 5 Preliminary)
- 0 verified non-flood months
- 24,473 unknown target months

Unknown means **not labeled**, not No. The app intentionally does not train or show a flood model until source-confirmed examples of both classes are available. The annual river-peak data is not district-month aligned and is not used as a predictor.

To add negative labels later, add rows to `flood_non_flood_evidence_reviewed.csv` only when a reliable source explicitly confirms the district-month had no flood. Use `Label_Status` exactly `Verified non-flood` and include the source and URL. A lack of a flood report is not enough.

`train_district_flood_models.py` compares the six project algorithms (Random Forest, Decision Tree, XGBoost, CatBoost, LightGBM, and Extra Trees) on the flood target. It excludes Preliminary and Unknown rows, selects thresholds on validation years, and evaluates on later test years. It deliberately stops unless both classes have enough year coverage for train/validation/test evaluation.

## Run the project

Install Python 3.11 and dependencies:

```powershell
py -m pip install -r requirements.txt
```

District-month rainfall and the flood-target dataset are already included. To rebuild the flood target and launch the app:

```powershell
py create_district_flood_prediction_dataset.py
py -m streamlit run app.py
```

After adding reviewed labels, run `py train_district_flood_models.py` to attempt the flood-model training workflow.

Or double-click `START_APP.bat` to launch the dashboard.

## Rainfall model is separate

The six saved models and comparison files in this folder predict the rainfall dataset's `Rainfall_In_Future` label (Yes/No). They are a supporting rainfall-occurrence demo, **not flood predictions**. The annual flooded-area model is also a separate exploratory experiment and is not a one-month-ahead district flood model.

## What is needed next

1. Add source-cited district-month flood and non-flood labels with reliable time coverage. Do not label months No just because no report was found.
2. Review the five Preliminary events before treating them as confirmed positives.
3. Train on past years, choose features and thresholds using training/validation years, and reserve later test years for final evaluation.
4. Verify every predictor would be known at the forecast issue time. Keep this research prototype clearly separate from official Bangladesh flood warnings.
