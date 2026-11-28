# Bangladesh Flood Prediction Research Prototype

The app's primary research target is **district-level flood occurrence in the following month**. The flood target dataset is prepared from monthly rainfall and reviewed flood evidence, but there are currently no verified non-flood labels, so the app does not show a trained flood classifier.

The existing six-model artifacts predict the separate `Rainfall_In_Future` rainfall label. They are not flood predictions.

`train_district_flood_models.py` compares the same six algorithms as the rainfall experiment on the flood target, including the proposal's Decision Tree. It requires verified positive and non-flood labels with enough chronological coverage and stops rather than treating unknown months as No.

## Run on Windows
1. Install Python 3.11 and tick **Add Python to PATH**.
2. Double-click `START_APP.bat`, or run:

```powershell
py -m pip install -r requirements.txt
py create_district_flood_prediction_dataset.py
py -m streamlit run app.py
```

## Important research notes
- The flood dataset has 27 documented positive months, zero verified negative months, and 24,473 unknown target months.
- Unknown or unreported months must not be treated as No.
- Add verified non-flood months only when a source explicitly confirms them; use `flood_non_flood_evidence_reviewed.csv`.
- Add source-verified positive and negative flood labels before training a classifier.
- This is a research prototype, not an official flood-warning service.
