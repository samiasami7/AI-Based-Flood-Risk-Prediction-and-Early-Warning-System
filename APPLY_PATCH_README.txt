FLOOD PROJECT PATCH - APPLY TO YOUR EXISTING PROJECT

This patch was prepared from the uploaded FloodProjectReview(1).zip.
It fixes two code/data issues found in that upload.

FILES TO COPY INTO YOUR EXISTING PROJECT FOLDER (overwrite app.py):
1. app.py
2. flood_non_flood_evidence_reviewed.csv
3. flood_non_flood_candidates.csv  (new file)
4. create_district_flood_prediction_dataset.py (included unchanged; retained for completeness)

WHAT THE PATCH DOES
- Restores flood_non_flood_evidence_reviewed.csv to a clean, header-only CSV.
- Moves the four malformed tab-delimited gauge/basin proxy rows into flood_non_flood_candidates.csv.
- The four candidates remain explicitly unverified and are not model labels.
- app.py drops completely empty rows from the raw rainfall CSV before showing its record count.
- app.py adds an expander to display candidate evidence separately from source-cited flood target months.

IMPORTANT LIMITATIONS FOUND IN THE UPLOADED ZIP
The uploaded ZIP is a review bundle, not a complete runnable application folder.
It does NOT contain:
- district_monthly_rainfall.csv (required by create_district_flood_prediction_dataset.py)
- Final-Rainfall_Report.csv (required by app.py)
- district_monthly_flood_prediction_dataset.csv
- rainfall_all_six_models.joblib and rainfall_model_metadata.joblib

Therefore, I could syntax-check the edited Python files, but could not run the full local pipeline or Streamlit app from this ZIP. Your local VS Code folder may contain these missing files.

AFTER COPYING
In the VS Code terminal, from your project directory:
  python create_district_flood_prediction_dataset.py
  python -m streamlit run app.py

If your local folder has district_monthly_rainfall.csv, the first command should rebuild the target dataset. Expected counts from the current evidence are approximately:
  24,500 rows
  27 positive target months (22 Reported + 5 Preliminary)
  0 verified non-flood months
  24,473 unknown target months

Do NOT run model training expecting a classifier yet. There are still zero verified negative labels.
The 5 Preliminary records should not be described as confirmed events until their sources are independently checked.
The district coverage in the rainfall dataset remains 28 of 64 districts. This patch does not create data for the other 36 districts.
