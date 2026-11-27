# Bangladesh Rainfall Prediction System

A beginner-friendly Streamlit dashboard for the Bangladesh monthly rainfall-occurrence thesis project.

## What is included
- `app.py`: the web dashboard.
- `Final-Rainfall_Report.csv`: the research dataset.
- `requirements.txt`: Python packages.
- `START_APP.bat`: Windows one-click launcher (after Python is installed).
- `Rainfall_Prediction_6_Models_Balanced_Chronological.ipynb`: the Colab training notebook.

## Important: enable actual model predictions
The dashboard can explore the dataset immediately. For live predictions, first run your chronological six-model Google Colab notebook all the way through its final save/download cell. Download these files from Colab and place them in this same folder:

- `rainfall_all_six_models.joblib`
- `rainfall_model_metadata.joblib`
- `rainfall_six_model_comparison.csv`
- `rainfall_chronological_tuning.csv`
- `rainfall_validation_thresholds.csv`

The first two are required for live predictions. The CSV result files enable the model comparison page.

## Easiest setup on Windows
1. Install Python 3.11 from https://www.python.org/downloads/ . During installation, tick **Add Python to PATH**.
2. Extract this ZIP into a folder such as `Desktop\Bangladesh_Rainfall_Prediction_App`.
3. Double-click `START_APP.bat`.
4. Wait while packages install the first time.
5. A browser tab opens with the dashboard.

If Windows says Python is not recognized, reinstall Python and tick **Add Python to PATH**.

## Manual launch
Open Command Prompt in this folder and run:

```bash
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Research and safety notes
- This is a research demonstration, not an official weather warning service.
- The target is `Rainfall_In_Future` (Yes/No), not rainfall amount in millimetres.
- The app uses the same saved sklearn preprocessing pipelines as the Colab-trained models.
- Do not describe the model as operational forecasting until the forecast horizon and availability time of each input variable have been verified.
- Keep test data untouched; do not tune thresholds using test results.
