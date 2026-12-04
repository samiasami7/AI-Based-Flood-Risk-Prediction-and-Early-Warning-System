import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from pathlib import Path
import plotly.io as pio
pio.templates.default = "plotly_white"

APP_DIR = Path(__file__).parent
DATA_PATH = APP_DIR / "Final-Rainfall_Report.csv"
FLOOD_PREDICTION_DATA_PATH = APP_DIR / "district_monthly_flood_prediction_dataset.csv"
FLOOD_COMPARISON_PATH = APP_DIR / "district_flood_six_model_comparison.csv"
CANDIDATE_EVIDENCE_PATH = APP_DIR / "flood_non_flood_candidates.csv"
MODELS_PATH = APP_DIR / "rainfall_all_six_models.joblib"
META_PATH = APP_DIR / "rainfall_model_metadata.joblib"
COMPARISON_PATH = APP_DIR / "rainfall_six_model_comparison.csv"
TUNING_PATH = APP_DIR / "rainfall_chronological_tuning.csv"
THRESHOLD_PATH = APP_DIR / "rainfall_validation_thresholds.csv"

st.set_page_config(page_title="Bangladesh Flood Prediction Research", page_icon="🌊", layout="wide")

st.markdown("""
<style>
/* Colour-only styling: white surfaces, dark readable text, and the existing blue hero. */
:root, html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .stApp {
    background-color: #ffffff !important;
    color: #172b45 !important;
}

[data-testid="stHeader"] {
    background: #ffffff !important;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Keep the existing blue gradient header unchanged. */
.hero {
    padding: 1.4rem 1.6rem;
    border-radius: 18px;
    color: #ffffff !important;
    background: linear-gradient(115deg, #0b2e59, #146b9c 65%, #39a6b8);
    margin-bottom: 1rem;
}
.hero h1, .hero p {
    color: #ffffff !important;
}
.hero h1 {
    font-size: 2rem;
    margin: 0 0 .35rem 0;
}
.hero p {
    margin: 0;
    opacity: .95;
}

/* White sidebar with readable navy writing. */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: #ffffff !important;
}
section[data-testid="stSidebar"] * {
    color: #183247 !important;
}

/* Main headings and ordinary writing. */
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4,
[data-testid="stMain"] p,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] .stMarkdown {
    color: #172b45;
}

/* White metric cards with subtle blue borders. */
div[data-testid="stMetric"] {
    background: #ffffff !important;
    padding: 14px;
    border-radius: 13px;
    border: 1px solid #dbe5ef;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
    color: #183247 !important;
}

/* Force Streamlit alerts (including warning alerts) to stay light.
   Streamlit can apply a dark warning colour to an inner wrapper, so
   explicitly override every alert layer and its text. */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div,
div[data-testid="stAlert"] [data-testid="stAlertContent"],
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
    background: #edf5ff !important;
    background-color: #edf5ff !important;
    color: #172b45 !important;
    border-color: #d7e7f8 !important;
}
div[data-testid="stAlert"] * {
    color: #172b45 !important;
    -webkit-text-fill-color: #172b45 !important;
}
div[data-testid="stAlert"] svg {
    fill: #2563a6 !important;
    color: #2563a6 !important;
}

/* White input controls. */
input, textarea, [data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #183247 !important;
}

/* White table/dataframe surfaces. */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #ffffff !important;
}

.small-note {
    color: #526579;
    font-size: .9rem;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH, low_memory=False)
    # Remove completely empty CSV rows; retain partially populated records for auditing.
    df = df.dropna(how="all").copy()
    for c in ["Year", "Month"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

@st.cache_resource
def load_models():
    if MODELS_PATH.exists() and META_PATH.exists():
        return joblib.load(MODELS_PATH), joblib.load(META_PATH)
    return None, None

@st.cache_data
def load_flood_prediction_data():
    if not FLOOD_PREDICTION_DATA_PATH.exists():
        return None
    return pd.read_csv(FLOOD_PREDICTION_DATA_PATH, low_memory=False)

df = load_data()
models, metadata = load_models()
flood_prediction_data = load_flood_prediction_data()

st.sidebar.title("🌊 Flood Research")
st.sidebar.caption("Bangladesh · Research dashboard")
page = st.sidebar.radio("Navigate", [
    "Overview", "Flood Prediction", "Rainfall Occurrence", "Model Comparison",
    "Historical Analysis", "About the Research"
])

st.markdown("""
<div class="hero">
<h1>Bangladesh District Flood Prediction</h1>
<p>Research prototype · One-month-ahead district flood occurrence</p>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.error("Dataset not found. Place Final-Rainfall_Report.csv in the same folder as app.py.")
    st.stop()

# Prepare the labeled subset for accurate summaries only.
target = "Rainfall_In_Future"
data = df.copy()
if target in data.columns:
    labels = data[target].astype("string").str.strip().str.lower()
    data[target] = labels.map({"yes":1, "y":1, "1":1, "true":1, "no":0, "n":0, "0":0, "false":0})
    labeled = data[data[target].notna()].copy()
else:
    labeled = data.iloc[0:0].copy()

if page == "Overview":
    st.subheader("Research overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Dataset records", f"{len(df):,}")
    documented_targets = (
        int(pd.to_numeric(flood_prediction_data["Flood_Next_Month"], errors="coerce").notna().sum())
        if flood_prediction_data is not None else 0
    )
    c2.metric("Documented flood targets", f"{documented_targets:,}")
    c3.metric("Weather stations", f"{df['Station'].nunique():,}" if "Station" in df else "—")
    c4.metric("Historical coverage", f"{int(df.Year.min())}–{int(df.Year.max())}" if "Year" in df else "—")
    st.info("The intended target is district-level flood occurrence in the following month. A flood classifier is not available yet because the reviewed evidence has no verified non-flood labels. Rainfall occurrence predictions are a separate supporting demo, not flood predictions.")
    left,right = st.columns([1.25,1])
    with left:
        st.markdown("#### Historical record coverage")
        if "Year" in df:
            counts = df.groupby("Year").size().reset_index(name="Records")
            fig = px.area(counts, x="Year", y="Records", template="plotly_white",
                          color_discrete_sequence=["#1686a7"])
            fig.update_layout(
                height=330, margin=dict(l=10,r=10,t=20,b=10),
                template="plotly_white", paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff", font=dict(color="#172b45")
            )
            st.plotly_chart(fig, use_container_width=True, theme=None)
    with right:
        st.markdown("#### Supporting rainfall-label distribution")
        if len(labeled):
            dist = labeled[target].map({0:"No",1:"Yes"}).value_counts().rename_axis("Class").reset_index(name="Records")
            fig = px.pie(dist, names="Class", values="Records", hole=.58,
                         color="Class", color_discrete_map={"No":"#2f6f9f","Yes":"#39a6b8"},
                         template="plotly_white")
            fig.update_layout(
                height=330, margin=dict(l=10,r=10,t=20,b=10),
                template="plotly_white", paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff", font=dict(color="#172b45")
            )
            st.plotly_chart(fig, use_container_width=True, theme=None)
    st.markdown("#### What this system contains")
    a,b,c = st.columns(3)
    a.markdown("**Flood target**\n\nDistrict-month target preparation is available; flood-model training awaits verified non-flood labels.")
    b.markdown("**Rainfall baseline**\n\nThe six-model classifier predicts rainfall occurrence, not flooding.")
    c.markdown("**Exploration**\n\nExplore historical weather records and source-cited flood reports.")

elif page == "Flood Prediction":
    st.subheader("District flood occurrence, one month ahead")
    if flood_prediction_data is None:
        st.error("Flood target data is missing. Run `create_district_flood_prediction_dataset.py` first.")
        st.stop()

    flood_labels = pd.to_numeric(
        flood_prediction_data["Flood_Next_Month"], errors="coerce"
    )
    known_labels = flood_labels.notna()
    positive_count = int(flood_labels.eq(1).sum())
    negative_count = int(flood_labels.eq(0).sum())
    unknown_count = int((~known_labels).sum())

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("District-month rows", f"{len(flood_prediction_data):,}")
    c2.metric("Documented flood months", f"{positive_count:,}")
    c3.metric("Verified non-flood months", f"{negative_count:,}")
    c4.metric("Unknown target months", f"{unknown_count:,}")

    st.markdown(
        "Each row uses rainfall and weather observations from a completed district-month "
        "to describe the following month's flood target. Unknown target months are kept "
        "unlabeled; absence of a report is not treated as evidence of no flood."
    )
    if positive_count and not negative_count:
        st.warning(
            f"No flood classifier is trained or shown: the reviewed data has "
            f"{positive_count} documented positive months and no verified non-flood "
            f"months. The {unknown_count:,} unknown targets cannot be used as No labels. "
            "Add source-confirmed negatives to `flood_non_flood_evidence_reviewed.csv` "
            "before training and evaluating a classifier."
        )
    elif positive_count == 0 or negative_count == 0:
        st.warning("Both documented flood and non-flood examples are required before a classifier can be trained.")
    else:
        st.info("Run `train_district_flood_models.py` to compare all six classifiers with chronological splits.")

    event_columns = [
        "District", "Target_Year", "Target_Month", "Target_Label_Status",
        "Target_Report_Source", "Target_Source_URL"
    ]
    events = flood_prediction_data.loc[known_labels, event_columns].sort_values(
        ["Target_Year", "Target_Month", "District"]
    )
    st.markdown("#### Source-cited flood target months")
    st.dataframe(events, use_container_width=True, hide_index=True)

    if CANDIDATE_EVIDENCE_PATH.exists():
        with st.expander("Candidate non-flood evidence under review (excluded from training)"):
            candidates = pd.read_csv(CANDIDATE_EVIDENCE_PATH, low_memory=False)
            st.caption(
                "These are basin/gauge proxy candidates, not verified district-month "
                "non-flood labels. They are displayed for research review only."
            )
            st.dataframe(candidates, use_container_width=True, hide_index=True)

    if FLOOD_COMPARISON_PATH.exists():
        st.markdown("#### Six-model flood comparison")
        st.dataframe(
            pd.read_csv(FLOOD_COMPARISON_PATH),
            use_container_width=True,
            hide_index=True,
        )

elif page == "Rainfall Occurrence":
    st.subheader("Supporting model: rainfall occurrence")
    if models is None or metadata is None:
        st.warning("Your trained model files have not been added yet. Run the Colab notebook through its final save/download cell, then place `rainfall_all_six_models.joblib` and `rainfall_model_metadata.joblib` beside app.py. Until then, use Historical Analysis and Model Comparison to explore the data.")
        st.markdown("**Files needed for live predictions**")
        st.code("rainfall_all_six_models.joblib\nrainfall_model_metadata.joblib")
        st.stop()

    feature_names = metadata.get("features", [])
    if not feature_names:
        st.error("The model metadata does not contain the feature list.")
        st.stop()

    st.caption("Enter values that would genuinely be available at the time the forecast is issued. The application uses the same saved preprocessing pipeline as the trained models.")
    station_values = sorted(df["Station"].dropna().astype(str).unique()) if "Station" in df else []
    default_station = station_values[0] if station_values else ""
    with st.form("prediction_form"):
        col1,col2,col3 = st.columns(3)
        row = {}
        for col in feature_names:
            if col == "Station":
                row[col] = col1.selectbox("Weather station", station_values, index=0) if station_values else ""
            elif col == "Year":
                mn = int(df.Year.min()) if "Year" in df else 2022
                mx = max(int(df.Year.max()), mn) if "Year" in df else mn
                row[col] = col1.number_input("Forecast year", min_value=mn, max_value=mx+5, value=mx)
            elif col == "Month":
                row[col] = col1.selectbox("Month", list(range(1,13)), index=0)
            elif col in df.columns and (pd.api.types.is_numeric_dtype(df[col]) or pd.to_numeric(df[col], errors="coerce").notna().mean() > .8):
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                default = float(vals.median()) if len(vals) else 0.0
                if col in ["Cloud Coverage (Octs)", "Humidity", "Maximum_Temperature", "Minimum_Temperature", "Sunshine", "Windspeed", "Eto", "PET", "Pressure", "WindGustSpeed"]:
                    target_col = col2
                else:
                    target_col = col3
                row[col] = target_col.number_input(col.replace("_"," "), value=default, format="%.3f")
            elif col in df.columns:
                vals = sorted(df[col].dropna().astype(str).unique().tolist())
                default = vals[0] if vals else ""
                row[col] = col3.selectbox(col.replace("_"," "), vals, index=0) if vals else ""
            else:
                row[col] = ""

        ensemble_name = "Ensemble (Merge All 6 Models)"
        model_options = list(models.keys()) + [ensemble_name]
        chosen_model = st.selectbox("Prediction model", model_options, index=0)
        submitted = st.form_submit_button("🌧️ Predict rainfall", use_container_width=True)

    
    if submitted:
        try:
            input_df = pd.DataFrame(
                [{c: row.get(c) for c in feature_names}],
                columns=feature_names
            )

            ensemble_name = "Ensemble (Merge All 6 Models)"
            results = []

            # Get individual results from all six models
            for name, model in models.items():
                model_prob = float(model.predict_proba(input_df)[:, 1][0])
                model_threshold = float(
                    metadata.get("thresholds", {}).get(name, 0.5)
                )
                model_pred = int(model_prob >= model_threshold)

                results.append({
                    "Model": name,
                    "Predicted Result": (
                        "Rain expected" if model_pred else "No rain expected"
                    ),
                    "Rain Probability (%)": round(model_prob * 100, 2),
                    "Decision Threshold (%)": round(model_threshold * 100, 2)
                })

            results_df = pd.DataFrame(results)

            # Calculate ensemble average
            probabilities = results_df["Rain Probability (%)"].to_numpy()
            min_prob = float(np.min(probabilities))
            max_prob = float(np.max(probabilities))
            avg_prob = float(np.mean(probabilities))

            if chosen_model == ensemble_name:
                prob = avg_prob / 100
                threshold = float(metadata.get("ensemble_threshold", 0.5))
                pred = int(prob >= threshold)

                st.markdown("### Merged Ensemble Prediction")

                left, right = st.columns(2)
                with left:
                    st.metric(
                        "Final predicted class",
                        "Rain expected" if pred else "No rain expected"
                    )
                with right:
                    st.metric(
                        "Average rain probability",
                        f"{avg_prob:.2f}%"
                    )

                st.progress(min(max(prob, 0), 1))

                st.markdown("### Six-model comparison")
                st.dataframe(
                    results_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.markdown("### Ensemble probability summary")

                c1, c2, c3 = st.columns(3)
                c1.metric("Minimum probability", f"{min_prob:.2f}%")
                c2.metric("Maximum probability", f"{max_prob:.2f}%")
                c3.metric("Average probability", f"{avg_prob:.2f}%")

                st.caption(
                    f"Probability range: {min_prob:.2f}% – {max_prob:.2f}%"
                )
                st.caption(
                    f"Ensemble decision threshold: {threshold:.3f}"
                )

            else:
                selected = results_df[results_df["Model"] == chosen_model].iloc[0]
                prob = float(selected["Rain Probability (%)"]) / 100
                threshold = float(
                    metadata.get("thresholds", {}).get(chosen_model, 0.5)
                )
                pred = int(prob >= threshold)

                left, right = st.columns(2)
                with left:
                    st.metric(
                        "Predicted class",
                        "Rain expected" if pred else "No rain expected"
                    )
                with right:
                    st.metric(
                        "Estimated probability of rain",
                        f"{prob:.1%}"
                    )

                st.progress(min(max(prob, 0), 1))
                st.caption(
                    f"Decision threshold: {threshold:.3f} "
                    "(selected on validation data, not the test set)."
                )

            st.warning(
                "This is a model estimate for research demonstration, "
                "not an official weather warning or operational forecast."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.caption(
                "Check that all model artifacts were created by the "
                "matching notebook and that required Python packages are installed."
            )


            if chosen_model == ensemble_name:
                # Average the six models' predicted probabilities.
                probabilities = [
                    float(model.predict_proba(input_df)[:, 1][0])
                    for model in models.values()
                ]
                prob = float(np.mean(probabilities))
                # 0.5 is a neutral default; no ensemble-specific
                # validation threshold is stored in the supplied metadata.
                threshold = float(metadata.get("ensemble_threshold", 0.5))
            else:
                model = models[chosen_model]
                prob = float(model.predict_proba(input_df)[:, 1][0])
                threshold = float(
                    metadata.get("thresholds", {}).get(chosen_model, 0.5)
                )

            pred = int(prob >= threshold)
            left,right = st.columns(2)
            with left:
                st.metric("Predicted class", "Rain expected" if pred else "No rain expected")
            with right:
                st.metric("Estimated probability of rain", f"{prob:.1%}")
            st.progress(min(max(prob,0),1))
            st.caption(f"Decision threshold: {threshold:.3f} (selected on validation data, not the test set).")
            if chosen_model == ensemble_name and "ensemble_threshold" not in metadata:
                st.caption("The merged model uses a default 0.500 threshold because an ensemble-specific validation threshold is not stored.")
            st.warning("This is a model estimate for research demonstration, not an official weather warning or operational forecast.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.caption("Check that all model artifacts were created by the matching notebook and that required Python packages are installed.")

elif page == "Model Comparison":
    st.subheader("Supporting rainfall-model comparison")
    st.caption("These metrics evaluate Rainfall_In_Future, not district flood occurrence.")
    if not COMPARISON_PATH.exists():
        st.warning("Comparison results are not present yet. Run the Colab notebook and copy `rainfall_six_model_comparison.csv` into this app folder.")
    else:
        comp = pd.read_csv(COMPARISON_PATH)
        st.dataframe(comp, use_container_width=True, hide_index=True)
        metric_candidates = [c for c in ["Accuracy","Precision","Recall","F1 Score","ROC-AUC","PR-AUC","Balanced Accuracy","Specificity"] if c in comp]
        if metric_candidates and "Model" in comp:
            metric = st.selectbox("Metric to visualize", metric_candidates, index=metric_candidates.index("F1 Score") if "F1 Score" in metric_candidates else 0)
            fig = px.bar(comp.sort_values(metric, ascending=False), x="Model", y=metric,
                         color=metric, color_continuous_scale="Blues", template="plotly_white")
            fig.update_layout(
                height=420, showlegend=False, template="plotly_white",
                paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                font=dict(color="#172b45")
            )
            st.plotly_chart(fig, use_container_width=True, theme=None)
        st.download_button("Download comparison CSV", comp.to_csv(index=False).encode(), "rainfall_six_model_comparison.csv", "text/csv")
    if THRESHOLD_PATH.exists():
        with st.expander("Validation-selected thresholds"):
            st.dataframe(pd.read_csv(THRESHOLD_PATH), use_container_width=True, hide_index=True)
    if TUNING_PATH.exists():
        with st.expander("Chronological tuning results"):
            st.dataframe(pd.read_csv(TUNING_PATH), use_container_width=True, hide_index=True)

elif page == "Historical Analysis":
    st.subheader("Explore historical meteorological records")
    numeric_cols = [c for c in ["Total_Rainfall_(mm)","Humidity","Maximum_Temperature","Minimum_Temperature","Sunshine","Windspeed","Pressure"] if c in df.columns]
    col1,col2 = st.columns(2)
    if "Station" in df:
        stations = ["All stations"] + sorted(df.Station.dropna().astype(str).unique().tolist())
        selected_station = col1.selectbox("Station", stations)
    else:
        selected_station = "All stations"
    if "Year" in df:
        y0,y1 = int(df.Year.min()),int(df.Year.max())
        year_range = col2.slider("Year range", y0, y1, (max(y0,y1-20),y1))
        view = df[df.Year.between(year_range[0],year_range[1])].copy()
    else:
        view = df.copy()
    if selected_station != "All stations" and "Station" in view:
        view = view[view.Station.astype(str)==selected_station]
    if numeric_cols:
        metric = st.selectbox("Variable", numeric_cols)
        view[metric] = pd.to_numeric(view[metric], errors="coerce")
        if "Year" in view:
            trend = view.groupby("Year",as_index=False)[metric].mean()
            fig = px.line(trend,x="Year",y=metric,markers=True,template="plotly_white",
                          title=f"Average {metric} by year")
            fig.update_traces(line_color="#1686a7")
            fig.update_layout(
                template="plotly_white", paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff", font=dict(color="#172b45")
            )
            st.plotly_chart(fig,use_container_width=True, theme=None)
        if "Month" in view:
            monthly = view.groupby("Month",as_index=False)[metric].mean()
            fig = px.bar(monthly,x="Month",y=metric,template="plotly_white",title=f"Monthly pattern: {metric}")
            fig.update_layout(
                template="plotly_white", paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff", font=dict(color="#172b45")
            )
            st.plotly_chart(fig,use_container_width=True, theme=None)
    if len(labeled):
        st.markdown("#### Supporting rainfall labels by year")
        labels_view = labeled.copy()
        if "Year" in labels_view:
            labels_view = labels_view[labels_view.Year.between(year_range[0],year_range[1])] if "year_range" in locals() else labels_view
            yearly = labels_view.groupby("Year")[target].mean().reset_index(name="Share labeled Yes")
            fig = px.line(yearly,x="Year",y="Share labeled Yes",template="plotly_white",markers=True)
            fig.update_layout(
                template="plotly_white", paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff", font=dict(color="#172b45")
            )
            st.plotly_chart(fig,use_container_width=True, theme=None)
    st.markdown("#### Sample records")
    st.dataframe(view.head(300),use_container_width=True,hide_index=True)
    st.caption("The charts summarize records in the supplied CSV. They are descriptive, not model forecasts.")

else:
    st.subheader("About this research application")
    st.markdown("""
**Flood research target:** district-level flood occurrence in the following month, using completed-month district rainfall and weather observations as predictors.

**Flood evidence:** source-cited district-month reports in `flood_event_evidence_reviewed.csv`. Current reviewed evidence provides documented positives but no verified non-flood months. Unknown labels are preserved and excluded; a flood classifier must not be trained until both classes have adequate, defensible coverage.

**Supporting rainfall model:** the six saved models predict `Rainfall_In_Future` (Yes/No). Their predictions and scores are not flood predictions.

**Flood model plan:** after reviewed positive and verified non-flood labels are available, `train_district_flood_models.py` compares Random Forest, Decision Tree, XGBoost, CatBoost, LightGBM, and Extra Trees.

**Current status:** the flood target dataset is prepared for a one-month horizon. It includes 27 reviewed positive target months (22 Reported and 5 Preliminary), zero verified negatives, and 24,473 unknown targets. The annual river-peak file is not district-month aligned and is not used as a predictor.

**Important limitations:** this is a research prototype, not an operational warning system. Confirm that input data is available before each forecast issue time, validate the forecast horizon, obtain complete flood and non-flood labels, and keep final test years untouched.
""")
    st.info("Do not present the rainfall-occurrence model as a flood classifier or as an official Bangladesh flood warning.")

st.divider()
st.caption("Bangladesh District Flood Prediction · Academic research prototype")
