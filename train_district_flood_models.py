from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "district_monthly_flood_prediction_dataset.csv"
MODEL_PATH = APP_DIR / "district_flood_all_six_models.joblib"
METRICS_PATH = APP_DIR / "district_flood_six_model_comparison.csv"
METADATA_PATH = APP_DIR / "district_flood_model_metadata.joblib"

FEATURE_COLUMNS = [
    "District",
    "Target_Year",
    "Target_Month",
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
    "Mean_Rainfall_mm_Lag_1_Month",
    "Mean_Rainfall_mm_Lag_2_Month",
    "Max_Rainfall_mm_Lag_1_Month",
    "Max_Rainfall_mm_Lag_2_Month",
]
NUMERIC_FEATURES = FEATURE_COLUMNS[1:]
CONFIRMED_LABEL_STATUSES = {"Reported", "Verified non-flood"}


def chronological_splits(
    labeled: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    years = np.sort(labeled["Target_Year"].unique())
    if len(years) < 10:
        raise ValueError(
            "At least 10 labeled target years are required for chronological "
            f"train/validation/test splits; found {len(years)}."
        )

    train_end = int(np.floor(len(years) * 0.70))
    validation_end = int(np.floor(len(years) * 0.85))
    train_years = years[:train_end]
    validation_years = years[train_end:validation_end]
    test_years = years[validation_end:]

    splits = (
        labeled[labeled["Target_Year"].isin(train_years)].copy(),
        labeled[labeled["Target_Year"].isin(validation_years)].copy(),
        labeled[labeled["Target_Year"].isin(test_years)].copy(),
    )
    for name, split in zip(("train", "validation", "test"), splits):
        if split.empty or split["Flood_Next_Month"].nunique() != 2:
            class_counts = split["Flood_Next_Month"].value_counts().to_dict()
            raise ValueError(
                f"The chronological {name} split must contain both flood "
                f"classes; class counts are {class_counts}."
            )
    return splits


def choose_balanced_threshold(
    labels: pd.Series, probabilities: np.ndarray
) -> dict[str, float]:
    candidates = []
    for threshold in np.linspace(0.05, 0.95, 91):
        predictions = (probabilities >= threshold).astype(int)
        precision = precision_score(labels, predictions, zero_division=0)
        recall = recall_score(labels, predictions, zero_division=0)
        f1 = f1_score(labels, predictions, zero_division=0)
        balanced_accuracy = balanced_accuracy_score(labels, predictions)
        candidates.append(
            (threshold, precision, recall, f1, balanced_accuracy)
        )
    best = max(candidates, key=lambda row: ((row[3] + row[4]) / 2, row[3], row[4]))
    return {
        "threshold": float(best[0]),
        "validation_precision": float(best[1]),
        "validation_recall": float(best[2]),
        "validation_f1": float(best[3]),
        "validation_balanced_accuracy": float(best[4]),
    }


def make_preprocessor() -> ColumnTransformer:
    district_preprocessing = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_preprocessing = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            )
        ]
    )
    return ColumnTransformer(
        [
            ("district", district_preprocessing, ["District"]),
            ("numeric", numeric_preprocessing, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def make_estimators(positive_weight: float) -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=4,
            min_samples_leaf=5,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            scale_pos_weight=positive_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300,
            depth=5,
            learning_rate=0.05,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            allow_writing_files=False,
            thread_count=-1,
            verbose=0,
            random_seed=42,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            class_weight="balanced",
            verbosity=-1,
            n_jobs=-1,
            random_state=42,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
    }


def evaluate(
    model: Pipeline, data: pd.DataFrame, threshold: float
) -> dict[str, float | int]:
    features = data[FEATURE_COLUMNS]
    labels = data["Flood_Next_Month"].astype(int)
    class_index = list(model.classes_).index(1)
    probabilities = model.predict_proba(features)[:, class_index]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "Threshold": threshold,
        "Accuracy": accuracy_score(labels, predictions),
        "Precision": precision_score(labels, predictions, zero_division=0),
        "Recall": recall_score(labels, predictions, zero_division=0),
        "F1": f1_score(labels, predictions, zero_division=0),
        "Balanced_Accuracy": balanced_accuracy_score(labels, predictions),
        "PR_AUC": average_precision_score(labels, probabilities),
        "ROC_AUC": roc_auc_score(labels, probabilities),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def train_models(
    data: pd.DataFrame,
) -> tuple[dict[str, Pipeline], pd.DataFrame, dict[str, list[int] | str]]:
    missing_columns = set(
        FEATURE_COLUMNS + ["Flood_Next_Month", "Target_Label_Status"]
    ) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Flood dataset is missing columns: {sorted(missing_columns)}")

    target = pd.to_numeric(data["Flood_Next_Month"], errors="coerce")
    confirmed = data["Target_Label_Status"].isin(CONFIRMED_LABEL_STATUSES)
    labeled = data.loc[
        confirmed & target.notna(), FEATURE_COLUMNS + ["Flood_Next_Month"]
    ].copy()
    labeled["Flood_Next_Month"] = target.loc[labeled.index].astype(int)

    positive_count = int(labeled["Flood_Next_Month"].eq(1).sum())
    negative_count = int(labeled["Flood_Next_Month"].eq(0).sum())
    if labeled["Flood_Next_Month"].nunique() != 2:
        raise ValueError(
            "Cannot compare the six flood classifiers: found "
            f"{positive_count} confirmed flood labels and {negative_count} "
            "verified non-flood labels. Unknown and Preliminary rows are "
            "excluded; add source-verified examples of both classes."
        )

    train_data, validation_data, test_data = chronological_splits(labeled)
    positives = int(train_data["Flood_Next_Month"].sum())
    negatives = len(train_data) - positives
    estimators = make_estimators(negatives / positives)
    fitted_models = {}
    results = []

    for name, estimator in estimators.items():
        model = Pipeline(
            [
                ("preprocess", make_preprocessor()),
                ("classifier", estimator),
            ]
        )
        model.fit(
            train_data[FEATURE_COLUMNS],
            train_data["Flood_Next_Month"],
        )
        validation_probabilities = model.predict_proba(
            validation_data[FEATURE_COLUMNS]
        )[:, list(model.classes_).index(1)]
        threshold_info = choose_balanced_threshold(
            validation_data["Flood_Next_Month"],
            validation_probabilities,
        )

        development_data = pd.concat(
            [train_data, validation_data], ignore_index=True
        )
        model.fit(
            development_data[FEATURE_COLUMNS],
            development_data["Flood_Next_Month"],
        )
        result = {"Model": name, **threshold_info}
        result.update(
            evaluate(model, test_data, threshold_info["threshold"])
        )
        results.append(result)
        fitted_models[name] = model

    year_ranges = {
        "train_years": [
            int(train_data["Target_Year"].min()),
            int(train_data["Target_Year"].max()),
        ],
        "validation_years": [
            int(validation_data["Target_Year"].min()),
            int(validation_data["Target_Year"].max()),
        ],
        "test_years": [
            int(test_data["Target_Year"].min()),
            int(test_data["Target_Year"].max()),
        ],
    }
    return fitted_models, pd.DataFrame(results), year_ranges


def main() -> None:
    data = pd.read_csv(DATA_PATH, low_memory=False)
    models, comparison, year_ranges = train_models(data)
    comparison.to_csv(METRICS_PATH, index=False)
    joblib.dump(models, MODEL_PATH)
    joblib.dump(
        {
            "features": FEATURE_COLUMNS,
            "target": "Flood_Next_Month",
            "thresholds": dict(
                zip(comparison["Model"], comparison["Threshold"])
            ),
            **year_ranges,
        },
        METADATA_PATH,
    )
    print(f"Saved six flood models: {MODEL_PATH.name}")
    print(f"Saved comparison metrics: {METRICS_PATH.name}")
    print(f"Saved model metadata: {METADATA_PATH.name}")
    print(f"Chronological year ranges: {year_ranges}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
