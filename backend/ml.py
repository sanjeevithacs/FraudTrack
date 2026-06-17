import json
import re
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
from joblib import dump, load
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "fraud_model.joblib"
META_PATH = MODEL_DIR / "model_meta.json"


FEATURE_COLUMNS = [
    # Numeric signals
    "months_as_customer",
    "age",
    "policy_deductable",
    "policy_annual_premium",
    "umbrella_limit",
    "capital_gains",
    "capital_loss",
    "incident_hour_of_the_day",
    "number_of_vehicles_involved",
    "bodily_injuries",
    "witnesses",
    "total_claim_amount",
    "injury_claim",
    "property_claim",
    "vehicle_claim",
    "auto_year",
    "incident_month",
    "incident_year",
    # Categorical signals
    "policy_state",
    "policy_csl",
    "insured_sex",
    "insured_education_level",
    "insured_occupation",
    "insured_hobbies",
    "insured_relationship",
    "incident_type",
    "collision_type",
    "incident_severity",
    "authorities_contacted",
    "incident_state",
    "incident_city",
    "property_damage",
    "police_report_available",
    "auto_make",
    "auto_model",
]
TARGET_COLUMN = "fraud_reported"

REQUIRED_INPUT_COLUMNS = [
    "months_as_customer",
    "age",
    "policy_state",
    "policy_csl",
    "policy_deductable",
    "policy_annual_premium",
    "umbrella_limit",
    "insured_sex",
    "insured_education_level",
    "insured_occupation",
    "insured_hobbies",
    "insured_relationship",
    "capital_gains",
    "capital_loss",
    "incident_date",
    "incident_type",
    "collision_type",
    "incident_severity",
    "authorities_contacted",
    "incident_state",
    "incident_city",
    "incident_hour_of_the_day",
    "number_of_vehicles_involved",
    "property_damage",
    "bodily_injuries",
    "witnesses",
    "police_report_available",
    "total_claim_amount",
    "injury_claim",
    "property_claim",
    "vehicle_claim",
    "auto_make",
    "auto_model",
    "auto_year",
]


def normalize_column_name(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", name.strip().lower())
    return cleaned.strip("_")


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    df = pd.read_csv(dataset_path)
    df.columns = [normalize_column_name(col) for col in df.columns]
    return df


def preprocess_data(df: pd.DataFrame):
    df = df.copy()

    df["incident_date"] = pd.to_datetime(df.get("incident_date"), errors="coerce")
    df["incident_month"] = df["incident_date"].dt.month
    df["incident_year"] = df["incident_date"].dt.year
    df = df.drop(columns=["incident_date"], errors="ignore")

    numeric_features = [
        "months_as_customer",
        "age",
        "policy_deductable",
        "policy_annual_premium",
        "umbrella_limit",
        "capital_gains",
        "capital_loss",
        "incident_hour_of_the_day",
        "number_of_vehicles_involved",
        "bodily_injuries",
        "witnesses",
        "total_claim_amount",
        "injury_claim",
        "property_claim",
        "vehicle_claim",
        "auto_year",
        "incident_month",
        "incident_year",
    ]
    categorical_features = [
        "policy_state",
        "policy_csl",
        "insured_sex",
        "insured_education_level",
        "insured_occupation",
        "insured_hobbies",
        "insured_relationship",
        "incident_type",
        "collision_type",
        "incident_severity",
        "authorities_contacted",
        "incident_state",
        "incident_city",
        "property_damage",
        "police_report_available",
        "auto_make",
        "auto_model",
    ]

    for col in numeric_features:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")

    X = df[numeric_features + categorical_features]
    y = (
        df[TARGET_COLUMN]
        .replace({"Y": 1, "N": 0, "YES": 1, "NO": 0})
        .pipe(pd.to_numeric, errors="coerce")
        .fillna(0)
        .astype(int)
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    feature_columns = numeric_features + categorical_features
    return X, y, preprocessor, feature_columns


def train_model(dataset_path: Path = None):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if dataset_path is None:
        dataset_path = DATASET_DIR / "dataset.csv"

    df = load_dataset(dataset_path)
    X, y, preprocessor, feature_columns = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=500),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
    }

    results = {}
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        results[name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "precision": float(precision_score(y_test, preds)),
            "recall": float(recall_score(y_test, preds)),
            "f1": float(f1_score(y_test, preds)),
        }

        if results[name]["f1"] > best_f1:
            best_f1 = results[name]["f1"]
            best_model_name = name
            best_pipeline = pipeline

    dump(best_pipeline, MODEL_PATH)

    feature_importance = extract_feature_importance(best_pipeline)

    meta = {
        "trained_at": datetime.utcnow().isoformat(),
        "best_model": best_model_name,
        "metrics": results,
        "feature_importance": feature_importance,
        "feature_columns": feature_columns,
    }

    META_PATH.write_text(json.dumps(meta, indent=2))
    return best_pipeline, meta


def load_or_train(dataset_path: Path = None):
    if MODEL_PATH.exists() and META_PATH.exists():
        return load(MODEL_PATH), json.loads(META_PATH.read_text())
    return train_model(dataset_path)


def transform_single_input(input_dict: dict):
    df = pd.DataFrame([input_dict])
    df.columns = [normalize_column_name(col) for col in df.columns]

    if "incident_date" in df.columns:
        df["incident_date"] = pd.to_datetime(df["incident_date"], errors="coerce")
        df["incident_month"] = df["incident_date"].dt.month
        df["incident_year"] = df["incident_date"].dt.year
        df = df.drop(columns=["incident_date"], errors="ignore")
    else:
        df["incident_month"] = np.nan
        df["incident_year"] = np.nan

    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df[FEATURE_COLUMNS]


def predict_claim(model, input_dict: dict):
    processed = transform_single_input(input_dict)
    probability = float(model.predict_proba(processed)[0][1])
    label = "Fraudulent" if probability >= 0.5 else "Genuine"
    explanation = build_explanation(input_dict, probability)
    return label, probability, explanation


def extract_feature_importance(model_pipeline: Pipeline):
    model = model_pipeline.named_steps["model"]
    preprocessor = model_pipeline.named_steps["preprocessor"]

    if not hasattr(model, "feature_importances_"):
        return []

    feature_names = list(preprocessor.get_feature_names_out())
    importances = model.feature_importances_

    pairs = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )
    top_pairs = pairs[:12]

    return [{"feature": name, "importance": float(score)} for name, score in top_pairs]


def build_explanation(input_dict: dict, probability: float):
    reasons = []
    total_claim = float(input_dict.get("total_claim_amount", 0) or 0)
    incident_severity = str(input_dict.get("incident_severity", "")).lower()
    incident_type = str(input_dict.get("incident_type", "")).lower()
    vehicles_involved = float(input_dict.get("number_of_vehicles_involved", 0) or 0)

    if total_claim >= 25000:
        reasons.append("High total claim amount compared to typical cases.")
    if incident_severity in ["major damage", "total loss"]:
        reasons.append("Incident severity indicates major damage.")
    if incident_type in ["vehicle theft", "theft", "fire"]:
        reasons.append("Incident type is commonly associated with fraud.")
    if vehicles_involved >= 3:
        reasons.append("Multiple vehicles involved can increase claim complexity.")
    if probability >= 0.8:
        reasons.append("Overall model confidence is very high.")

    if not reasons:
        reasons.append("No strong risk signals detected from the inputs.")

    return " ".join(reasons)
