from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

LIVE_FEATURE_COLUMNS = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "proto",
    "service",
    "connection_count",
    "established_connection_count",
]

NUMERIC_FEATURES = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "connection_count",
    "established_connection_count",
]

CATEGORICAL_FEATURES = ["proto", "service"]

RAW_TO_MODEL_FEATURES = {
    "dur": "dur",
    "spkts": "spkts",
    "dpkts": "dpkts",
    "sbytes": "sbytes",
    "dbytes": "dbytes",
    "rate": "rate",
    "proto": "proto",
    "service": "service",
    "ct_dst_ltm": "connection_count",
    "ct_srv_dst": "established_connection_count",
}

ALTERNATE_RAW_COLUMNS = {
    "ct_dst_ltm": ["ct_dst_ltm", "ct_dst_src_ltm", "ct_src_ltm"],
    "ct_srv_dst": ["ct_srv_dst", "ct_state_ttl", "ct_srv_src"],
}

SUPERVISED_MODEL_PATH = MODELS_DIR / "supervised_model.pkl"
ANOMALY_MODEL_PATH = MODELS_DIR / "anomaly_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
METADATA_PATH = MODELS_DIR / "metadata.json"
TRAINING_REPORT_PATH = MODELS_DIR / "training_report.json"
ALERT_LOG_PATH = LOGS_DIR / "alerts.csv"


def ensure_project_structure() -> None:
    for directory in (DATA_DIR, MODELS_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _resolve_columns(frame: pd.DataFrame) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for raw_name, target_name in RAW_TO_MODEL_FEATURES.items():
        candidates = ALTERNATE_RAW_COLUMNS.get(raw_name, [raw_name])
        match = next((column for column in candidates if column in frame.columns), None)
        if match is None:
            raise ValueError(
                f"Dataset is missing a required feature for '{target_name}'. "
                f"Tried columns: {', '.join(candidates)}"
            )
        resolved[raw_name] = match
    return resolved


def _prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    resolved = _resolve_columns(frame)
    prepared = pd.DataFrame(index=frame.index)
    for raw_name, source_name in resolved.items():
        prepared[RAW_TO_MODEL_FEATURES[raw_name]] = frame[source_name]

    for column in CATEGORICAL_FEATURES:
        prepared[column] = (
            prepared[column]
            .astype(str)
            .str.lower()
            .replace({"nan": "unknown", "-": "unknown", "": "unknown"})
        )
    for column in NUMERIC_FEATURES:
        prepared[column] = pd.to_numeric(prepared[column], errors="coerce")
    return prepared


def load_unsw_datasets(
    train_path: Path = TRAIN_FILE, test_path: Path = TEST_FILE
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    ensure_project_structure()
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "UNSW-NB15 split files were not found. Expected:\n"
            f"- {train_path}\n"
            f"- {test_path}"
        )

    train_frame = pd.read_csv(train_path, encoding="utf-8-sig")
    test_frame = pd.read_csv(test_path, encoding="utf-8-sig")

    x_train = _prepare_frame(train_frame)
    x_test = _prepare_frame(test_frame)

    y_train = build_labels(train_frame)
    y_test = build_labels(test_frame)
    return x_train, y_train, x_test, y_test


def build_labels(frame: pd.DataFrame) -> pd.Series:
    if "attack_cat" in frame.columns:
        labels = frame["attack_cat"].fillna("Normal").astype(str).str.strip()
        labels = labels.replace({"": "Attack", "nan": "Attack", "Backdoor": "Backdoors"})
    elif "label" in frame.columns:
        labels = frame["label"].map({0: "Normal", 1: "Attack"}).fillna("Attack")
    else:
        raise ValueError("Dataset must include either 'attack_cat' or 'label'.")

    if "label" in frame.columns:
        numeric_label = pd.to_numeric(frame["label"], errors="coerce").fillna(0).astype(int)
        labels = np.where(numeric_label == 0, "Normal", labels)

    return pd.Series(labels, index=frame.index, name="target")


def create_preprocessor() -> ColumnTransformer:
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def normal_only_mask(labels: pd.Series) -> pd.Series:
    return labels.astype(str).str.lower() == "normal"


def summarize_report(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    return json.loads(json.dumps(report))


def dataset_profile(features: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    label_counts = labels.astype(str).value_counts().sort_index()
    protocol_counts = features["proto"].astype(str).value_counts().head(10).sort_index()
    return {
        "row_count": int(len(features)),
        "feature_columns": list(features.columns),
        "label_distribution": {key: int(value) for key, value in label_counts.items()},
        "top_protocols": {key: int(value) for key, value in protocol_counts.items()},
    }


def save_metadata(metadata: dict[str, Any]) -> None:
    ensure_project_structure()
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def append_alert_log(record: dict[str, Any]) -> None:
    ensure_project_structure()
    frame = pd.DataFrame([record])
    if not ALERT_LOG_PATH.exists():
        frame.to_csv(ALERT_LOG_PATH, mode="w", index=False, header=True)
        return

    try:
        with ALERT_LOG_PATH.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            existing_header = next(reader, [])
    except Exception:
        existing_header = []

    if existing_header != list(frame.columns):
        frame.to_csv(ALERT_LOG_PATH, mode="w", index=False, header=True)
        return

    frame.to_csv(ALERT_LOG_PATH, mode="a", index=False, header=False)
