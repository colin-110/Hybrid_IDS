from __future__ import annotations

import json
import time
from dataclasses import dataclass

import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from utils import (
    ANOMALY_MODEL_PATH,
    PREPROCESSOR_PATH,
    SUPERVISED_MODEL_PATH,
    TRAINING_REPORT_PATH,
    create_preprocessor,
    dataset_profile,
    ensure_project_structure,
    load_unsw_datasets,
    normal_only_mask,
    save_metadata,
    summarize_report,
)


@dataclass
class TrainingArtifacts:
    supervised_classes: list[str]
    anomaly_contamination: float
    report: dict
    dataset_summary: dict


def save_confusion_matrix(y_test, predictions, labels):
    cm = confusion_matrix(y_test, predictions, labels=labels)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()


def train_models(random_state: int = 42) -> TrainingArtifacts:
    ensure_project_structure()

    x_train, y_train, x_test, y_test = load_unsw_datasets()

    train_summary = dataset_profile(x_train, y_train)
    test_summary = dataset_profile(x_test, y_test)

    preprocessor = create_preprocessor()

    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced_subsample",
    )

    start_train = time.time()
    classifier.fit(x_train_processed, y_train)
    end_train = time.time()

    normal_train_mask = normal_only_mask(y_train)

    anomaly_model = IsolationForest(
        n_estimators=250,
        contamination=0.03,
        random_state=random_state,
        n_jobs=-1,
    )

    anomaly_model.fit(x_train_processed[normal_train_mask.to_numpy()])

    start_test = time.time()
    predictions = classifier.predict(x_test_processed)
    end_test = time.time()

    # ORIGINAL REPORT
    report = summarize_report(y_test, predictions)

    # EXTRA METRICS ONLY
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted")
    recall = recall_score(y_test, predictions, average="weighted")
    f1 = f1_score(y_test, predictions, average="weighted")

    # Add metrics into report
    report["accuracy"] = accuracy
    report["precision"] = precision
    report["recall"] = recall
    report["f1_score"] = f1
    report["training_time_seconds"] = round(end_train - start_train, 3)
    report["inference_time_seconds"] = round(end_test - start_test, 3)
    report["classification_report"] = classification_report(
        y_test,
        predictions,
        output_dict=True
    )

    # Save confusion matrix image
    save_confusion_matrix(
        y_test,
        predictions,
        classifier.classes_.tolist()
    )

    # SAVE ORIGINAL FILES
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(classifier, SUPERVISED_MODEL_PATH)
    joblib.dump(anomaly_model, ANOMALY_MODEL_PATH)

    metadata = {
        "feature_columns": list(x_train.columns),
        "categorical_features": ["proto", "service"],
        "numeric_features": [
            column for column in x_train.columns
            if column not in {"proto", "service"}
        ],
        "supervised_classes": classifier.classes_.tolist(),
        "anomaly_contamination": 0.03,
        "training_rows": int(len(x_train)),
        "testing_rows": int(len(x_test)),
        "training_summary": train_summary,
        "testing_summary": test_summary,
    }

    save_metadata(metadata)

    TRAINING_REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    return TrainingArtifacts(
        supervised_classes=classifier.classes_.tolist(),
        anomaly_contamination=0.03,
        report=report,
        dataset_summary={
            "training": train_summary,
            "testing": test_summary,
        },
    )


def main() -> None:
    artifacts = train_models()

    accuracy = artifacts.report.get("accuracy", 0.0)
    precision = artifacts.report.get("precision", 0.0)
    recall = artifacts.report.get("recall", 0.0)
    f1 = artifacts.report.get("f1_score", 0.0)

    print("Training complete.")
    print(f"Saved supervised model to: {SUPERVISED_MODEL_PATH}")
    print(f"Saved anomaly model to: {ANOMALY_MODEL_PATH}")
    print(f"Saved preprocessor to: {PREPROCESSOR_PATH}")

    print()
    print("Evaluation Metrics")
    print("-------------------")
    print(f"Accuracy   : {accuracy:.4f}")
    print(f"Precision  : {precision:.4f}")
    print(f"Recall     : {recall:.4f}")
    print(f"F1 Score   : {f1:.4f}")

    print()
    print("Saved Graphs")
    print("-------------------")
    print("confusion_matrix.png")

    print()
    print(f"Known classes: {', '.join(artifacts.supervised_classes)}")
    print(
        f"Training rows: "
        f"{artifacts.dataset_summary['training']['row_count']}"
    )
    print(
        f"Testing rows: "
        f"{artifacts.dataset_summary['testing']['row_count']}"
    )

    print(
        "Live feature schema: "
        + ", ".join(
            artifacts.dataset_summary["training"]["feature_columns"]
        )
    )


if __name__ == "__main__":
    main()