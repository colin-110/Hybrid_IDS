from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import joblib
import numpy as np

from hybrid_ids import classify_alert
from utils import ANOMALY_MODEL_PATH, PREPROCESSOR_PATH, SUPERVISED_MODEL_PATH, load_unsw_datasets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay UNSW-NB15 rows through the trained models to test OK/MEDIUM/HIGH paths."
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=300,
        help="Max rows per label to evaluate from the UNSW testing split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    classifier = joblib.load(SUPERVISED_MODEL_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)

    _, _, x_test, y_test = load_unsw_datasets()
    rng = np.random.default_rng(args.seed)

    indices_by_label: dict[str, np.ndarray] = {}
    for label in sorted(set(y_test.astype(str))):
        idx = np.flatnonzero((y_test.astype(str).to_numpy() == label))
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        indices_by_label[label] = idx[: max(1, min(args.per_class, len(idx)))]

    severity_counts = Counter()
    label_to_severity = defaultdict(Counter)
    label_to_predicted = defaultdict(Counter)

    for true_label, indices in indices_by_label.items():
        features = x_test.iloc[indices]
        transformed = preprocessor.transform(features)

        predicted_labels = classifier.predict(transformed).astype(str)
        anomaly_flags = anomaly_model.predict(transformed).astype(int)

        for predicted, anomaly_flag in zip(predicted_labels, anomaly_flags):
            severity, _ = classify_alert(predicted, int(anomaly_flag))
            severity_counts[severity] += 1
            label_to_severity[true_label][severity] += 1
            label_to_predicted[true_label][predicted] += 1

    total = sum(severity_counts.values())
    print("Replay test complete.")
    print(f"Rows evaluated: {total}")
    print("Overall severity counts:")
    for sev in ["HIGH", "MEDIUM", "OK"]:
        print(f"- {sev}: {severity_counts.get(sev, 0)}")

    print("\nPer-label severity counts (sampled):")
    for true_label in sorted(label_to_severity.keys()):
        counts = label_to_severity[true_label]
        print(f"- {true_label}: HIGH={counts.get('HIGH', 0)} MEDIUM={counts.get('MEDIUM', 0)} OK={counts.get('OK', 0)}")

    print("\nTop predicted labels per true label (sampled):")
    for true_label in sorted(label_to_predicted.keys()):
        top = label_to_predicted[true_label].most_common(3)
        top_str = ", ".join([f"{name}({count})" for name, count in top])
        print(f"- {true_label}: {top_str}")


if __name__ == "__main__":
    main()

