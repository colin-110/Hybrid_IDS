from __future__ import annotations

import argparse
import time
from datetime import datetime

import joblib

from live_monitor import LiveFeatureMonitor
from trainer import train_models
from utils import (
    ALERT_LOG_PATH,
    ANOMALY_MODEL_PATH,
    PREPROCESSOR_PATH,
    SUPERVISED_MODEL_PATH,
    append_alert_log,
    ensure_project_structure,
    load_metadata,
    load_unsw_datasets,
)


def ensure_models() -> None:
    required_files = [SUPERVISED_MODEL_PATH, ANOMALY_MODEL_PATH, PREPROCESSOR_PATH]
    if all(path.exists() for path in required_files):
        return

    print("Model files not found. Starting offline training first...")
    train_models()


def classify_alert(predicted_label: str, anomaly_flag: int) -> tuple[str, str]:
    if predicted_label.lower() != "normal":
        return "HIGH", f"{predicted_label} attack suspected"
    if anomaly_flag == -1:
        return "MEDIUM", "Behavioral anomaly detected"
    return "OK", "Normal traffic"


def safe_print(message: str) -> bool:
    try:
        print(message)
        return True
    except OSError:
        return False


def main(poll_interval: float = 3.0, max_iterations: int | None = None) -> None:
    ensure_project_structure()
    ensure_models()

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    classifier = joblib.load(SUPERVISED_MODEL_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)
    metadata = load_metadata()

    monitor = LiveFeatureMonitor()
    if not safe_print("Hybrid IDS Running..."):
        return
    safe_print("Mode: offline-trained UNSW-NB15 model + live Windows traffic scoring")
    safe_print(f"Polling every {poll_interval:.1f} seconds")
    safe_print(f"Alert log: {ALERT_LOG_PATH}")
    safe_print(f"Known supervised classes: {', '.join(metadata['supervised_classes'])}")
    safe_print("Live feature schema: " + ", ".join(metadata["feature_columns"]))

    iterations = 0
    while True:
        try:
            time.sleep(poll_interval)
            live_frame = monitor.collect_features(interval_seconds=poll_interval)
            transformed = preprocessor.transform(live_frame)

            predicted_label = str(classifier.predict(transformed)[0])
            anomaly_flag = int(anomaly_model.predict(transformed)[0])
            confidence = float(classifier.predict_proba(transformed)[0].max())
            anomaly_score = float(anomaly_model.decision_function(transformed)[0])
            severity, message = classify_alert(predicted_label, anomaly_flag)
            feature_view = live_frame.iloc[0]

            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if not safe_print(
                f"[{timestamp}] [{severity}] {message} | "
                f"proto={feature_view['proto']} service={feature_view['service']} "
                f"rate={feature_view['rate']:.2f} conn={int(feature_view['connection_count'])} "
                f"est={int(feature_view['established_connection_count'])} "
                f"conf={confidence:.3f} anomaly_score={anomaly_score:.4f}"
            ):
                break

            append_alert_log(
                {
                    "timestamp": timestamp,
                    "severity": severity,
                    "prediction": predicted_label,
                    "confidence": round(confidence, 6),
                    "anomaly_flag": anomaly_flag,
                    "anomaly_score": round(anomaly_score, 6),
                    "source": "live",
                    "true_label": "",
                    **live_frame.iloc[0].to_dict(),
                }
            )
            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                safe_print("Reached requested iteration limit. Stopping Hybrid IDS.")
                break
        except KeyboardInterrupt:
            safe_print("\nStopping Hybrid IDS.")
            break


def run_demo(
    demo_label: str,
    interval_seconds: float,
    max_iterations: int,
) -> None:
    ensure_project_structure()
    ensure_models()

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    classifier = joblib.load(SUPERVISED_MODEL_PATH)
    anomaly_model = joblib.load(ANOMALY_MODEL_PATH)

    _, _, x_test, y_test = load_unsw_datasets()
    target = demo_label.strip().lower()
    mask = y_test.astype(str).str.lower() == target
    demo_rows = x_test.loc[mask]
    demo_labels = y_test.loc[mask].astype(str)
    if demo_rows.empty:
        raise SystemExit(
            f"No rows found for demo label '{demo_label}'. "
            "Try: Normal, Generic, Exploits, Reconnaissance, DoS, Fuzzers, Analysis, Backdoors, Shellcode, Worms."
        )

    safe_print("Hybrid IDS DEMO mode (safe replay from UNSW-NB15 testing split)")
    safe_print(f"Demo label: {demo_label} | rows available: {len(demo_rows)}")
    safe_print(f"Emitting {max_iterations} events every {interval_seconds:.1f}s")

    for i in range(max_iterations):
        features = demo_rows.iloc[[i % len(demo_rows)]]
        true_label = str(demo_labels.iloc[i % len(demo_labels)])
        transformed = preprocessor.transform(features)

        predicted_label = str(classifier.predict(transformed)[0])
        anomaly_flag = int(anomaly_model.predict(transformed)[0])
        confidence = float(classifier.predict_proba(transformed)[0].max())
        anomaly_score = float(anomaly_model.decision_function(transformed)[0])

        severity, message = classify_alert(predicted_label, anomaly_flag)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        row = features.iloc[0]

        safe_print(
            f"[{timestamp}] [DEMO] [{severity}] {message} | true={true_label} pred={predicted_label} "
            f"conf={confidence:.3f} anomaly_score={anomaly_score:.4f} "
            f"proto={row.get('proto')} service={row.get('service')} rate={float(row.get('rate', 0.0)):.2f}"
        )

        append_alert_log(
            {
                "timestamp": timestamp,
                "severity": severity,
                "prediction": predicted_label,
                "confidence": round(confidence, 6),
                "anomaly_flag": anomaly_flag,
                "anomaly_score": round(anomaly_score, 6),
                "source": "demo",
                "true_label": true_label,
                **features.iloc[0].to_dict(),
            }
        )
        time.sleep(max(0.1, interval_seconds))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Hybrid IDS live monitor.")
    parser.add_argument(
        "--interval",
        type=float,
        default=3.0,
        help="Polling interval in seconds for live feature extraction.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Optional number of polling iterations before exiting.",
    )
    parser.add_argument(
        "--demo-label",
        type=str,
        default=None,
        help="Run safe DEMO mode by replaying UNSW testing rows for this label (e.g. Reconnaissance, DoS).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.demo_label:
        run_demo(
            demo_label=args.demo_label,
            interval_seconds=args.interval,
            max_iterations=int(args.max_iterations or 10),
        )
    else:
        main(poll_interval=args.interval, max_iterations=args.max_iterations)
