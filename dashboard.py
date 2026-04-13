from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "logs" / "alerts.csv"
META_PATH = BASE_DIR / "models" / "metadata.json"


def load_alerts(max_rows: int) -> pd.DataFrame:
    if not LOG_PATH.exists():
        return pd.DataFrame()
    frame = pd.read_csv(LOG_PATH)
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.sort_values("timestamp")
    if max_rows and len(frame) > max_rows:
        frame = frame.iloc[-max_rows:]
    return frame


def severity_badge(severity: str) -> str:
    value = str(severity).upper()
    if value == "HIGH":
        return "HIGH"
    if value == "MEDIUM":
        return "MEDIUM"
    return "OK"


st.set_page_config(page_title="Hybrid IDS Dashboard", layout="wide")
st.title("Hybrid IDS Dashboard")
st.caption("Live view of `logs/alerts.csv` (run `hybrid_ids.py` in a separate terminal).")

with st.sidebar:
    st.header("Controls")
    max_rows = st.slider("Rows to load", min_value=50, max_value=5000, value=500, step=50)
    auto_refresh = st.checkbox("Auto-refresh", value=True)
    refresh_seconds = st.slider("Refresh interval (seconds)", 1, 10, 2)
    st.divider()
    st.write("Files")
    st.code(str(LOG_PATH))
    st.code(str(META_PATH))

log_mtime = None
seconds_since_write = None
if LOG_PATH.exists():
    log_mtime = datetime.fromtimestamp(LOG_PATH.stat().st_mtime, tz=timezone.utc)
    seconds_since_write = max(0.0, (datetime.now(timezone.utc) - log_mtime).total_seconds())

alerts = load_alerts(max_rows=max_rows)

col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Log file", "Found" if LOG_PATH.exists() else "Missing")
col_b.metric("Rows loaded", int(len(alerts)))
if len(alerts) > 0 and "severity" in alerts.columns:
    last = alerts.iloc[-1]
    col_c.metric("Latest severity", severity_badge(last.get("severity", "OK")))
    col_d.metric("Latest prediction", str(last.get("prediction", "")))
else:
    col_c.metric("Latest severity", "-")
    col_d.metric("Latest prediction", "-")

if not LOG_PATH.exists():
    st.info("Start the IDS first: `python hybrid_ids.py` (or use your venv python).")
    st.stop()

if seconds_since_write is not None:
    st.caption(
        f"Log last write: {log_mtime.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')} "
        f"({seconds_since_write:.1f}s ago)"
    )
    if seconds_since_write > max(10.0, refresh_seconds * 4):
        st.warning(
            "Log file hasn’t changed recently. If the IDS is running, check the IDS terminal for errors. "
            "If the log is open in Excel, close it (Excel locks CSV files on Windows)."
        )

if alerts.empty:
    st.warning("`logs/alerts.csv` exists but has no rows yet.")
    st.stop()

st.subheader("Recent Alerts")

display_cols = [
    col
    for col in [
        "timestamp",
        "severity",
        "prediction",
        "confidence",
        "anomaly_flag",
        "anomaly_score",
        "proto",
        "service",
        "rate",
        "connection_count",
        "established_connection_count",
    ]
    if col in alerts.columns
]

def style_severity(frame: pd.DataFrame) -> pd.io.formats.style.Styler:
    def row_style(row: pd.Series) -> list[str]:
        sev = str(row.get("severity", "")).upper()
        if sev == "HIGH":
            return ["background-color:red"] * len(row)
        if sev == "MEDIUM":
            return ["background-color: orange"] * len(row)
        return [""] * len(row)

    return frame.style.apply(row_style, axis=1)

st.dataframe(
    style_severity(alerts[display_cols].tail(50)),
    use_container_width=True,
    height=420,
)

st.subheader("Trends")
chart_cols = st.columns(3)

plot_frame = alerts.copy()
if "timestamp" in plot_frame.columns:
    plot_frame = plot_frame.dropna(subset=["timestamp"]).set_index("timestamp")

with chart_cols[0]:
    if "rate" in plot_frame.columns:
        st.line_chart(plot_frame[["rate"]], height=220)
    else:
        st.caption("No `rate` column available.")

with chart_cols[1]:
    conn_cols = [c for c in ["connection_count", "established_connection_count"] if c in plot_frame.columns]
    if conn_cols:
        st.line_chart(plot_frame[conn_cols], height=220)
    else:
        st.caption("No connection count columns available.")

with chart_cols[2]:
    if "anomaly_score" in plot_frame.columns:
        st.line_chart(plot_frame[["anomaly_score"]], height=220)
    else:
        st.caption("No `anomaly_score` column available.")

st.subheader("Summary")
summary_cols = st.columns(2)
with summary_cols[0]:
    if "severity" in alerts.columns:
        st.write("Severity counts (loaded window)")
        st.bar_chart(alerts["severity"].value_counts())
with summary_cols[1]:
    if "service" in alerts.columns:
        st.write("Top services (loaded window)")
        st.bar_chart(alerts["service"].value_counts().head(10))

if auto_refresh:
    time.sleep(refresh_seconds)
    st.rerun()
