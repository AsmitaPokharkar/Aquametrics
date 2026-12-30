"""Read-only extractor for the original 100-day Hostel A baseline notebook.

Extracts embedded Plotly outputs, stdout training history, and recorded LSTM
metrics without modifying the original .ipynb file. Missing rainfall values
(rows 5-99, which were not printed or plotted in the notebook) are preserved
explicitly as NULL / empty strings rather than fabricated.
"""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from water_intelligence.config import BASELINE_DIR, ORIGINAL_NOTEBOOK_PATH

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _extract_plotly_traces(cell: dict[str, Any]) -> list[dict[str, Any]]:
    outputs = cell.get("outputs", [])
    if not outputs:
        raise ValueError("Notebook cell contains no executed outputs.")
    html_parts = outputs[0].get("data", {}).get("text/html", [])
    html = "".join(html_parts)
    match = re.search(r"Plotly\.newPlot\([^,]+,\s*(\[.*?\]),\s*\{", html, re.S)
    if not match:
        raise ValueError("Could not locate Plotly.newPlot JSON trace array in cell HTML.")
    return json.loads(match.group(1))


def _extract_training_history(cell: dict[str, Any]) -> list[dict[str, float | int]]:
    text = "".join(cell.get("outputs", [{}])[0].get("text", []))
    epochs: list[dict[str, float | int]] = []
    current_epoch: int | None = None
    for line in text.splitlines():
        clean = ANSI_RE.sub("", line)
        ep_match = re.search(r"Epoch\s+(\d+)/(\d+)", clean)
        if ep_match:
            current_epoch = int(ep_match.group(1))
        loss_match = re.search(r"loss:\s*([0-9.]+)\s*-\s*val_loss:\s*([0-9.]+)", clean)
        if loss_match and current_epoch is not None:
            epochs.append(
                {
                    "epoch": current_epoch,
                    "loss": float(loss_match.group(1)),
                    "val_loss": float(loss_match.group(2)),
                }
            )
    return epochs


def _compute_regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty and equal length.")
    mae = sum(abs(a - p) for a, p in zip(y_true, y_pred)) / n
    mse = sum((a - p) ** 2 for a, p in zip(y_true, y_pred)) / n
    rmse = math.sqrt(mse)
    mean_y = sum(y_true) / n
    ss_res = sum((a - p) ** 2 for a, p in zip(y_true, y_pred))
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")
    mape = (
        sum(abs(a - p) / abs(a) for a, p in zip(y_true, y_pred) if a != 0)
        / sum(1 for a in y_true if a != 0)
        * 100.0
    )
    return {
        "n": n,
        "test_mean_liters": round(mean_y, 2),
        "test_std_liters": round(math.sqrt(ss_tot / n), 2),
        "mae_liters": round(mae, 2),
        "rmse_liters": round(rmse, 2),
        "mape_percent": round(mape, 2),
        "r2": round(r2, 4),
    }


def extract_baseline(
    notebook_path: Path = ORIGINAL_NOTEBOOK_PATH,
    output_dir: Path = BASELINE_DIR,
) -> dict[str, Any]:
    """Extract baseline dataset, test predictions, training log, and verified metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with notebook_path.open("r", encoding="utf-8") as fh:
        nb = json.load(fh)

    cells = nb["cells"]
    demand_trace = _extract_plotly_traces(cells[7])[0]
    temp_trace = _extract_plotly_traces(cells[8])[0]
    eval_traces = _extract_plotly_traces(cells[22])
    history = _extract_training_history(cells[16])

    # Verified from stdout of notebook Cell 5 (df.head() printed rows 0..4 only)
    known_head_rainfall = {0: 0.0, 1: 0.3, 2: 0.0, 3: 1.0, 4: 0.0}

    records: list[dict[str, Any]] = []
    for idx, (date_str, demand_val, temp_val) in enumerate(
        zip(demand_trace["x"], demand_trace["y"], temp_trace["x"])
    ):
        iso_date = date_str[:10]
        dt = datetime.strptime(iso_date, "%Y-%m-%d")
        is_holiday = 1 if (dt.month == 1 and dt.day in (1, 26)) else 0
        rain_val = known_head_rainfall.get(idx)
        records.append(
            {
                "date": iso_date,
                "zone_id": "Z1",
                "zone_name": "Hostel A",
                "demand_liters": int(demand_val),
                "temperature_c": float(temp_val),
                "rainfall_mm": "" if rain_val is None else rain_val,
                "is_holiday": is_holiday,
                "dayofweek": dt.weekday(),
                "month": dt.month,
                "data_origin": "original_notebook_synthetic",
            }
        )

    baseline_csv = output_dir / "hostel_a_baseline_100d.csv"
    with baseline_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # Test predictions (13 evaluated days from notebook Cell 22)
    y_actual = [float(v) for v in eval_traces[0]["y"]]
    y_pred = [float(v) for v in eval_traces[1]["y"]]
    test_dates = [d[:10] for d in eval_traces[0]["x"]]

    pred_rows = [
        {
            "date": d,
            "zone_id": "Z1",
            "actual_liters": round(a, 2),
            "predicted_liters": round(p, 2),
            "residual_liters": round(a - p, 2),
        }
        for d, a, p in zip(test_dates, y_actual, y_pred)
    ]
    preds_csv = output_dir / "original_lstm_test_predictions.csv"
    with preds_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)

    history_csv = output_dir / "original_training_history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)

    # Recompute baselines on the exact same 13 test days
    all_demands = [float(r["demand_liters"]) for r in records]
    all_dates = [r["date"] for r in records]
    start_idx = all_dates.index(test_dates[0])
    naive_lag1_preds = [all_demands[start_idx + i - 1] for i in range(len(test_dates))]
    train_mean = sum(all_demands[:80]) / 80.0
    train_mean_preds = [train_mean] * len(test_dates)

    total_demand = sum(all_demands)
    baseline_energy_kwh = 3.0 * len(records) * 10.0
    oracle_optimized_kwh = (total_demand / 20000.0) * 10.0
    oracle_savings_kwh = baseline_energy_kwh - oracle_optimized_kwh

    metadata = {
        "source_notebook": notebook_path.name,
        "data_origin": "original_notebook_synthetic",
        "disclaimer": "SYNTHETIC DATA extracted verbatim from original executed notebook.",
        "n_days": len(records),
        "start_date": records[0]["date"],
        "end_date": records[-1]["date"],
        "total_demand_liters": int(total_demand),
        "mean_demand_liters": round(total_demand / len(records), 2),
        "missing_rainfall_rows": sum(1 for r in records if r["rainfall_mm"] == ""),
        "train_rows": 80,
        "test_rows_total": 20,
        "test_rows_evaluated_original": len(test_dates),
        "dropped_test_dates": all_dates[80:start_idx],
        "original_lstm_metrics": _compute_regression_metrics(y_actual, y_pred),
        "naive_lag1_metrics_same_13d": _compute_regression_metrics(y_actual, naive_lag1_preds),
        "train_mean_metrics_same_13d": _compute_regression_metrics(y_actual, train_mean_preds),
        "train_mean_liters": round(train_mean, 2),
        "energy_oracle_100d": {
            "baseline_kwh": round(baseline_energy_kwh, 2),
            "optimized_kwh": round(oracle_optimized_kwh, 2),
            "savings_kwh": round(oracle_savings_kwh, 2),
            "savings_percent": round(oracle_savings_kwh / baseline_energy_kwh * 100.0, 2),
            "co2_avoided_kg": round(oracle_savings_kwh * 0.8, 2),
            "note": "Uses actual demand (oracle lower bound), not forecasted demand.",
        },
        "best_epoch": min(history, key=lambda h: float(h["val_loss"]))["epoch"] if history else None,
        "epochs_run": len(history),
    }

    metadata_json = output_dir / "baseline_metadata.json"
    with metadata_json.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


if __name__ == "__main__":
    summary = extract_baseline()
    print(f"Extracted {summary['n_days']} baseline days ({summary['start_date']}..{summary['end_date']})")
    print(f"Verified LSTM metrics (n=13): {summary['original_lstm_metrics']}")
    print(f"Naive lag-1 metrics (n=13):   {summary['naive_lag1_metrics_same_13d']}")
    print(f"Dropped test dates:           {summary['dropped_test_dates']}")
