"""Zone-isolated anomaly detection with ground-truth separation (stdlib core + optional sklearn).

Methods implemented:
1. ``rolling_zscore``: Past-only rolling window ``[t-w .. t-1]`` z-score (excludes ``t``).
2. ``rolling_iqr``: Past-only rolling window ``[t-w .. t-1]`` Tukey IQR fences (excludes ``t``).
3. ``regime_conditioned_robust_z``: Fits a train-only calendar + occupancy + weather
   baseline regression (NO target lags so multi-day leaks do not mask themselves,
   and NO anomaly labels), computes residual ``e_t = actual_t - expected_t``, and
   flags anomalies using a robust MAD z-score calibrated strictly on the validation
   split (never on test!).
4. ``isolation_forest_optional``: Guarded ``sklearn.ensemble.IsolationForest``
   wrapper fit strictly on training-split non-label features (pending local install).

Ground-truth labels (``is_injected_anomaly``, ``anomaly_type``) are NEVER passed
to detectors or thresholds — they are read solely inside ``evaluate_predictions``
for post-detection auditing on ``synthetic_2y_5zones``.
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from water_intelligence.config import BASELINE_DIR, DEFAULT_DB_PATH, PROCESSED_DIR, SYNTHETIC_DIR
from water_intelligence.models.splits import make_chronological_split_dates
from water_intelligence.models.tabular import RidgeLinearModel

GROUND_TRUTH_COLS = frozenset({"is_injected_anomaly", "anomaly_type", "anomaly_label", "is_anomaly"})


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals)


def _std_sample(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def _median(vals: list[float]) -> float:
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _quantile(sorted_vals: list[float], q: float) -> float:
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _regime_feature_vector(rec: dict[str, Any], include_weather: bool = True) -> list[float | None]:
    """Calendar + academic schedule + optional weather features ONLY (no lags, no anomaly labels)."""
    d = date.fromisoformat(str(rec["date"]))
    dow = float(d.weekday())
    month = float(d.month)
    is_weekend = 1.0 if d.weekday() >= 5 else 0.0
    is_hol = float(int(rec.get("is_holiday", 0)))
    period = str(rec.get("academic_period", "unknown"))
    occ = rec.get("occupancy_factor")
    vec: list[float | None] = [
        is_weekend,
        is_hol,
        math.sin(2.0 * math.pi * dow / 7.0),
        math.cos(2.0 * math.pi * dow / 7.0),
        math.sin(2.0 * math.pi * (month - 1.0) / 12.0),
        math.cos(2.0 * math.pi * (month - 1.0) / 12.0),
        1.0 if period == "exam_period" else 0.0,
        1.0 if period == "summer_vacation" else 0.0,
        1.0 if period == "winter_vacation" else 0.0,
        None if occ in (None, "") else float(occ),
    ]
    if include_weather:
        temp_raw = rec.get("temperature_c")
        rain_raw = rec.get("rainfall_mm")
        temp = None if temp_raw in (None, "") else float(temp_raw)
        rain = None if rain_raw in (None, "") else float(rain_raw)
        vec.extend(
            [
                temp,
                None if temp is None else max(0.0, temp - 25.0),
                rain,
                None if rain is None else (1.0 if rain > 0 else 0.0),
                None if rain is None else (1.0 if rain >= 5.0 else 0.0),
            ]
        )
    return vec


def strip_ground_truth_fields(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Defensively strip all anomaly label columns before feeding records into any detector."""
    return [{k: v for k, v in r.items() if k not in GROUND_TRUTH_COLS} for r in records]


def detect_rolling_zscore(
    clean_zone_records: list[dict[str, Any]],
    window: int = 28,
    threshold: float = 3.0,
) -> list[dict[str, Any]]:
    """Past-only rolling z-score per zone using exact calendar windows ``[t-w..t-1]``."""
    by_date = {date.fromisoformat(str(r["date"])): float(r["demand_liters"]) for r in clean_zone_records}
    results: list[dict[str, Any]] = []
    for d in sorted(by_date.keys()):
        actual = by_date[d]
        hist = [by_date[d - timedelta(days=k)] for k in range(1, window + 1) if (d - timedelta(days=k)) in by_date]
        if len(hist) < max(7, window // 2):
            results.append({"date": d.isoformat(), "demand_liters": actual, "expected_liters": None, "score": 0.0, "is_flagged": 0, "severity": "none", "reason": "insufficient_history"})
            continue
        m = _mean(hist)
        sd = _std_sample(hist)
        z = (actual - m) / sd if sd > 1e-9 else 0.0
        flagged = 1 if abs(z) > threshold else 0
        sev = "high" if abs(z) >= threshold * 1.4 else ("medium" if flagged else "none")
        results.append(
            {
                "date": d.isoformat(),
                "demand_liters": actual,
                "expected_liters": round(m, 2),
                "score": round(abs(z), 4),
                "is_flagged": flagged,
                "severity": sev,
                "reason": f"rolling_z={z:+.2f} (threshold=±{threshold:.1f})" if flagged else "",
            }
        )
    return results


def detect_rolling_iqr(
    clean_zone_records: list[dict[str, Any]],
    window: int = 28,
    multiplier: float = 2.0,
) -> list[dict[str, Any]]:
    """Past-only rolling IQR fence detector per zone using ``[t-w..t-1]``."""
    by_date = {date.fromisoformat(str(r["date"])): float(r["demand_liters"]) for r in clean_zone_records}
    results: list[dict[str, Any]] = []
    for d in sorted(by_date.keys()):
        actual = by_date[d]
        hist = sorted(by_date[d - timedelta(days=k)] for k in range(1, window + 1) if (d - timedelta(days=k)) in by_date)
        if len(hist) < max(7, window // 2):
            results.append({"date": d.isoformat(), "demand_liters": actual, "expected_liters": None, "score": 0.0, "is_flagged": 0, "severity": "none", "reason": "insufficient_history"})
            continue
        q1 = _quantile(hist, 0.25)
        med = _quantile(hist, 0.50)
        q3 = _quantile(hist, 0.75)
        iqr = max(1e-9, q3 - q1)
        lo = q1 - multiplier * iqr
        hi = q3 + multiplier * iqr
        dist = max(0.0, lo - actual, actual - hi) / iqr
        flagged = 1 if (actual < lo or actual > hi) else 0
        sev = "high" if dist >= 1.5 else ("medium" if flagged else "none")
        results.append(
            {
                "date": d.isoformat(),
                "demand_liters": actual,
                "expected_liters": round(med, 2),
                "score": round(dist, 4),
                "is_flagged": flagged,
                "severity": sev,
                "reason": f"outside_iqr_fence[{lo:,.0f},{hi:,.0f}]" if flagged else "",
            }
        )
    return results


def fit_and_detect_regime_conditioned(
    clean_zone_records: list[dict[str, Any]],
    train_dates: set[str],
    val_dates: set[str],
    mad_multiplier: float = 3.5,
    include_weather: bool = True,
    ridge_alpha: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Train-only calendar/weather regime model + validation-calibrated MAD threshold.

    Uses NO target lags so multi-day leaks do not mask subsequent leak days, and
    calibrates ``median`` and ``mad_sigma`` strictly on validation residuals (or
    training residuals only when no validation split exists, as in baseline 100d).
    Never reads test residuals or anomaly labels!
    """
    sorted_recs = sorted(clean_zone_records, key=lambda r: r["date"])
    train_recs = [r for r in sorted_recs if r["date"] in train_dates]
    calib_recs = [r for r in sorted_recs if r["date"] in val_dates] if val_dates else train_recs

    X_tr = [_regime_feature_vector(r, include_weather=include_weather) for r in train_recs]
    y_tr = [float(r["demand_liters"]) for r in train_recs]
    model = RidgeLinearModel(alpha=ridge_alpha).fit(X_tr, y_tr)

    # Calibrate robust residual scale strictly on calib_recs (val if available, else train)
    X_cal = [_regime_feature_vector(r, include_weather=include_weather) for r in calib_recs]
    y_cal = [float(r["demand_liters"]) for r in calib_recs]
    p_cal = model.predict(X_cal)
    cal_resids = [a - p for a, p in zip(y_cal, p_cal)]
    res_med = _median(cal_resids)
    abs_devs = [abs(e - res_med) for e in cal_resids]
    mad = _median(abs_devs)
    mad_sigma = max(1e-6, 1.4826 * mad)

    calib_info = {
        "calibration_split": "validation" if val_dates else "train_only_fallback",
        "calibration_n": len(calib_recs),
        "residual_median_liters": round(res_med, 2),
        "mad_sigma_liters": round(mad_sigma, 2),
        "mad_threshold_multiplier": mad_multiplier,
        "flag_band_liters": round(mad_multiplier * mad_sigma, 2),
    }

    # Score all rows (downstream evaluation slices strictly by split)
    X_all = [_regime_feature_vector(r, include_weather=include_weather) for r in sorted_recs]
    p_all = model.predict(X_all)

    results: list[dict[str, Any]] = []
    for r, expected in zip(sorted_recs, p_all):
        actual = float(r["demand_liters"])
        resid = actual - expected
        rz = (resid - res_med) / mad_sigma
        flagged = 1 if abs(rz) > mad_multiplier else 0
        sev = "high" if abs(rz) >= mad_multiplier * 1.5 else ("medium" if flagged else "none")
        direction = "spike/leak" if resid > 0 else "drop/outage"
        results.append(
            {
                "date": r["date"],
                "demand_liters": actual,
                "expected_liters": round(expected, 2),
                "residual_liters": round(resid, 2),
                "score": round(abs(rz), 4),
                "is_flagged": flagged,
                "severity": sev,
                "reason": f"regime_rz={rz:+.2f} ({direction}, resid={resid:+,.0f} L)" if flagged else "",
            }
        )
    return results, calib_info


def fit_isolation_forest_optional(
    train_clean_records: list[dict[str, Any]],
    score_clean_records: list[dict[str, Any]],
    contamination: float = 0.015,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Train Isolation Forest strictly on training-split non-label features (local Python 3.11)."""
    try:
        from sklearn.ensemble import IsolationForest  # type: ignore[import-untyped]
        from sklearn.impute import SimpleImputer  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is not installed in this container. Install requirements.txt locally to run Isolation Forest."
        ) from exc

    X_tr = [_regime_feature_vector(r, include_weather=True) + [float(r["demand_liters"])] for r in train_clean_records]
    X_sc = [_regime_feature_vector(r, include_weather=True) + [float(r["demand_liters"])] for r in score_clean_records]

    imp = SimpleImputer(strategy="median")
    X_tr_imp = imp.fit_transform(X_tr)
    X_sc_imp = imp.transform(X_sc)

    iso = IsolationForest(contamination=contamination, random_state=seed, n_estimators=200)
    iso.fit(X_tr_imp)
    preds = iso.predict(X_sc_imp)
    scores = -iso.decision_function(X_sc_imp)

    out: list[dict[str, Any]] = []
    for r, pred, sc in zip(score_clean_records, preds, scores):
        flagged = 1 if pred == -1 else 0
        out.append(
            {
                "date": r["date"],
                "demand_liters": float(r["demand_liters"]),
                "expected_liters": None,
                "score": round(float(sc), 4),
                "is_flagged": flagged,
                "severity": "medium" if flagged else "none",
                "reason": f"isolation_forest_score={float(sc):.3f}" if flagged else "",
            }
        )
    return out


def evaluate_predictions(
    preds_by_key: dict[tuple[str, str], int],
    truth_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Post-detection evaluation ONLY — never called during fitting or threshold selection."""
    tp = fp = tn = fn = 0
    by_type_total: Counter[str] = Counter()
    by_type_caught: Counter[str] = Counter()

    for r in truth_rows:
        key = (str(r["zone_id"]), str(r["date"]))
        if key not in preds_by_key:
            continue
        y_hat = int(preds_by_key[key])
        y_true = int(r.get("is_injected_anomaly", 0))
        atype = str(r.get("anomaly_type", "none"))

        if y_true == 1:
            by_type_total[atype] += 1
            if y_hat == 1:
                by_type_caught[atype] += 1
                tp += 1
            else:
                fn += 1
        else:
            if y_hat == 1:
                fp += 1
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    per_category = {
        atype: {
            "total": by_type_total[atype],
            "detected": by_type_caught[atype],
            "recall": round(by_type_caught[atype] / by_type_total[atype], 4),
        }
        for atype in sorted(by_type_total.keys())
    }

    return {
        "n_evaluated": tp + fp + tn + fn,
        "positive_truth_count": tp + fn,
        "flagged_count": tp + fp,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "per_category_recall": per_category,
    }


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run_anomaly_pipeline(
    output_dir: Path = PROCESSED_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    persist_to_sqlite: bool = True,
) -> dict[str, Any]:
    """Run all stdlib anomaly detectors separately for baseline and synthetic datasets."""
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        __import__("sklearn")
        iso_status = "AVAILABLE_LOCAL"
    except ImportError:
        iso_status = "PENDING_LOCAL_EXECUTION (scikit-learn not installed)"

    # --- 1. Synthetic 2y 5-zone dataset ---
    syn_rows = _load_csv(SYNTHETIC_DIR / "campus_water_synthetic_2y_5zones.csv")
    syn_dates = sorted({r["date"] for r in syn_rows})
    split = make_chronological_split_dates(syn_dates, train_ratio=0.70, val_ratio=0.15)
    train_set, val_set, test_set = set(split.train_dates), set(split.val_dates), set(split.test_dates)

    # Audit ground-truth injected anomaly distribution across splits (read-only audit!)
    split_dist: dict[str, dict[str, Any]] = {"train": {"total": 0, "by_type": Counter()}, "validation": {"total": 0, "by_type": Counter()}, "test": {"total": 0, "by_type": Counter()}}
    for r in syn_rows:
        if r.get("is_injected_anomaly") == "1":
            sname = "train" if r["date"] in train_set else ("validation" if r["date"] in val_set else "test")
            split_dist[sname]["total"] += 1
            split_dist[sname]["by_type"][r["anomaly_type"]] += 1
    split_dist_json = {
        k: {"total": v["total"], "by_type": dict(sorted(v["by_type"].items()))}
        for k, v in split_dist.items()
    }

    by_zone_raw: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in syn_rows:
        by_zone_raw[r["zone_id"]].append(r)

    detector_preds: dict[str, dict[tuple[str, str], int]] = {
        "rolling_zscore": {},
        "rolling_iqr": {},
        "regime_conditioned_robust_z": {},
    }
    detailed_flags: list[tuple[str, str, str, dict[str, Any], int]] = []
    regime_calibrations: dict[str, Any] = {}

    for zid in sorted(by_zone_raw.keys()):
        raw_z = sorted(by_zone_raw[zid], key=lambda r: r["date"])
        # Hard label barrier BEFORE calling any detector
        clean_z = strip_ground_truth_fields(raw_z)
        truth_by_date = {r["date"]: int(r["is_injected_anomaly"]) for r in raw_z}

        res_z = detect_rolling_zscore(clean_z, window=28, threshold=3.0)
        res_iqr = detect_rolling_iqr(clean_z, window=28, multiplier=2.0)
        res_reg, cal = fit_and_detect_regime_conditioned(
            clean_z,
            train_dates=train_set,
            val_dates=val_set,
            mad_multiplier=3.5,
            include_weather=True,
            ridge_alpha=1.0,
        )
        regime_calibrations[zid] = cal

        for dname, res_list in (
            ("rolling_zscore", res_z),
            ("rolling_iqr", res_iqr),
            ("regime_conditioned_robust_z", res_reg),
        ):
            for item in res_list:
                detector_preds[dname][(zid, item["date"])] = item["is_flagged"]
                detailed_flags.append((zid, item["date"], dname, item, truth_by_date[item["date"]]))

    val_rows = [r for r in syn_rows if r["date"] in val_set]
    test_rows = [r for r in syn_rows if r["date"] in test_set]
    eval_val = {d: evaluate_predictions(p, val_rows) for d, p in detector_preds.items()}
    eval_test = {d: evaluate_predictions(p, test_rows) for d, p in detector_preds.items()}
    eval_all = {d: evaluate_predictions(p, syn_rows) for d, p in detector_preds.items()}

    # --- 2. Original baseline 100d dataset (NO ground-truth labels; candidates only!) ---
    base_rows = _load_csv(BASELINE_DIR / "hostel_a_baseline_100d.csv")
    base_clean = strip_ground_truth_fields(base_rows)
    base_dates = sorted(r["date"] for r in base_clean)
    base_train = set(base_dates[:80])
    base_z = detect_rolling_zscore(base_clean, window=28, threshold=3.0)
    base_iqr = detect_rolling_iqr(base_clean, window=28, multiplier=2.0)
    base_reg, base_cal = fit_and_detect_regime_conditioned(
        base_clean,
        train_dates=base_train,
        val_dates=set(),
        mad_multiplier=3.5,
        include_weather=False,  # 95/100 baseline rainfall rows are NULL
        ridge_alpha=5.0,
    )

    baseline_candidates = {
        "rolling_zscore": [r for r in base_z if r["is_flagged"] == 1],
        "rolling_iqr": [r for r in base_iqr if r["is_flagged"] == 1],
        "regime_conditioned_robust_z": [r for r in base_reg if r["is_flagged"] == 1],
    }

    report = {
        "disclaimer": "SYNTHETIC DATA — Injected anomalies are simulated for detector evaluation and do NOT represent confirmed real-world pipe leaks.",
        "detector_status": {
            "rolling_zscore": "EXECUTED_STDLIB (window=28d, threshold=±3.0)",
            "rolling_iqr": "EXECUTED_STDLIB (window=28d, fence=2.0×IQR)",
            "regime_conditioned_robust_z": "EXECUTED_STDLIB (train-only calendar/weather Ridge + val-calibrated MAD ±3.5)",
            "isolation_forest_optional": iso_status,
        },
        "synthetic_2y_5zones": {
            "split_dates": {
                "train": [split.train_dates[0], split.train_dates[-1], len(split.train_dates)],
                "validation": [split.val_dates[0], split.val_dates[-1], len(split.val_dates)],
                "test": [split.test_dates[0], split.test_dates[-1], len(split.test_dates)],
            },
            "injected_anomaly_distribution_by_split": split_dist_json,
            "regime_calibrations_val_only": regime_calibrations,
            "primary_evaluation_split": "test",
            "metrics_validation_split": eval_val,
            "metrics_test_split": eval_test,
            "metrics_full_dataset_descriptive_only": {
                "label": "DESCRIPTIVE_ONLY — NOT AN INDEPENDENT GENERALIZATION ESTIMATE",
                "warning": (
                    "Full-dataset metrics pool training (510d), validation (110d, used to calibrate "
                    "regime_conditioned_robust_z thresholds), and held-out test (110d) rows. Use "
                    "metrics_test_split as the primary out-of-sample evaluation."
                ),
                "metrics": eval_all,
            },
            "sample_size_limitation": f"Only {sum(v['total'] for v in split_dist_json.values())} injected anomaly rows exist across {len(syn_rows):,} zone-days (test split has only {split_dist_json['test']['total']} positive rows); single missed/false events shift recall/precision significantly.",
        },
        "baseline_100d": {
            "note": "No ground-truth anomaly labels exist for baseline_100d; statistical candidates are reported without precision/recall claims. Note that Jan 1 & Jan 26 are known holidays (0.6x factor).",
            "regime_calibration": base_cal,
            "candidate_counts": {k: len(v) for k, v in baseline_candidates.items()},
            "candidates": baseline_candidates,
        },
    }

    (output_dir / "anomaly_detection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    if persist_to_sqlite and db_path.exists():
        with sqlite3.connect(db_path) as conn:
            conn.execute("DELETE FROM fact_anomaly")
            for zid, d_iso, dname, item, truth in detailed_flags:
                if item["is_flagged"] == 1 or truth == 1:
                    conn.execute(
                        """
                        INSERT INTO fact_anomaly (
                            dataset_name, date_key, zone_id, detector_name,
                            demand_liters, expected_liters, score, severity,
                            is_flagged, is_injected_truth, reason
                        ) VALUES ('synthetic_2y_5zones', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(d_iso.replace("-", "")),
                            zid,
                            dname,
                            item["demand_liters"],
                            item["expected_liters"],
                            item["score"],
                            item["severity"],
                            item["is_flagged"],
                            truth,
                            item["reason"],
                        ),
                    )
            for dname, clist in baseline_candidates.items():
                for item in clist:
                    conn.execute(
                        """
                        INSERT INTO fact_anomaly (
                            dataset_name, date_key, zone_id, detector_name,
                            demand_liters, expected_liters, score, severity,
                            is_flagged, is_injected_truth, reason
                        ) VALUES ('baseline_100d', ?, 'Z1', ?, ?, ?, ?, ?, 1, NULL, ?)
                        """,
                        (
                            int(item["date"].replace("-", "")),
                            dname,
                            item["demand_liters"],
                            item["expected_liters"],
                            item["score"],
                            item["severity"],
                            item["reason"],
                        ),
                    )
            conn.commit()

    return report


if __name__ == "__main__":
    rep = run_anomaly_pipeline()
    syn = rep["synthetic_2y_5zones"]
    print("Injected anomalies by split:", syn["injected_anomaly_distribution_by_split"])
    test_pos = syn["injected_anomaly_distribution_by_split"]["test"]["total"]
    print(f"\n--- TEST SPLIT (n=550, positives={test_pos}) ---")
    for name, m in syn["metrics_test_split"].items():
        print(f"  {name:30s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1_score']:.3f} FPR={m['false_positive_rate']:.4f} CM={m['confusion_matrix']}")
    print("\n--- FULL DATASET DESCRIPTIVE ONLY (NOT GENERALIZATION; n=3650, positives=24) ---")
    for name, m in syn["metrics_full_dataset_descriptive_only"]["metrics"].items():
        print(f"  {name:30s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1_score']:.3f} FPR={m['false_positive_rate']:.4f} per_cat={m['per_category_recall']}")
    print("\n--- BASELINE 100D CANDIDATES (NO LABELS) ---")
    print(" ", rep["baseline_100d"]["candidate_counts"])
