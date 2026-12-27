import hashlib
import math
import re
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import orjson
import pandas as pd
import psutil
from scipy.special import logit

PROJECT_ROOT = Path(__file__).resolve().parent
ORIGINAL_DIR = PROJECT_ROOT / "data" / "original"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_SEED = 404
TARGET_CLASS = "stress_event_next_7d"
TARGET_LOSS = "yield_loss_pct_next_7d"

ID_COLUMNS = ["record_id", "plot_id", "farm_id", "observed_at", "crop_type"]
SENSOR_COLUMNS = [
    "soil_moisture_pct",
    "air_temperature_c",
    "rainfall_mm",
    "canopy_index",
    "growth_day",
]
SENSOR_RANGES = {
    "soil_moisture_pct": (0.0, 100.0),
    "air_temperature_c": (-80.0, 70.0),
    "rainfall_mm": (0.0, 2000.0),
    "canopy_index": (0.0, 1.0),
    "growth_day": (0.0, 366.0),
}

CROP_CATEGORIES = ["maize", "wheat", "soybean", "unspecified"]
ALLOWED_PHRASES = (
    "no manual inspection today",
    "reading taken after routine irrigation",
    "canopy observation pending review",
    "check probe before next reading",
    "weather change noted",
    "field visit recorded",
)

PATCH_FEATURE_NAMES = [
    "pixel_mean",
    "pixel_sd",
    "pixel_min",
    "pixel_max",
    "pixel_median",
    "horizontal_change",
    "vertical_change",
    "patch_valid",
    "patch_absent",
    "patch_invalid",
]
NOTE_FLAG_NAMES = ["note_missing", "note_suspicious", "note_sanitized"]

BASE_FEATURE_COLS = (
    SENSOR_COLUMNS
    + ["missing_" + col for col in SENSOR_COLUMNS]
    + CROP_CATEGORIES
)

HISTORY_FEATURE_COLS = ["prior_count", "no_history", "gap_days"]
for sensor in SENSOR_COLUMNS[:4]:
    for suffix in ["lag", "delta", "mean3", "mean7", "sd7"]:
        HISTORY_FEATURE_COLS.append(f"{sensor}_{suffix}")

SEGMENT_FEATURE_COLS = [f"{sensor}_mean3" for sensor in SENSOR_COLUMNS[:4]]

MODEL_FEATURE_SETS = {
    "A": BASE_FEATURE_COLS,
    "B": BASE_FEATURE_COLS + HISTORY_FEATURE_COLS,
    "C": BASE_FEATURE_COLS + HISTORY_FEATURE_COLS + ["note_missing"],
    "D": BASE_FEATURE_COLS + HISTORY_FEATURE_COLS + ["note_missing"] + PATCH_FEATURE_NAMES,
}

EVIDENCE_LEVELS = ["HIGH CONFIDENCE", "MODERATE", "WEAK EVIDENCE / UNCERTAIN"]
STRATEGY_NAMES = ["No inspection", "Random 15%", "Probability", "Cost and uncertainty"]


def get_memory_mb():
    """Return current process resident memory usage in MiB."""
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


def compute_sha256(file_path):
    """Compute SHA-256 hex digest for a file."""
    with Path(file_path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_queue_capacity(num_rows):
    """Return floor of 15% of eligible rows."""
    return int(num_rows) * 15 // 100


def record_stage_time(stage_name, start_time, num_rows):
    """Save runtime and memory usage for a pipeline stage."""
    elapsed = time.perf_counter() - start_time
    bench_file = REPORTS_DIR / "benchmarks.csv"
    if bench_file.exists():
        bench_df = pd.read_csv(bench_file)
        rows = bench_df[bench_df["stage"] != stage_name].to_dict("records")
    else:
        rows = []
    rows.append(
        {
            "stage": stage_name,
            "seconds": elapsed,
            "rows": num_rows,
            "rows_per_second": num_rows / elapsed if elapsed > 0 else 0.0,
            "process_peak_MiB": get_memory_mb(),
        }
    )
    pd.DataFrame(rows).to_csv(bench_file, index=False)


def parse_sensor_series(series, field_name):
    """Convert raw sensor strings/numbers into clean floats and filter out-of-range values."""
    low, high = SENSOR_RANGES[field_name]
    cleaned_text = series.astype("string").str.strip().str.replace(",", ".", regex=False)
    values = pd.to_numeric(cleaned_text, errors="coerce").astype(float)
    valid_mask = values.between(low, high)
    if field_name == "growth_day":
        valid_mask = valid_mask & (values % 1 == 0)
    return values.where(valid_mask)


@lru_cache(maxsize=512)
def clean_note_text(raw_note):
    """Whitelist known safe field phrases and flag missing or suspicious text."""
    if raw_note is None:
        return ("", 1, 0, 0)
    if not isinstance(raw_note, str):
        return ("", 1, 1, 1)
    normalized = " ".join(raw_note[:4096].lower().split())
    if normalized in ("", "na"):
        too_long = int(len(raw_note) > 4096)
        return ("", 1, too_long, too_long)
    sentences = [part.strip() for part in re.split(r"[.!?;\n]+", normalized) if part.strip()]
    accepted = sorted({part for part in sentences if part in ALLOWED_PHRASES})
    has_unknown = any(part not in ALLOWED_PHRASES for part in sentences)
    is_suspicious = int(has_unknown or len(raw_note) > 4096 or len(accepted) == 0)
    is_missing = int(len(accepted) == 0)
    is_sanitized = int(is_suspicious or len(sentences) != len(accepted))
    return (" ".join(accepted), is_missing, is_suspicious, is_sanitized)


def process_notes_column(note_series):
    """Apply safe text filtering across a pandas Series of field notes."""
    results = []
    for item in note_series:
        if isinstance(item, str):
            results.append(clean_note_text(item))
        elif item is None:
            results.append(clean_note_text(None))
        else:
            results.append(clean_note_text(0))
    return pd.DataFrame(
        results,
        columns=["safe_note"] + NOTE_FLAG_NAMES,
        index=note_series.index,
    )


def extract_patch_features(patch_series):
    """Extract summary statistics and validity flags from 8x8 canopy arrays."""
    matrix = np.full((len(patch_series), len(PATCH_FEATURE_NAMES)), np.nan, dtype="float32")
    matrix[:, -3:] = 0.0
    valid_arrays = []
    valid_indices = []

    for idx, value in enumerate(patch_series):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            matrix[idx, -2] = 1.0
            continue
        try:
            arr = np.asarray(orjson.loads(value) if isinstance(value, str) else value)
            is_valid_shape = arr.shape == (8, 8)
            is_numeric = arr.dtype.kind in "iuf"
            in_bounds = bool(((arr >= 0) & (arr <= 255)).all()) if is_valid_shape and is_numeric else False
            not_constant = bool(np.ptp(arr) > 0) if is_valid_shape and is_numeric else False
            if not (is_valid_shape and is_numeric and in_bounds and not_constant):
                matrix[idx, -1] = 1.0
                continue
            valid_arrays.append(arr)
            valid_indices.append(idx)
        except (ValueError, TypeError, OverflowError):
            matrix[idx, -1] = 1.0

    if len(valid_arrays) > 0:
        arr_stack = np.asarray(valid_arrays, dtype="float32")
        matrix[valid_indices, -3] = 1.0
        stats = [
            np.mean(arr_stack, axis=(1, 2)),
            np.std(arr_stack, axis=(1, 2)),
            np.min(arr_stack, axis=(1, 2)),
            np.max(arr_stack, axis=(1, 2)),
            np.median(arr_stack, axis=(1, 2)),
            np.abs(np.diff(arr_stack, axis=2)).mean(axis=(1, 2)),
            np.abs(np.diff(arr_stack, axis=1)).mean(axis=(1, 2)),
        ]
        matrix[valid_indices, :7] = np.column_stack(stats)

    return pd.DataFrame(matrix, index=patch_series.index, columns=PATCH_FEATURE_NAMES)


def build_context_table(features_df):
    """Select identity, split, group, and data-quality columns needed for reporting."""
    keep_cols = (
        ID_COLUMNS
        + [
            "split",
            "fold",
            "segment",
            "group_reason",
            "no_history",
            "prior_count",
            "conflicting_delivery",
            "patch_valid",
            "note_missing",
            "note_suspicious",
        ]
        + SENSOR_COLUMNS
    )
    ctx = features_df[keep_cols].copy()
    ctx["missing_sensors"] = features_df[SENSOR_COLUMNS].isna().sum(axis=1)
    return ctx


def build_feature_matrix(df, prep_bundle):
    """Create float32 feature matrix from selected columns and optional TF-IDF vectorizer."""
    cols = prep_bundle["columns"]
    forbidden = {
        TARGET_CLASS,
        TARGET_LOSS,
        "plot_id",
        "record_id",
        "observed_at",
        "fold",
        "split",
        "segment",
        "conflicting_delivery",
    }
    assert forbidden.isdisjoint(cols), "Forbidden column found in model features!"
    x_mat = df[cols].to_numpy(dtype=np.float32)
    if prep_bundle["vectorizer"] is not None:
        tfidf_mat = prep_bundle["vectorizer"].transform(df["safe_note"]).toarray().astype("float32")
        x_mat = np.column_stack([x_mat, tfidf_mat])
    return x_mat


def prob_to_logit(prob):
    """Convert probabilities to clipped logits for Platt calibration."""
    clipped = np.clip(prob, 1e-7, 1.0 - 1e-7)
    return logit(clipped).reshape(-1, 1)


def get_bundle_paths(tag):
    """Return file paths for classification, regression, and preprocessing joblib files."""
    return [
        MODELS_DIR / "classification" / f"{tag}.joblib",
        MODELS_DIR / "regression" / f"{tag}.joblib",
        MODELS_DIR / "preprocessing" / f"{tag}.joblib",
    ]


def save_model_bundle(tag, clf, reg, prep):
    """Save trained classifier, regressor, and preprocessing dictionary."""
    paths = get_bundle_paths(tag)
    for obj, path in zip([clf, reg, prep], paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, path, compress=3)
    return sum(p.stat().st_size for p in paths)


def load_model_bundle(tag):
    """Load saved classifier, regressor, and preprocessing dictionary."""
    return tuple(joblib.load(p) for p in get_bundle_paths(tag))


def predict_from_bundle(df, bundle):
    """Score a dataframe using a saved (classifier, regressor, prep) bundle."""
    clf, reg, prep = bundle
    x_mat = build_feature_matrix(df, prep)
    raw_prob = clf.predict_proba(x_mat)[:, 1]
    calibrated_prob = prep["calibrator"].predict_proba(prob_to_logit(raw_prob))[:, 1]
    pred_loss = reg.predict(x_mat).clip(0.0, 100.0)
    radius = prep["radius"]
    bin_idx = np.minimum((calibrated_prob * 10).astype(int), 9)
    cal_margin = prep["gap"][bin_idx]

    preds = pd.DataFrame(
        {
            "probability": calibrated_prob,
            "raw_probability": raw_prob,
            "loss_pct": pred_loss,
            "lower": np.maximum(pred_loss - radius, 0.0),
            "upper": np.minimum(pred_loss + radius, 100.0),
            "calibration_margin": cal_margin,
        },
        index=df.index,
    )
    preds["typical_margin"] = prep["thresholds"][0]
    preds["tail_margin"] = prep["thresholds"][1]
    return preds


def compute_ece(actual, predicted_prob):
    """Calculate 10-bin Expected Calibration Error."""
    bins = np.minimum((predicted_prob * 10).astype(int), 9)
    bin_diffs = np.bincount(bins, weights=actual - predicted_prob, minlength=10)
    return float(np.abs(bin_diffs).sum() / len(predicted_prob))


def evaluate_predictions(pred_df):
    """Compute classification, regression, interval coverage, and capacity-constrained cost metrics."""
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        log_loss,
        mean_absolute_error,
        precision_recall_fscore_support,
        r2_score,
        roc_auc_score,
        root_mean_squared_error,
    )

    cls_df = pred_df.dropna(subset=[TARGET_CLASS])
    y_true = cls_df[TARGET_CLASS].to_numpy()
    y_prob = cls_df["probability"].to_numpy()
    y_pred_bin = y_prob >= 0.5

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_bin, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred_bin, average="binary", zero_division=0
    )

    reg_df = pred_df.dropna(subset=[TARGET_LOSS])
    z_true = reg_df[TARGET_LOSS].to_numpy()
    z_pred = reg_df["loss_pct"].to_numpy()

    top_visits = cls_df.nlargest(get_queue_capacity(len(cls_df)), "probability")
    missed_events = y_true.sum() - top_visits[TARGET_CLASS].sum()
    false_alarms = len(top_visits) - top_visits[TARGET_CLASS].sum()
    cost_at_cap = 60.0 * missed_events + len(top_visits) + 4.0 * false_alarms

    return {
        "n_class": int(len(cls_df)),
        "n_loss": int(len(reg_df)),
        "prevalence": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "raw_brier": float(brier_score_loss(y_true, cls_df["raw_probability"])),
        "ece": compute_ece(y_true, y_prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mae": float(mean_absolute_error(z_true, z_pred)),
        "rmse": float(root_mean_squared_error(z_true, z_pred)),
        "r2": float(r2_score(z_true, z_pred)),
        "residual_mean": float((z_true - z_pred).mean()),
        "coverage": float(((z_true >= reg_df["lower"]) & (z_true <= reg_df["upper"])).mean()),
        "width": float((reg_df["upper"] - reg_df["lower"]).mean()),
        "cost_at_cap": float(cost_at_cap),
    }


def assign_evidence_flags(df):
    """Assign visible evidence strength categories and plain-English reasons."""
    out = df.copy()
    weak_checks = [
        (out["missing_sensors"] > 0, "sensor gap"),
        (out["no_history"] == 1, "no prior visit"),
        (out["group_reason"] == "outside training radius", "unusual history"),
        (out["conflicting_delivery"], "delivery conflict"),
        (out["note_suspicious"] == 1, "text screened"),
        (out["calibration_margin"] > out["tail_margin"], "large calibration gap"),
    ]
    moderate_checks = [
        (out["prior_count"] < 3, "short history"),
        (
            (out["calibration_margin"] > out["typical_margin"])
            & (out["calibration_margin"] <= out["tail_margin"]),
            "above median calibration gap",
        ),
        (out["patch_valid"] == 0, "no usable patch"),
        (out["note_missing"] == 1, "no usable note"),
        (out["crop_type"] == "unspecified", "crop unknown"),
        (out["group_reason"] == "refits disagree", "group unstable"),
    ]

    weak_mask = np.logical_or.reduce([cond.to_numpy() for cond, _ in weak_checks])
    moderate_mask = np.logical_or.reduce([cond.to_numpy() for cond, _ in moderate_checks])
    out["evidence_state"] = np.select(
        [weak_mask, moderate_mask],
        [EVIDENCE_LEVELS[2], EVIDENCE_LEVELS[1]],
        default=EVIDENCE_LEVELS[0],
    )

    reasons = pd.Series("", index=out.index)
    for cond, label in weak_checks + moderate_checks:
        reasons.loc[cond] = reasons.loc[cond] + label + " | "
    out["evidence_reason"] = reasons.str.rstrip(" |").replace(
        "", "complete inputs and typical calibration"
    )
    return out
