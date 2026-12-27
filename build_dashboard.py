from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "outputs"
REPORT = ROOT / "reports"

SPLITS = ["fit", "embargo", "calibrate", "select", "temporal", "unseen"]
CONFIGS = ["Linear", "A", "B", "C", "D"]


def read_csv_records(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for r in reader:
            cleaned = {}
            for k, v in r.items():
                if v == "" or v is None:
                    cleaned[k] = None
                elif v in ("True", "true"):
                    cleaned[k] = True
                elif v in ("False", "false"):
                    cleaned[k] = False
                else:
                    try:
                        if "." in v or "e" in v.lower():
                            num = float(v)
                            cleaned[k] = round(num, 6) if np.isfinite(num) else None
                        else:
                            cleaned[k] = int(v)
                    except ValueError:
                        cleaned[k] = v
            rows.append(cleaned)
        return rows


def clean_val(v, ndigits: int = 5):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return round(float(v), ndigits)
    return str(v)


def encode_queue_rows(df: pd.DataFrame, include_meta: bool = True):
    split_map = {s: i for i, s in enumerate(SPLITS)}
    cfg_map = {c: i for i, c in enumerate(CONFIGS)}

    rows = []
    meta = []
    dates = df["observed_at"].astype(str).str.slice(0, 10).tolist()
    has_drivers = "main_drivers" in df.columns

    for idx, r in enumerate(df.itertuples(index=False)):
        drivers = getattr(r, "main_drivers") if has_drivers else "N/A"
        if not isinstance(drivers, str) or not drivers:
            drivers = "See feature profile"
        rows.append(
            [
                int(r.priority),
                str(r.record_id),
                str(r.plot_id),
                str(r.farm_id),
                str(r.crop_type),
                dates[idx],
                clean_val(r.probability, 5),
                clean_val(r.loss_pct, 4),
                clean_val(r.lower, 4),
                clean_val(r.upper, 4),
                str(r.evidence_state),
                str(r.evidence_reason),
                drivers,
                clean_val(r.expected_saving, 4),
                str(r.action),
                str(r.segment),
                clean_val(r.soil_moisture_pct, 3),
                clean_val(r.air_temperature_c, 3),
                clean_val(r.rainfall_mm, 3),
                clean_val(r.canopy_index, 4),
                clean_val(r.prior_count, 1),
            ]
        )
        if include_meta:
            meta.append(
                [
                    split_map.get(str(r.split), -1),
                    int(r.fold),
                    cfg_map.get(str(r.config), -1),
                    clean_val(r.guarded_saving, 3),
                    clean_val(r.calibration_margin, 4),
                    clean_val(r.growth_day, 1),
                    int(r.missing_sensors),
                ]
            )
    return rows, meta


def compute_calibration_curves(pred_df: pd.DataFrame) -> dict:
    out = {}
    for split in ["temporal", "unseen"]:
        sub = pred_df[(pred_df["split"] == split) & pred_df["stress_event_next_7d"].notna()].copy()
        y = sub["stress_event_next_7d"].to_numpy(dtype=float)
        p_cal = sub["probability"].to_numpy(dtype=float)
        p_raw = sub["raw_probability"].to_numpy(dtype=float)

        bins_cal = []
        bins_raw = []
        for b in range(10):
            lo, hi = b * 0.1, (b + 1) * 0.1
            m_cal = (p_cal >= lo) & (p_cal <= hi if b == 9 else p_cal < hi)
            if m_cal.any():
                bins_cal.append(
                    {
                        "bin": f"{int(lo*100)}-{int(hi*100)}%",
                        "mid": round((lo + hi) / 2, 2),
                        "n": int(m_cal.sum()),
                        "pred": round(float(p_cal[m_cal].mean()), 5),
                        "actual": round(float(y[m_cal].mean()), 5),
                    }
                )
            else:
                bins_cal.append({"bin": f"{int(lo*100)}-{int(hi*100)}%", "mid": round((lo + hi) / 2, 2), "n": 0, "pred": None, "actual": None})

            m_raw = (p_raw >= lo) & (p_raw <= hi if b == 9 else p_raw < hi)
            if m_raw.any():
                bins_raw.append(
                    {
                        "bin": f"{int(lo*100)}-{int(hi*100)}%",
                        "n": int(m_raw.sum()),
                        "pred": round(float(p_raw[m_raw].mean()), 5),
                        "actual": round(float(y[m_raw].mean()), 5),
                    }
                )
            else:
                bins_raw.append({"bin": f"{int(lo*100)}-{int(hi*100)}%", "n": 0, "pred": None, "actual": None})

        out[split] = {"calibrated": bins_cal, "raw": bins_raw, "n": int(len(sub)), "events": int(y.sum())}
    return out


def compute_capacity_curves(pred_df: pd.DataFrame, dec_df: pd.DataFrame) -> dict:
    merged = pred_df[["record_id", "split", "probability", "stress_event_next_7d", "yield_loss_pct_next_7d"]].merge(
        dec_df[["record_id", "guarded_saving", "expected_saving"]], on="record_id", how="left"
    )
    curves = {}
    caps = list(range(1, 51))
    for split in ["temporal", "unseen"]:
        sub = merged[(merged["split"] == split) & merged["stress_event_next_7d"].notna()].copy()
        n_total = len(sub)
        total_events = int(sub["stress_event_next_7d"].sum())

        prob_sorted = sub.sort_values("probability", ascending=False)["stress_event_next_7d"].to_numpy(dtype=int)
        guard_sorted = sub.sort_values("guarded_saving", ascending=False)["stress_event_next_7d"].to_numpy(dtype=int)

        prob_cum = np.cumsum(prob_sorted)
        guard_cum = np.cumsum(guard_sorted)

        points = []
        for cap_pct in caps:
            k = max(1, (n_total * cap_pct) // 100)
            tp_p = int(prob_cum[k - 1])
            fp_p = k - tp_p
            fn_p = total_events - tp_p

            tp_g = int(guard_cum[k - 1])
            fp_g = k - tp_g
            fn_g = total_events - tp_g

            points.append(
                {
                    "cap": cap_pct,
                    "visits": k,
                    "prob": {"tp": tp_p, "fp": fp_p, "fn": fn_p},
                    "guarded": {"tp": tp_g, "fp": fp_g, "fn": fn_g},
                }
            )
        curves[split] = {"n_labelled": n_total, "total_events": total_events, "points": points}
    return curves


def compute_loss_diagnostics(pred_df: pd.DataFrame) -> dict:
    out = {}
    for split in ["temporal", "unseen"]:
        sub = pred_df[(pred_df["split"] == split) & pred_df["yield_loss_pct_next_7d"].notna()].copy()
        y_true = sub["yield_loss_pct_next_7d"].to_numpy(dtype=float)
        y_pred = sub["loss_pct"].to_numpy(dtype=float)
        lo = sub["lower"].to_numpy(dtype=float)
        hi = sub["upper"].to_numpy(dtype=float)
        covered = (y_true >= lo) & (y_true <= hi)
        abs_err = np.abs(y_true - y_pred)

        buckets = [
            ("Zero (0%)", y_true == 0),
            ("Mild (0–10%)", (y_true > 0) & (y_true < 10)),
            ("Moderate (10–20%)", (y_true >= 10) & (y_true < 20)),
            ("Severe (≥20%)", y_true >= 20),
        ]
        rows = []
        for label, mask in buckets:
            cnt = int(mask.sum())
            rows.append(
                {
                    "bucket": label,
                    "n": cnt,
                    "mean_actual": round(float(y_true[mask].mean()), 3) if cnt else 0.0,
                    "mean_pred": round(float(y_pred[mask].mean()), 3) if cnt else 0.0,
                    "mae": round(float(abs_err[mask].mean()), 3) if cnt else 0.0,
                    "coverage": round(float(covered[mask].mean()), 4) if cnt else 0.0,
                    "mean_width": round(float((hi[mask] - lo[mask]).mean()), 3) if cnt else 0.0,
                }
            )
        out[split] = rows
    return out


def compute_population_overview(all_dec_path: Path) -> dict:
    usecols = ["split", "segment", "evidence_state", "farm_id", "crop_type", "probability", "loss_pct", "review"]
    hist_bins = [0] * 12  # 0.00-0.05, 0.05-0.10, ..., 0.55-0.60+
    split_counts: dict[str, int] = {}
    split_review: dict[str, int] = {}
    seg_counts: dict[str, int] = {}
    seg_review: dict[str, int] = {}
    ev_counts: dict[str, int] = {}
    ev_review: dict[str, int] = {}

    for chunk in pd.read_csv(all_dec_path, usecols=usecols, chunksize=100_000):
        probs = chunk["probability"].to_numpy(dtype=float)
        b_idx = np.clip((probs * 20).astype(int), 0, 11)
        counts = np.bincount(b_idx, minlength=12)
        for i in range(12):
            hist_bins[i] += int(counts[i])

        for col, d_all, d_rev in [
            ("split", split_counts, split_review),
            ("segment", seg_counts, seg_review),
            ("evidence_state", ev_counts, ev_review),
        ]:
            vc = chunk[col].value_counts()
            for k, v in vc.items():
                d_all[str(k)] = d_all.get(str(k), 0) + int(v)
            vc_r = chunk.loc[chunk["review"] == True, col].value_counts()  # noqa: E712
            for k, v in vc_r.items():
                d_rev[str(k)] = d_rev.get(str(k), 0) + int(v)

    risk_hist = []
    for i in range(12):
        lo = i * 5
        hi = (i + 1) * 5
        label = f"{lo}-{hi}%" if i < 11 else "55%+"
        risk_hist.append({"bin": label, "count": hist_bins[i]})

    return {
        "risk_histogram": risk_hist,
        "by_split": [{"name": k, "eligible": split_counts[k], "selected": split_review.get(k, 0)} for k in SPLITS if k in split_counts],
        "by_segment": [{"name": k, "eligible": seg_counts[k], "selected": seg_review.get(k, 0)} for k in sorted(seg_counts)],
        "by_evidence": [{"name": k, "eligible": ev_counts[k], "selected": ev_review.get(k, 0)} for k in ["HIGH CONFIDENCE", "MODERATE", "WEAK EVIDENCE / UNCERTAIN"] if k in ev_counts],
    }


def main() -> None:
    print("Loading queues and held-out parquet artifacts...", flush=True)
    final_q = pd.read_csv(OUT / "final_review_queue.csv")
    fwd_q = pd.read_csv(OUT / "forward_test_queue.csv")
    pred_df = pd.read_parquet(OUT / "model_predictions.parquet")
    dec_df = pd.read_parquet(OUT / "heldout_decisions.parquet")

    print("Encoding replay & forward queues...", flush=True)
    replay_rows, replay_meta = encode_queue_rows(final_q, include_meta=True)
    fwd_rows, fwd_meta = encode_queue_rows(fwd_q, include_meta=True)

    print("Computing calibration, capacity sweep, loss tail, and 468k population distributions...", flush=True)
    calibration = compute_calibration_curves(pred_df)
    capacity_curves = compute_capacity_curves(pred_df, dec_df)
    loss_diagnostics = compute_loss_diagnostics(pred_df)
    pop_overview = compute_population_overview(OUT / "all_record_decisions.csv")

    exec_json = json.loads((REPORT / "execution.json").read_text(encoding="utf-8"))
    end_to_end = json.loads((REPORT / "end_to_end.json").read_text(encoding="utf-8"))
    selected_cfg = (ROOT / "models" / "selected.txt").read_text(encoding="utf-8").strip()

    dash_data = {
        "meta": {
            "selected_config": selected_cfg,
            "splits": SPLITS,
            "configs": CONFIGS,
            "end_to_end": end_to_end,
            "execution": exec_json,
        },
        "sponsor_summary": read_csv_records(OUT / "sponsor_summary.csv"),
        "reconciliation_summary": read_csv_records(OUT / "reconciliation_summary.csv"),
        "disposition": read_csv_records(REPORT / "disposition.csv"),
        "split_summary": read_csv_records(REPORT / "split_summary.csv"),
        "model_comparison": read_csv_records(REPORT / "model_comparison.csv"),
        "model_runtime": read_csv_records(REPORT / "model_runtime.csv"),
        "crossfit_audit": read_csv_records(REPORT / "crossfit_audit.csv"),
        "cluster_diagnostics": read_csv_records(REPORT / "cluster_diagnostics.csv"),
        "plot_segmentation": read_csv_records(OUT / "plot_segmentation_summary.csv"),
        "strategy_costs": read_csv_records(OUT / "strategy_cost_comparison.csv"),
        "labelled_costs": read_csv_records(OUT / "labelled_strategy_costs.csv"),
        "subgroup_errors": read_csv_records(OUT / "subgroup_errors.csv"),
        "failure_tests": read_csv_records(OUT / "failure_tests.csv"),
        "adversarial_tests": read_csv_records(OUT / "adversarial_tests.csv"),
        "release_decision": read_csv_records(REPORT / "release_decision.csv"),
        "data_quality": read_csv_records(REPORT / "data_quality_report.csv"),
        "benchmarks": read_csv_records(REPORT / "benchmarks.csv"),
        "feature_dictionary": read_csv_records(OUT / "feature_dictionary.csv"),
        "numeric_profile": read_csv_records(REPORT / "numeric_profile.csv"),
        "note_vocabulary": read_csv_records(REPORT / "note_vocabulary.csv"),
        "sensor_sensitivity": read_csv_records(REPORT / "sensor_sensitivity.csv"),
        "observed_at_dist": read_csv_records(REPORT / "observed_at_distribution.csv"),
        "verification": read_csv_records(REPORT / "verification.csv"),
        "calibration": calibration,
        "capacity_curves": capacity_curves,
        "loss_diagnostics": loss_diagnostics,
        "population": pop_overview,
        "replay_meta": replay_meta,
        "fwd_rows": fwd_rows,
        "fwd_meta": fwd_meta,
    }

    template = (ROOT / "dashboard_template.html").read_text(encoding="utf-8")
    rows_json = json.dumps(replay_rows, separators=(",", ":"))
    dash_json = json.dumps(dash_data, separators=(",", ":"))

    assert "__ROWS_JSON__" in template and "__DASH_JSON__" in template
    html = template.replace("__ROWS_JSON__", rows_json).replace("__DASH_JSON__", dash_json)

    out_path = ROOT / "review.html"
    out_path.write_text(html, encoding="utf-8")

    # Verify compatibility with verify.py line 204-205
    extracted = out_path.read_text(encoding="utf-8").split("const rows=", 1)[1].split(",el=id=>", 1)[0]
    parsed = json.loads(extracted)
    assert [r[1] for r in parsed] == final_q["record_id"].tolist(), "Record ID order mismatch!"

    print(
        f"Successfully generated {out_path.name} ({out_path.stat().st_size / (1024*1024):.2f} MiB) "
        f"with {len(replay_rows):,} replay rows and {len(fwd_rows):,} forward rows.",
        flush=True,
    )


if __name__ == "__main__":
    main()
