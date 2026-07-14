from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config
from .data import FEATURE_PREFIXES
from .labels import DETERIORATION_LABELS, normalize_targets, ordered_target_columns
from .utils import ensure_dir, to_jsonable, write_json


Issue = dict[str, str]


def add_issue(issues: list[Issue], severity: str, check: str, message: str) -> None:
    issues.append({"severity": severity, "check": check, "message": message})


def _path_exists(path_value: str | Path | None) -> bool:
    return bool(path_value) and Path(path_value).exists()


def _split_masks(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, pd.Series]:
    fold_column = config["data"]["fold_column"]
    return {
        split: df[fold_column].isin(config["data"][f"{split}_folds"])
        for split in ["train", "val", "test"]
    }


def check_dataset_file(config: dict[str, Any], issues: list[Issue]) -> pd.DataFrame | None:
    csv_path = Path(config["data"]["csv_path"])
    if not csv_path.exists():
        add_issue(issues, "error", "dataset_file", f"CSV not found: {csv_path}")
        return None
    try:
        return pd.read_csv(csv_path, low_memory=False)
    except Exception as exc:
        add_issue(issues, "error", "dataset_file", f"Could not read CSV: {exc}")
        return None


def check_splits(df: pd.DataFrame, config: dict[str, Any], issues: list[Issue]) -> dict[str, Any]:
    fold_column = config["data"]["fold_column"]
    if fold_column not in df.columns:
        add_issue(issues, "error", "splits", f"Fold column missing: {fold_column}")
        return {}

    masks = _split_masks(df, config)
    summary: dict[str, Any] = {}
    seen_folds: dict[Any, str] = {}
    for split, mask in masks.items():
        folds = config["data"][f"{split}_folds"]
        summary[split] = {
            "configured_folds": folds,
            "rows": int(mask.sum()),
            "observed_folds": sorted(pd.Series(df.loc[mask, fold_column]).dropna().unique().tolist()),
        }
        if summary[split]["rows"] == 0:
            add_issue(issues, "error", "splits", f"{split} split has zero rows.")
        for fold in folds:
            if fold in seen_folds:
                add_issue(
                    issues,
                    "error",
                    "splits",
                    f"Fold {fold!r} appears in both {seen_folds[fold]} and {split}.",
                )
            seen_folds[fold] = split

    id_column = next(
        (column for column in ["general_subject_id", "subject_id"] if column in df.columns),
        None,
    )
    if id_column:
        split_ids = {
            split: set(df.loc[mask, id_column].dropna().astype(str)) for split, mask in masks.items()
        }
        for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = split_ids[left] & split_ids[right]
            if overlap:
                add_issue(
                    issues,
                    "warning",
                    "patient_overlap",
                    f"{len(overlap)} {id_column} values appear in both {left} and {right}.",
                )
    return summary


def check_targets(df: pd.DataFrame, config: dict[str, Any], issues: list[Issue]) -> dict[str, Any]:
    prefix = config["data"]["target_prefix"]
    try:
        target_columns = ordered_target_columns(df, prefix)
    except ValueError as exc:
        add_issue(issues, "error", "targets", str(exc))
        return {}

    expected = [f"{prefix}{label}" for label in DETERIORATION_LABELS]
    missing_expected = [column for column in expected if column not in df.columns]
    if missing_expected:
        add_issue(
            issues,
            "error",
            "targets",
            f"Missing expected deterioration columns: {', '.join(missing_expected)}",
        )

    targets = normalize_targets(df, target_columns)
    invalid_columns = []
    for column in target_columns:
        values = pd.to_numeric(df[column], errors="coerce")
        valid_values = values.dropna().unique()
        invalid = [value for value in valid_values if value not in {-999, 0, 1, 0.0, 1.0, -999.0}]
        if invalid:
            invalid_columns.append(column)
    if invalid_columns:
        add_issue(
            issues,
            "error",
            "targets",
            f"Targets contain values outside 0, 1, -999, or NaN: {', '.join(invalid_columns)}",
        )

    rows = []
    for idx, column in enumerate(target_columns):
        values = targets[:, idx]
        valid = np.isfinite(values)
        positives = int(np.sum(values[valid] == 1))
        negatives = int(np.sum(values[valid] == 0))
        if positives == 0 or negatives == 0:
            add_issue(
                issues,
                "warning",
                "target_balance",
                f"{column} has positives={positives}, negatives={negatives}; AUROC may be undefined.",
            )
        rows.append(
            {
                "target": column.removeprefix(prefix),
                "valid_rows": int(valid.sum()),
                "missing_rows": int((~valid).sum()),
                "missing_rate": float((~valid).mean()),
                "positives": positives,
                "negatives": negatives,
                "prevalence": float(positives / max(valid.sum(), 1)),
            }
        )

    return {
        "target_count": len(target_columns),
        "missing_expected": missing_expected,
        "targets": rows,
    }


def check_features(df: pd.DataFrame, target_columns: list[str], issues: list[Issue]) -> dict[str, Any]:
    feature_columns = [
        column
        for column in df.columns
        if column not in target_columns and column.startswith(FEATURE_PREFIXES)
    ]
    if not feature_columns:
        add_issue(
            issues,
            "error",
            "features",
            f"No feature columns found with prefixes: {', '.join(FEATURE_PREFIXES)}",
        )
        return {}

    rows = []
    non_numeric = []
    high_missing = []
    all_missing = []
    low_variance = []
    for column in feature_columns:
        numeric = pd.to_numeric(df[column], errors="coerce")
        missing_rate = float(numeric.isna().mean())
        unique = int(numeric.dropna().nunique())
        if numeric.notna().sum() == 0:
            all_missing.append(column)
        elif missing_rate > 0.95:
            high_missing.append(column)
        if unique <= 1:
            low_variance.append(column)
        if df[column].notna().any() and numeric.notna().sum() == 0:
            non_numeric.append(column)
        rows.append(
            {
                "feature": column,
                "missing_rate": missing_rate,
                "numeric_non_null": int(numeric.notna().sum()),
                "unique_values": unique,
            }
        )

    if non_numeric:
        add_issue(issues, "warning", "features", f"Non-numeric feature columns: {', '.join(non_numeric[:20])}")
    if all_missing:
        add_issue(issues, "error", "features", f"All-missing feature columns: {', '.join(all_missing[:20])}")
    if high_missing:
        add_issue(issues, "warning", "features", f"High-missing feature columns: {', '.join(high_missing[:20])}")
    if low_variance:
        add_issue(issues, "warning", "features", f"Low-variance feature columns: {', '.join(low_variance[:20])}")

    by_prefix = {
        prefix.rstrip("_"): int(sum(column.startswith(prefix) for column in feature_columns))
        for prefix in FEATURE_PREFIXES
    }
    return {
        "feature_count": len(feature_columns),
        "by_prefix": by_prefix,
        "high_missing_count": len(high_missing),
        "low_variance_count": len(low_variance),
        "features": rows,
    }


def check_ecg(df: pd.DataFrame, config: dict[str, Any], issues: list[Issue], sample_ecg: int) -> dict[str, Any]:
    data_cfg = config["data"]
    if not bool(data_cfg.get("use_ecg", False)):
        return {"use_ecg": False, "status": "disabled"}

    ecg_root = Path(data_cfg.get("ecg_root", "."))
    path_column = data_cfg.get("ecg_path_column")
    memmap_path_value = data_cfg.get("memmap_path")
    memmap_path = Path(memmap_path_value) if memmap_path_value else None
    summary: dict[str, Any] = {
        "use_ecg": True,
        "ecg_root": str(ecg_root),
        "ecg_path_column": path_column,
        "memmap_path": str(memmap_path) if memmap_path else None,
        "sampled_paths": 0,
        "existing_paths": 0,
        "loaded_arrays": 0,
        "shape_examples": [],
    }

    if memmap_path:
        summary["memmap_exists"] = memmap_path.exists()
        meta_path = memmap_path.parent / f"{memmap_path.stem}_meta.npz"
        summary["memmap_meta_exists"] = meta_path.exists()
        if not memmap_path.exists():
            add_issue(issues, "warning", "ecg", f"Configured memmap does not exist: {memmap_path}")
    if path_column not in df.columns:
        if not _path_exists(memmap_path):
            add_issue(issues, "error", "ecg", f"ECG path column missing and no memmap found: {path_column}")
        return summary

    values = df[path_column].dropna().head(sample_ecg)
    summary["sampled_paths"] = int(len(values))
    for value in values:
        path = Path(str(value))
        if not path.is_absolute():
            path = ecg_root / path
        if not path.exists():
            continue
        summary["existing_paths"] += 1
        try:
            arr = np.load(path, allow_pickle=False)
            summary["loaded_arrays"] += 1
            summary["shape_examples"].append(list(arr.shape))
        except Exception as exc:
            add_issue(issues, "warning", "ecg", f"Could not load sampled ECG {path}: {exc}")

    if summary["sampled_paths"] == 0 and not _path_exists(memmap_path):
        add_issue(issues, "error", "ecg", f"No ECG values found in column {path_column}.")
    elif summary["existing_paths"] == 0 and not _path_exists(memmap_path):
        add_issue(issues, "error", "ecg", "No sampled ECG paths exist and no memmap is available.")

    expected_channels = int(data_cfg.get("signal_channels", 12))
    for shape in summary["shape_examples"]:
        if expected_channels not in shape:
            add_issue(
                issues,
                "warning",
                "ecg_shape",
                f"Sampled ECG shape {shape} does not include expected channel count {expected_channels}.",
            )
    return summary


def check_time_windows(df: pd.DataFrame, issues: list[Issue]) -> dict[str, Any]:
    candidates = {
        "ecg_time": ["general_ecg_time", "ecg_time"],
        "intime": ["general_intime", "intime"],
        "ninety_min": ["general_90min", "90min"],
    }
    found = {
        key: next((column for column in columns if column in df.columns), None)
        for key, columns in candidates.items()
    }
    if not all(found.values()):
        return {"available": False, "columns": found}

    ecg_time = pd.to_datetime(df[found["ecg_time"]], errors="coerce")
    intime = pd.to_datetime(df[found["intime"]], errors="coerce")
    ninety_min = pd.to_datetime(df[found["ninety_min"]], errors="coerce")
    valid = ecg_time.notna() & intime.notna() & ninety_min.notna()
    outside = valid & ((ecg_time < intime) | (ecg_time > ninety_min))
    if outside.any():
        add_issue(
            issues,
            "error",
            "time_window",
            f"{int(outside.sum())} rows have ECG time outside the first 90-minute ED window.",
        )
    return {
        "available": True,
        "columns": found,
        "valid_time_rows": int(valid.sum()),
        "outside_90min_rows": int(outside.sum()),
    }


def build_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Data Preflight Report",
        "",
        f"Status: `{report['status']}`",
        "",
        "## Dataset",
        "",
        f"- CSV: `{report['dataset'].get('csv_path')}`",
        f"- Rows: `{report['dataset'].get('rows')}`",
        f"- Columns: `{report['dataset'].get('columns')}`",
        "",
        "## Splits",
        "",
    ]
    for split, details in report.get("splits", {}).items():
        lines.append(f"- {split}: `{details['rows']}` rows, folds `{details['observed_folds']}`")

    lines.extend(
        [
            "",
            "## Targets",
            "",
            f"- Target count: `{report.get('targets', {}).get('target_count')}`",
            "",
            "## Features",
            "",
            f"- Feature count: `{report.get('features', {}).get('feature_count')}`",
            f"- By prefix: `{report.get('features', {}).get('by_prefix')}`",
            "",
            "## ECG",
            "",
            f"- Use ECG: `{report.get('ecg', {}).get('use_ecg')}`",
            f"- Existing sampled paths: `{report.get('ecg', {}).get('existing_paths')}`",
            f"- Loaded arrays: `{report.get('ecg', {}).get('loaded_arrays')}`",
            "",
            "## Issues",
            "",
        ]
    )
    if not report["issues"]:
        lines.append("- No issues found.")
    else:
        for issue in report["issues"]:
            lines.append(f"- `{issue['severity']}` `{issue['check']}`: {issue['message']}")
    return "\n".join(lines)


def run_preflight(config: dict[str, Any], sample_ecg: int = 20) -> dict[str, Any]:
    issues: list[Issue] = []
    df = check_dataset_file(config, issues)
    if df is None:
        return {
            "status": "fail",
            "dataset": {"csv_path": config["data"].get("csv_path")},
            "issues": issues,
        }

    target_columns: list[str] = []
    try:
        target_columns = ordered_target_columns(df, config["data"]["target_prefix"])
    except ValueError:
        pass

    report = {
        "status": "pass",
        "dataset": {
            "csv_path": config["data"]["csv_path"],
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "splits": check_splits(df, config, issues),
        "targets": check_targets(df, config, issues),
        "features": check_features(df, target_columns, issues),
        "ecg": check_ecg(df, config, issues, sample_ecg),
        "time_windows": check_time_windows(df, issues),
        "issues": issues,
    }
    severities = {issue["severity"] for issue in issues}
    if "error" in severities:
        report["status"] = "fail"
    elif "warning" in severities:
        report["status"] = "warn"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MDS-ED data readiness before training.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Directory for preflight reports.")
    parser.add_argument("--sample-ecg", type=int, default=20, help="Number of ECG path rows to sample.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors.")
    args = parser.parse_args()

    config = load_config(args.config)
    report = run_preflight(config, sample_ecg=args.sample_ecg)
    output_dir = ensure_dir(args.output_dir or Path(config["project"]["output_dir"]) / "preflight")
    write_json(to_jsonable(report), output_dir / "preflight_report.json")
    (output_dir / "preflight_report.md").write_text(build_markdown_report(report), encoding="utf-8")

    print(f"status={report['status']}")
    print(f"issues={len(report['issues'])}")
    print(f"Wrote preflight report to {output_dir}")
    if report["status"] == "fail" or (args.strict and report["status"] == "warn"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

