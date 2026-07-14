from __future__ import annotations

import numpy as np
import pandas as pd


DETERIORATION_LABELS = [
    "severe_hypoxemia",
    "ecmo",
    "vasopressors",
    "inotropes",
    "mechanical_ventilation",
    "cardiac_arrest",
    "icu_24h",
    "icu_stay",
    "mortality_1d",
    "mortality_7d",
    "mortality_28d",
    "mortality_90d",
    "mortality_180d",
    "mortality_365d",
    "mortality_stay",
]


def ordered_target_columns(df: pd.DataFrame, prefix: str = "deterioration_") -> list[str]:
    preferred = [f"{prefix}{label}" for label in DETERIORATION_LABELS]
    present = [column for column in preferred if column in df.columns]
    extras = sorted(
        column for column in df.columns if column.startswith(prefix) and column not in present
    )
    columns = present + extras
    if not columns:
        raise ValueError(
            f"No target columns found with prefix {prefix!r}. "
            "For MDS-ED deterioration, expected columns like deterioration_icu_24h."
        )
    return columns


def normalize_targets(df: pd.DataFrame, target_columns: list[str]) -> np.ndarray:
    targets = df[target_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32).copy()
    targets[targets == -999.0] = np.nan
    return targets


def label_names_from_columns(target_columns: list[str], prefix: str = "deterioration_") -> list[str]:
    return [column.removeprefix(prefix) for column in target_columns]
