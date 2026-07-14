from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .labels import normalize_targets, ordered_target_columns


FEATURE_PREFIXES = ("biometrics_", "demographics_", "labvalues_", "vitals_")


@dataclass
class DatasetBundle:
    train: "MDSDataset"
    val: "MDSDataset"
    test: "MDSDataset"
    preprocessor: "TabularPreprocessor"
    target_columns: list[str]
    feature_columns: list[str]


class TabularPreprocessor:
    def __init__(self, add_missing_indicators: bool = True):
        self.add_missing_indicators = add_missing_indicators
        self.feature_columns: list[str] = []
        self.indicator_columns: list[str] = []
        self.medians: dict[str, float] = {}
        self.means: dict[str, float] = {}
        self.stds: dict[str, float] = {}
        self.output_columns: list[str] = []

    def fit(self, df: pd.DataFrame, target_columns: list[str]) -> "TabularPreprocessor":
        candidates = [
            column
            for column in df.columns
            if column not in target_columns and column.startswith(FEATURE_PREFIXES)
        ]

        feature_columns: list[str] = []
        numeric = {}
        for column in candidates:
            series = pd.to_numeric(df[column], errors="coerce")
            if series.notna().any():
                feature_columns.append(column)
                numeric[column] = series

        if not feature_columns:
            raise ValueError(
                "No usable tabular feature columns found. Expected prefixes: "
                f"{', '.join(FEATURE_PREFIXES)}"
            )

        self.feature_columns = feature_columns
        frame = pd.DataFrame(numeric)
        self.indicator_columns = [
            column for column in feature_columns if self.add_missing_indicators and frame[column].isna().any()
        ]

        for column in feature_columns:
            median = frame[column].median()
            if pd.isna(median):
                median = 0.0
            filled = frame[column].fillna(float(median))
            mean = filled.mean()
            std = filled.std(ddof=0)
            self.medians[column] = float(median)
            self.means[column] = float(0.0 if pd.isna(mean) else mean)
            self.stds[column] = float(1.0 if pd.isna(std) or std == 0 else std)

        self.output_columns = list(feature_columns) + [f"{column}__missing" for column in self.indicator_columns]
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.feature_columns:
            raise RuntimeError("TabularPreprocessor must be fitted before transform.")

        arrays: list[np.ndarray] = []
        for column in self.feature_columns:
            series = pd.to_numeric(df[column], errors="coerce") if column in df else pd.Series(np.nan, index=df.index)
            values = series.fillna(self.medians[column]).to_numpy(dtype=np.float32)
            values = (values - self.means[column]) / self.stds[column]
            arrays.append(values)

        for column in self.indicator_columns:
            series = pd.to_numeric(df[column], errors="coerce") if column in df else pd.Series(np.nan, index=df.index)
            arrays.append(series.isna().to_numpy(dtype=np.float32))

        return np.stack(arrays, axis=1).astype(np.float32)

    @property
    def n_features(self) -> int:
        return len(self.output_columns)


class ECGStore:
    def __init__(
        self,
        ecg_root: str | Path,
        ecg_path_column: str | None,
        memmap_path: str | Path | None,
        memmap_index_column: str,
        signal_length: int,
        signal_channels: int,
    ):
        self.ecg_root = Path(ecg_root)
        self.ecg_path_column = ecg_path_column
        self.memmap_path = Path(memmap_path) if memmap_path else None
        self.memmap_index_column = memmap_index_column
        self.signal_length = signal_length
        self.signal_channels = signal_channels
        self._array_cache: np.ndarray | None = None
        self._memmap_meta: dict[str, Any] | None = None

        if self.memmap_path and self.memmap_path.exists():
            meta_path = self.memmap_path.parent / f"{self.memmap_path.stem}_meta.npz"
            if meta_path.exists():
                self._memmap_meta = dict(np.load(meta_path, allow_pickle=True))
            else:
                self._array_cache = np.load(self.memmap_path, mmap_mode="r", allow_pickle=False)

    def has_backing_data(self, df: pd.DataFrame, max_checks: int = 50) -> bool:
        if self.memmap_path and self.memmap_path.exists():
            return True
        if not self.ecg_path_column or self.ecg_path_column not in df.columns:
            return False
        for value in df[self.ecg_path_column].dropna().head(max_checks):
            path = Path(str(value))
            if not path.is_absolute():
                path = self.ecg_root / path
            if path.exists():
                return True
        return False

    def load(self, row: pd.Series) -> np.ndarray:
        signal: np.ndarray | None = None

        if self.ecg_path_column and self.ecg_path_column in row and pd.notna(row[self.ecg_path_column]):
            path = Path(str(row[self.ecg_path_column]))
            if not path.is_absolute():
                path = self.ecg_root / path
            if path.exists():
                signal = np.load(path, allow_pickle=False)

        if signal is None and self.memmap_path and self.memmap_path.exists():
            signal = self._load_memmap(row)

        if signal is None:
            signal = np.zeros((self.signal_length, self.signal_channels), dtype=np.float32)

        return self._standardize_shape(signal)

    def _load_memmap(self, row: pd.Series) -> np.ndarray:
        if self.memmap_index_column not in row:
            raise KeyError(f"Memmap index column {self.memmap_index_column!r} not found.")
        index = int(row[self.memmap_index_column])

        if self._array_cache is not None:
            return np.asarray(self._array_cache[index])

        if self._memmap_meta is None or self.memmap_path is None:
            raise RuntimeError("Memmap metadata is not available.")

        meta = self._memmap_meta
        file_idx = int(meta["file_idx"][index])
        start = int(meta["start"][index])
        length = int(meta["length"][index])
        dtype = np.dtype(str(meta["dtype"]))
        filenames = np.asarray(meta["filenames"])
        filename = str(filenames[file_idx], encoding="utf-8") if isinstance(filenames[file_idx], bytes) else str(filenames[file_idx])
        shape = tuple(int(x) for x in np.asarray(meta["shape"][file_idx]).ravel())
        mem = np.memmap(self.memmap_path.parent / filename, dtype=dtype, mode="r", shape=shape)
        signal = np.asarray(mem[start : start + length]).copy()
        del mem
        return signal

    def _standardize_shape(self, signal: np.ndarray) -> np.ndarray:
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim != 2:
            signal = signal.reshape(signal.shape[0], -1)
        if signal.shape[0] == self.signal_channels and signal.shape[1] != self.signal_channels:
            signal = signal.T
        if signal.shape[1] > self.signal_channels:
            signal = signal[:, : self.signal_channels]
        elif signal.shape[1] < self.signal_channels:
            pad = np.zeros((signal.shape[0], self.signal_channels - signal.shape[1]), dtype=np.float32)
            signal = np.concatenate([signal, pad], axis=1)

        if signal.shape[0] >= self.signal_length:
            signal = signal[: self.signal_length]
        else:
            pad = np.zeros((self.signal_length - signal.shape[0], self.signal_channels), dtype=np.float32)
            signal = np.concatenate([signal, pad], axis=0)

        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
        return signal.T.astype(np.float32)


class MDSDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tabular: np.ndarray,
        targets: np.ndarray,
        target_columns: list[str],
        ecg_store: ECGStore | None,
        use_ecg: bool,
    ):
        self.df = df.reset_index(drop=True)
        self.tabular = tabular.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.target_columns = target_columns
        self.ecg_store = ecg_store
        self.use_ecg = use_ecg

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        labels = self.targets[index].copy()
        mask = ~np.isnan(labels)
        labels[~mask] = 0.0

        if self.use_ecg and self.ecg_store is not None:
            ecg = self.ecg_store.load(self.df.iloc[index])
        else:
            ecg = np.zeros((1, 1), dtype=np.float32)

        return {
            "tabular": torch.from_numpy(self.tabular[index]),
            "ecg": torch.from_numpy(ecg),
            "labels": torch.from_numpy(labels.astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.float32)),
            "index": torch.tensor(index, dtype=torch.long),
        }


def read_frame(config: dict[str, Any]) -> pd.DataFrame:
    csv_path = Path(config["data"]["csv_path"])
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found: {csv_path}. "
            "Run `python -m mdsed.synthetic_data --output data/smoke` for smoke data, "
            "or place the credentialed MDS-ED file under data/raw/."
        )
    return pd.read_csv(csv_path, low_memory=False)


def split_frame(df: pd.DataFrame, config: dict[str, Any], split: str) -> pd.DataFrame:
    data_cfg = config["data"]
    fold_column = data_cfg["fold_column"]
    if fold_column not in df.columns:
        raise KeyError(f"Fold column {fold_column!r} not found in dataset.")
    folds = data_cfg[f"{split}_folds"]
    return df[df[fold_column].isin(folds)].copy()


def build_datasets(
    config: dict[str, Any],
    preprocessor: TabularPreprocessor | None = None,
    target_columns: list[str] | None = None,
    fit_preprocessor: bool = True,
) -> DatasetBundle:
    df = read_frame(config)
    target_columns = target_columns or ordered_target_columns(df, config["data"]["target_prefix"])

    train_df = split_frame(df, config, "train")
    val_df = split_frame(df, config, "val")
    test_df = split_frame(df, config, "test")
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            f"Empty split detected: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}."
        )

    if preprocessor is None:
        preprocessor = TabularPreprocessor(
            add_missing_indicators=bool(config["data"].get("add_missing_indicators", True))
        )
    if fit_preprocessor:
        preprocessor.fit(train_df, target_columns)

    ecg_store = None
    use_ecg = bool(config["data"].get("use_ecg", False))
    if use_ecg:
        ecg_store = ECGStore(
            ecg_root=config["data"].get("ecg_root", "."),
            ecg_path_column=config["data"].get("ecg_path_column"),
            memmap_path=config["data"].get("memmap_path"),
            memmap_index_column=config["data"].get("memmap_index_column", "data"),
            signal_length=int(config["data"].get("signal_length", 1000)),
            signal_channels=int(config["data"].get("signal_channels", 12)),
        )
        if not ecg_store.has_backing_data(train_df):
            raise FileNotFoundError(
                "data.use_ecg is true, but no ECG source was found. Provide existing files in "
                "data.ecg_path_column or set data.memmap_path to the MDS-ED ECG memmap."
            )

    def make_dataset(split_df: pd.DataFrame) -> MDSDataset:
        return MDSDataset(
            df=split_df,
            tabular=preprocessor.transform(split_df),
            targets=normalize_targets(split_df, target_columns),
            target_columns=target_columns,
            ecg_store=ecg_store,
            use_ecg=use_ecg,
        )

    return DatasetBundle(
        train=make_dataset(train_df),
        val=make_dataset(val_df),
        test=make_dataset(test_df),
        preprocessor=preprocessor,
        target_columns=target_columns,
        feature_columns=preprocessor.output_columns,
    )


def build_loaders(config: dict[str, Any], bundle: DatasetBundle) -> dict[str, DataLoader]:
    training_cfg = config["training"]
    batch_size = int(training_cfg["batch_size"])
    num_workers = int(training_cfg.get("num_workers", 0))
    return {
        "train": DataLoader(
            bundle.train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "val": DataLoader(
            bundle.val,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
        "test": DataLoader(
            bundle.test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
