from pathlib import Path

import numpy as np

from mdsed.config import load_config
from mdsed.data import build_datasets
from mdsed.explain import clone_with_tabular, subset_dataset
from mdsed.synthetic_data import generate_synthetic_dataset


def test_subset_and_clone_dataset_keep_shapes(tmp_path: Path):
    data_dir = tmp_path / "smoke"
    generate_synthetic_dataset(data_dir, n_samples=100, signal_length=64, seed=777)
    config = load_config("configs/smoke.yaml")
    config["data"]["csv_path"] = str(data_dir / "mds_ed.csv")
    config["data"]["ecg_root"] = str(data_dir)
    config["data"]["signal_length"] = 64

    bundle = build_datasets(config)
    subset = subset_dataset(bundle.test, max_samples=3, seed=777)
    tabular = subset.tabular.copy()
    tabular[:, 0] = np.nan_to_num(tabular[:, 0]) + 1.0
    cloned = clone_with_tabular(subset, tabular)

    assert len(subset) == 3
    assert cloned.tabular.shape == subset.tabular.shape
    assert cloned.targets.shape == subset.targets.shape
