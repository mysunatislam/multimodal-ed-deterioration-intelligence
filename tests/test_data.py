from pathlib import Path

from mdsed.config import load_config
from mdsed.data import build_datasets
from mdsed.synthetic_data import generate_synthetic_dataset


def test_build_datasets_from_synthetic_data(tmp_path: Path):
    data_dir = tmp_path / "smoke"
    generate_synthetic_dataset(data_dir, n_samples=80, signal_length=64, seed=123)
    config = load_config("configs/smoke.yaml")
    config["data"]["csv_path"] = str(data_dir / "mds_ed.csv")
    config["data"]["ecg_root"] = str(data_dir)
    config["data"]["signal_length"] = 64

    bundle = build_datasets(config)

    assert len(bundle.target_columns) == 15
    assert bundle.preprocessor.n_features > 0
    sample = bundle.train[0]
    assert sample["ecg"].shape == (12, 64)
    assert sample["labels"].shape[0] == 15

