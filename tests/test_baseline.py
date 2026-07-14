from pathlib import Path

from mdsed.baseline import fit_tabular_logistic_baseline, predict_tabular_baseline
from mdsed.config import load_config
from mdsed.data import build_datasets
from mdsed.synthetic_data import generate_synthetic_dataset


def test_tabular_baseline_predicts_all_targets(tmp_path: Path):
    data_dir = tmp_path / "smoke"
    generate_synthetic_dataset(data_dir, n_samples=120, signal_length=64, seed=321)
    config = load_config("configs/smoke.yaml")
    config["data"]["csv_path"] = str(data_dir / "mds_ed.csv")
    config["data"]["ecg_root"] = str(data_dir)
    config["data"]["use_ecg"] = False
    config["data"]["signal_length"] = 64

    bundle = build_datasets(config)
    estimators = fit_tabular_logistic_baseline(bundle.train, max_iter=100, seed=321)
    predictions = predict_tabular_baseline(estimators, bundle.test)

    assert predictions.shape == bundle.test.targets.shape
    assert predictions.min() >= 0.0
    assert predictions.max() <= 1.0

