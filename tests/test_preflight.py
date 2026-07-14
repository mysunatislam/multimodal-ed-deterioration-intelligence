from pathlib import Path

from mdsed.config import load_config
from mdsed.preflight import build_markdown_report, run_preflight
from mdsed.synthetic_data import generate_synthetic_dataset


def test_preflight_passes_on_synthetic_data(tmp_path: Path):
    data_dir = tmp_path / "smoke"
    generate_synthetic_dataset(data_dir, n_samples=120, signal_length=64, seed=2026)
    config = load_config("configs/smoke.yaml")
    config["data"]["csv_path"] = str(data_dir / "mds_ed.csv")
    config["data"]["ecg_root"] = str(data_dir)
    config["data"]["signal_length"] = 64

    report = run_preflight(config, sample_ecg=5)
    markdown = build_markdown_report(report)

    assert report["status"] in {"pass", "warn"}
    assert report["dataset"]["rows"] == 120
    assert report["targets"]["target_count"] == 15
    assert report["ecg"]["existing_paths"] == 5
    assert "Data Preflight Report" in markdown

