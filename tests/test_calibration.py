import numpy as np
import pandas as pd

from mdsed.calibration import (
    arrays_from_predictions,
    calibrate_predictions,
    choose_thresholds,
    fit_calibrator,
)


def _prediction_frame(prefix: str = ""):
    return pd.DataFrame(
        {
            "prob_icu_24h": [0.05, 0.2, 0.8, 0.9, 0.4, 0.7],
            "label_icu_24h": [0, 0, 1, 1, 0, 1],
            "mask_icu_24h": [1, 1, 1, 1, 1, 1],
            "prob_mortality_7d": [0.1, 0.3, 0.2, 0.6, 0.8, 0.9],
            "label_mortality_7d": [0, 0, 0, 1, 1, 1],
            "mask_mortality_7d": [1, 1, 1, 1, 1, 1],
        }
    )


def test_fit_calibrator_and_thresholds():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.2, 0.4, 0.7, 0.8, 0.9])
    calibrator = fit_calibrator(y, p, method="auto")
    calibrated = calibrator.predict(p)
    thresholds = choose_thresholds(y, calibrated, [0.9])

    assert calibrated.shape == p.shape
    assert np.all((calibrated >= 0) & (calibrated <= 1))
    assert any(row["operating_point"] == "specificity_0.90" for row in thresholds)


def test_calibrate_predictions_outputs_tables():
    val_df = _prediction_frame()
    test_df = _prediction_frame()
    labels, probs, masks = arrays_from_predictions(val_df, ["icu_24h", "mortality_7d"])
    result = calibrate_predictions(val_df, test_df, method="identity", specificity_targets=[0.9], bins=5)

    assert labels.shape == probs.shape == masks.shape
    assert set(result["calibration"]["target"]) == {"icu_24h", "mortality_7d"}
    assert not result["thresholds"].empty
    assert not result["test_operating_points"].empty
    assert result["test_calibrated"].shape == probs.shape
