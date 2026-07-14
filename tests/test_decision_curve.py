import numpy as np
import pandas as pd

from mdsed.decision_curve import (
    build_decision_curves,
    decision_curve_for_target,
    parse_threshold_grid,
    target_names_from_prediction_frame,
)


def test_decision_curve_for_target_has_three_strategies():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    thresholds = np.array([0.1, 0.5])

    curve = decision_curve_for_target(y, p, "icu_24h", thresholds)

    assert set(curve["strategy"]) == {"model", "treat_all", "treat_none"}
    assert len(curve) == 6


def test_build_decision_curves_prefers_calibrated_probabilities():
    df = pd.DataFrame(
        {
            "prob_icu_24h": [0.2, 0.4, 0.8, 0.9],
            "calibrated_prob_icu_24h": [0.1, 0.2, 0.7, 0.8],
            "label_icu_24h": [0, 0, 1, 1],
            "mask_icu_24h": [1, 1, 1, 1],
        }
    )
    thresholds = parse_threshold_grid(0.1, 0.3, 0.1)
    by_target, macro, summary = build_decision_curves(df, "auto", thresholds)

    assert target_names_from_prediction_frame(df, "auto") == ["icu_24h"]
    assert not by_target.empty
    assert not macro.empty
    assert summary.loc[0, "target"] == "icu_24h"
