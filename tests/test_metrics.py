import numpy as np

from mdsed.metrics import evaluate_predictions


def test_evaluate_predictions_masks_missing_labels():
    y_true = np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float)
    y_prob = np.array([[0.9, 0.2], [0.1, 0.8], [0.3, 0.4], [0.7, 0.5]], dtype=float)
    mask = np.array([[1, 1], [1, 1], [1, 0], [0, 0]], dtype=float)

    by_target, summary = evaluate_predictions(y_true, y_prob, mask, ["a", "b"])

    assert list(by_target["target"]) == ["a", "b"]
    assert by_target.loc[0, "n"] == 3
    assert by_target.loc[1, "n"] == 2
    assert summary["macro_auroc"] > 0.9

