import numpy as np
import pandas as pd
import pytest

from fairaudit.mia import membership_risk_score


def test_generalization_gap_uses_stratified_data_and_returns_finite_losses() -> None:
    frame = pd.DataFrame({"score": [0.1, 0.2, 0.8, 0.9], "approved": [0, 0, 1, 1]})

    # The diagnostic compares a stratified train/holdout split, not membership labels.
    result = membership_risk_score(frame, seed=0)

    assert set(result) == {"train_loss", "test_loss", "gap"}
    assert all(np.isfinite(value) for value in result.values())


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_membership_risk_rejects_invalid_seed(seed) -> None:
    frame = pd.DataFrame({"score": [0.1, 0.9], "approved": [0, 1]})

    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        membership_risk_score(frame, seed=seed)


def test_membership_risk_rejects_unusable_labels_and_scores() -> None:
    one_class = pd.DataFrame({"score": [0.1, 0.2, 0.3], "approved": [0, 0, 1]})
    with pytest.raises(ValueError, match="at least two examples of each label"):
        membership_risk_score(one_class)

    invalid_score = pd.DataFrame({"score": [0.1, float("nan"), 0.3, 0.9], "approved": [0, 0, 1, 1]})
    with pytest.raises(ValueError, match="finite numeric"):
        membership_risk_score(invalid_score)


def test_membership_risk_rejects_missing_columns_and_nonbinary_labels() -> None:
    with pytest.raises(ValueError, match="required evaluation columns are missing: score"):
        membership_risk_score(pd.DataFrame({"approved": [0, 0, 1, 1]}))

    invalid_labels = pd.DataFrame({"score": [0.1, 0.2, 0.8, 0.9], "approved": [0, 0, 1, 2]})
    with pytest.raises(ValueError, match="approved must contain only binary"):
        membership_risk_score(invalid_labels)
