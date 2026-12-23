from train import compute_class_weights


def test_compute_class_weights_increases_weight_for_minority_class():
    records = [
        {"path": "paper/1.jpg", "label": "paper"},
        {"path": "paper/2.jpg", "label": "paper"},
        {"path": "trash/1.jpg", "label": "trash"},
    ]

    weights = compute_class_weights(records, {"paper": 0, "trash": 1})

    assert weights == {0: 0.75, 1: 1.5}


def test_cutoff_uses_lowest_qualifying_score():
    import numpy as np
    from calibrate import choose_cutoff, score_summary

    probs = np.array([[.8, .2], [.7, .3], [.6, .4]])
    labels = np.array([0, 0, 1])
    cutoff = choose_cutoff(probs, labels)
    assert cutoff == .61
    summary = score_summary(probs, labels, cutoff)
    assert summary["accepted"] == 2
    assert summary["accepted_accuracy"] == 1
