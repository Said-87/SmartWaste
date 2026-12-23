"""Select a score threshold on validation and measure coverage."""

def choose_cutoff(probabilities, labels):
    correct = probabilities.argmax(1) == labels
    for step in range(50, 96):
        keep = probabilities.max(1) >= step / 100
        if keep.sum() >= len(labels) / 2 and correct[keep].mean() >= .90:
            return step / 100
    return .60


def score_summary(probabilities, labels, cutoff):
    correct = probabilities.argmax(1) == labels
    keep = probabilities.max(1) >= cutoff
    return dict(accuracy=float(correct.mean()), accepted=int(keep.sum()), total=len(labels),
                accepted_correct=int(correct[keep].sum()),
                accepted_accuracy=float(correct[keep].mean()) if keep.any() else None)


