"""FocusLoop: synthetic baseline for five-minute app reopen prediction.

Run: python3 focusloop.py
All data is generated. Scores are a smoke test, not evidence about children
or evidence that offline activities reduce screen time.
"""

from collections import defaultdict
from math import exp, log, pi
from random import Random
from statistics import fmean, pvariance


def generate(users=120, sessions=25, seed=42):
    rng = Random(seed)
    for user in range(users):
        habit = rng.gauss(0, 0.8)
        for _ in range(sessions):
            recent_opens = rng.randrange(1, 12)
            session_minutes = rng.randrange(1, 35)
            evening = rng.randrange(2)
            features = (recent_opens, session_minutes, evening)
            z = -2.7 + 0.23 * recent_opens + 0.04 * session_minutes + 0.5 * evening + habit
            reopened = int(rng.random() < 1 / (1 + exp(-z)))
            yield user, features, reopened


def fit(rows):
    groups = defaultdict(list)
    for _, features, label in rows:
        groups[label].append(features)
    model = {}
    for label, examples in groups.items():
        model[label] = (
            log(len(examples) / len(rows)),
            tuple((fmean(col), max(pvariance(col), 1e-6)) for col in zip(*examples)),
        )
    return model


def reopen_probability(model, features):
    scores = {}
    for label, (prior, stats) in model.items():
        scores[label] = prior + sum(
            -0.5 * (log(2 * pi * variance) + (value - mean) ** 2 / variance)
            for value, (mean, variance) in zip(features, stats, strict=True)
        )
    difference = scores[1] - scores[0]
    return 1 / (1 + exp(-max(-700, min(700, difference))))


def evaluate(actual, predicted):
    tp = sum(a == p == 1 for a, p in zip(actual, predicted, strict=True))
    precision = tp / max(1, sum(predicted))
    recall = tp / max(1, sum(actual))
    accuracy = sum(a == p for a, p in zip(actual, predicted, strict=True)) / len(actual)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return f"accuracy={accuracy:.3f} precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}"


def activity_for(probability):
    return (
        "Write one sentence about what you want to finish next, then try it for two minutes."
        if probability >= 0.5 else "No activity prompt needed."
    )


def main():
    rows = list(generate())
    users = sorted({user for user, _, _ in rows})
    Random(17).shuffle(users)
    test_users = set(users[: len(users) // 5])
    train = [row for row in rows if row[0] not in test_users]
    test = [row for row in rows if row[0] in test_users]
    assert not ({row[0] for row in train} & {row[0] for row in test})
    assert len(train) + len(test) == len(rows)

    model = fit(train)
    probabilities = [reopen_probability(model, feats) for _, feats, _ in test]
    actual = [label for _, _, label in test]
    majority = int(sum(row[2] for row in train) * 2 >= len(train))
    assert all(0 <= p <= 1 for p in probabilities)

    print(f"Synthetic data only. Held-out users: {len(test_users)}; sessions: {len(test)}.")
    print("Majority baseline:", evaluate(actual, [majority] * len(test)))
    print("Gaussian Naive Bayes:", evaluate(actual, [int(p >= 0.5) for p in probabilities]))
    example = reopen_probability(model, (10, 25, 1))
    print(f"Example prediction: {example:.1%}; {activity_for(example)}")


if __name__ == "__main__":
    main()
