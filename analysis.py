"""Evaluate a historical credit classifier with validation-selected costs."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent


def save(report, data):
    """Write the evidence consumed by the checks and portfolio charts."""
    reports_dir = PROJECT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (PROJECT_DIR / "web-data.json").write_text(
        json.dumps(data, separators=(",", ":")), encoding="utf-8"
    )
    print(json.dumps(report["summary"], indent=2))


def classification_metrics(labels, probabilities, t):
    pred = probabilities >= t
    tp = int(((labels == 1) & pred).sum())
    fn = int(((labels == 1) & ~pred).sum())
    fp = int(((labels == 0) & pred).sum())
    tn = int(((labels == 0) & ~pred).sum())
    return dict(
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        recall=round(tp / max(1, tp + fn), 4),
        precision=round(tp / max(1, tp + fp), 4),
        cost_units=5 * fn + fp,
        accuracy=round(float((pred == labels).mean()), 4),
    )


def evaluate_credit():
    records = [
        line.split()
        for line in (PROJECT_DIR / "data/german.data").read_text().splitlines()
        if line.strip()
    ]
    assert len(records) == 1000 and all(len(r) == 21 for r in records)
    labels = np.array([int(r[-1]) == 2 for r in records], dtype=int)
    rng = np.random.default_rng(42)
    buckets = [[], [], []]
    for cls in [0, 1]:
        ids = np.where(labels == cls)[0]
        rng.shuffle(ids)
        for bucket, chunk in zip(
            buckets, np.split(ids, [int(0.6 * len(ids)), int(0.8 * len(ids))])
        ):
            bucket.extend(chunk.tolist())
    training_indices, validation_indices, test_indices = [
        np.array(sorted(weights)) for weights in buckets
    ]
    numeric = [1, 4, 7]
    categorical = [0, 2, 5, 6]
    training_mean = np.array(
        [[float(records[i][j]) for j in numeric] for i in training_indices]
    ).mean(0)
    training_std = np.array(
        [[float(records[i][j]) for j in numeric] for i in training_indices]
    ).std(0)
    training_std[training_std == 0] = 1
    training_categories = {
        j: sorted({records[i][j] for i in training_indices}) for j in categorical
    }
    feature_names = ["intercept", "duration_months", "credit_amount", "installment_rate"] + [
        f"attribute_{j+1}={v}" for j in categorical for v in training_categories[j][1:]
    ]

    def encode(i):
        return [
            1,
            *((np.array([float(records[i][j]) for j in numeric]) - training_mean) / training_std),
            *[int(records[i][j] == v) for j in categorical for v in training_categories[j][1:]],
        ]

    features = np.array([encode(i) for i in range(len(records))])
    sigmoid = lambda z: 1 / (1 + np.exp(-np.clip(z, -35, 35)))
    candidates = []
    for penalty in [0.001, 0.01, 0.1]:
        weights = np.zeros(features.shape[1])
        for iteration in range(1800):
            gradient = (
                features[training_indices].T
                @ (sigmoid(features[training_indices] @ weights) - labels[training_indices])
                / len(training_indices)
                + penalty * np.r_[0, weights[1:]]
            )
            weights -= 0.15 * gradient
        probabilities = sigmoid(features @ weights)
        for threshold in np.arange(0.1, 0.801, 0.02):
            metrics = classification_metrics(
                labels[validation_indices], probabilities[validation_indices], float(threshold)
            )
            candidates.append(
                (metrics["cost_units"], penalty, round(float(threshold), 2), weights, probabilities)
            )
    _, penalty, threshold, weights, probabilities = min(
        candidates, key=lambda x: (x[0], x[1], x[2])
    )
    # Model remains fit on training data; validation selects penalty and threshold.
    metrics = classification_metrics(labels[test_indices], probabilities[test_indices], threshold)
    positive_scores = probabilities[test_indices][labels[test_indices] == 1]
    negative_scores = probabilities[test_indices][labels[test_indices] == 0]
    auc = float(
        (
            (positive_scores[:, None] > negative_scores).sum()
            + 0.5 * (positive_scores[:, None] == negative_scores).sum()
        )
        / (len(positive_scores) * len(negative_scores))
    )
    report = {
        "summary": {
            "records": 1000,
            "train": len(training_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
            "threshold": threshold,
            "penalty": penalty,
            "test_auc": round(auc, 4),
            "test_brier": round(
                float(np.mean((probabilities[test_indices] - labels[test_indices]) ** 2)), 4
            ),
            "test_metrics": metrics,
            "approve_all_cost": int(5 * labels[test_indices].sum()),
            "flag_all_cost": int((labels[test_indices] == 0).sum()),
        },
        "validation_selection": "Minimize 5 × missed bad-credit cases + 1 × flagged good-credit cases, on validation only. Model fit on training only.",
        "features": [
            "checking-account category",
            "duration",
            "credit history",
            "credit amount",
            "savings category",
            "employment category",
            "installment rate",
        ],
        "excluded_attributes": "Age, personal-status/sex, foreign-worker status and other unused fields are excluded. Exclusion alone does not establish fairness.",
        "coefficients": [
            {"feature": name, "weight": round(float(w), 4)}
            for name, w in zip(feature_names, weights)
            if name != "intercept"
        ],
        "source": "Hofmann, H. (1994). Statlog (German Credit Data). UCI. DOI: 10.24432/C5NC77. CC BY 4.0.",
        "checks": {
            "split_disjoint": not (
                bool(set(training_indices) & set(validation_indices))
                or bool(set(training_indices) & set(test_indices))
                or bool(set(validation_indices) & set(test_indices))
            ),
            "train_only_encoding": True,
            "finite_probabilities": bool(np.isfinite(probabilities).all()),
            "positive_class_is_bad_credit": True,
        },
        "limitations": [
            "Historical small dataset; not suitable for real credit decisions.",
            "No fairness audit, external validation, or causal explanation.",
            "Probability calibration is not established by a Brier score alone.",
            "Cost units are illustrative; no dollar savings claimed.",
        ],
    }
    rows = [
        {"actual": int(labels[i]), "probability": round(float(probabilities[i]), 6)}
        for i in test_indices
    ]
    save(report, {"report": report, "rows": rows})


if __name__ == "__main__":
    evaluate_credit()
