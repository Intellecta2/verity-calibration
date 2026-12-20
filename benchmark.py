"""A selective prediction audit under a change of wine type."""
import json
import zipfile
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from data import prepare


def load():
    prepare()
    with zipfile.ZipFile("wine.zip") as z:
        def read(kind):
            with z.open(f"winequality-{kind}.csv") as f:
                return np.unique(np.loadtxt(f, delimiter=";", skiprows=1), axis=0)
        white, red = read("white"), read("red")
    # Remove ambiguous repeats before splitting, even across wine types.
    merged = np.vstack([white, red])
    _, index, counts = np.unique(merged[:, :-1], axis=0, return_inverse=True, return_counts=True)
    keep = counts[index] == 1
    return white[keep[:len(white)]], red[keep[len(white):]]


def split(data, seed):
    def divide(rows, fraction):
        return train_test_split(rows, test_size=fraction, random_state=seed,
                                stratify=rows[:, -1] >= 6)
    pool, test = divide(data, .2)
    train, rest = divide(pool, .25)
    calibration, policy = divide(rest, .5)
    return train, calibration, policy, test


def audit(y, p, threshold):
    confidence = np.maximum(p, 1-p)
    correct = (p >= .5) == y
    keep = confidence >= threshold
    bins = np.minimum((10*p).astype(int), 9)
    curve = []
    for i in range(10):
        inside = bins == i
        if inside.any():
            curve.append([i, int(inside.sum()), p[inside].mean(), y[inside].mean()])
    ece = sum(n*abs(prob-rate) for _, n, prob, rate in curve)/len(y)
    return dict(brier=brier_score_loss(y, p), ece=ece, auc=roc_auc_score(y, p),
                logloss=log_loss(y, np.clip(p, 1e-6, 1-1e-6)), error=1-correct.mean(),
                coverage=keep.mean(), risk=1-correct[keep].mean() if keep.any() else None,
                threshold=threshold, bins=curve, n=len(y), positive_rate=y.mean())


def run(white, red, seed):
    train, cal, policy, test = split(white, seed)
    model = RandomForestClassifier(n_estimators=200, random_state=seed)
    model.fit(train[:, :-1], train[:, -1] >= 6)
    def predict(rows):
        return model.predict_proba(rows[:, :-1])[:, 1]
    raw = predict(cal)
    y = cal[:, -1] >= 6
    sigmoid = LogisticRegression(C=100).fit(raw[:, None], y)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(raw, y)
    methods = dict(raw=lambda p: p, sigmoid=lambda p: sigmoid.predict_proba(p[:, None])[:, 1],
                   isotonic=isotonic.predict)
    scores = {}
    for name, transform in methods.items():
        pp = transform(predict(policy))
        threshold = np.quantile(np.maximum(pp, 1-pp), .2)
        scores[name] = {domain: audit(rows[:, -1] >= 6, transform(predict(rows)), threshold)
                        for domain, rows in [("white", test), ("red", red)]}
    return scores


if __name__ == "__main__":
    white, red = load()
    print(len(white), len(red), [len(x) for x in split(white, 0)])
    runs = [run(white, red, seed) for seed in range(10)]
    Path("results.json").write_text(json.dumps(runs, indent=2, allow_nan=False)+"\n")
