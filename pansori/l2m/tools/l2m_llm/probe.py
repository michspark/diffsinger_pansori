"""조 분류 probe: 12차원 길이 가중 음도 히스토그램(정규화) → 계면조/우조. sklearn 로지스틱 회귀, json으로 저장."""
from __future__ import annotations

import json

import numpy as np

CLASSES = ["계면조", "우조"]


def normalize(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    s = X.sum(axis=1, keepdims=True); s[s == 0] = 1.0
    return X / s


def fit(X, y, C: float = 1.0) -> dict:
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(class_weight="balanced", C=C, max_iter=1000)
    yi = np.array([CLASSES.index(v) for v in y])
    clf.fit(normalize(X), yi)
    return {"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "classes": CLASSES}


def decision(p: dict, X) -> np.ndarray:
    return normalize(X) @ np.asarray(p["coef"]) + p["intercept"]


def predict(p: dict, X) -> list[str]:
    return [CLASSES[1] if d > 0 else CLASSES[0] for d in decision(p, X)]


def accuracy(p: dict, X, y) -> float:
    pred = predict(p, X)
    return float(np.mean([a == b for a, b in zip(pred, y)]))


def macro_f1(p: dict, X, y) -> float:
    pred = predict(p, X)
    f1s = []
    for c in CLASSES:
        tp = sum(1 for a, b in zip(pred, y) if a == c and b == c)
        fp = sum(1 for a, b in zip(pred, y) if a == c and b != c)
        fn = sum(1 for a, b in zip(pred, y) if a != c and b == c)
        prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def save(p: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(p, fp, ensure_ascii=False, indent=1)
    return path


def load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)
