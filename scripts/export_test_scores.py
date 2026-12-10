"""Write test-set labels and probabilities for the threshold controls.

Uses the portable logistic model already stored in docs/model_card.json.
The split matches scripts/train_model.py: 70/30, stratified, random_state 42.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CARD_PATH = ROOT / "docs" / "model_card.json"
DATA = ROOT / "data" / "Loan.csv"
OUT = ROOT / "docs" / "test_scores.json"
sys.path.insert(0, str(ROOT / "docs"))

from model_runtime import evaluate_threshold, load_card  # noqa: E402


def write_scores(path: Path, labels, probabilities) -> None:
    payload = {
        "split": "70/30 estratificado, random_state=42",
        "n": int(len(labels)),
        "threshold_reference": 0.5,
        "y": [int(value) for value in labels],
        "p": [round(float(value), 8) for value in probabilities],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


def _approximate_mode(class_counts: np.ndarray, n_draws: int, rng: np.random.RandomState) -> np.ndarray:
    """Same remainder rule as sklearn.utils.extmath._approximate_mode."""
    continuous = class_counts / class_counts.sum() * n_draws
    floored = np.floor(continuous)
    need_to_add = int(n_draws - floored.sum())
    if need_to_add > 0:
        remainder = continuous - floored
        for value in np.sort(np.unique(remainder))[::-1]:
            inds = np.flatnonzero(remainder == value)
            add_now = min(len(inds), need_to_add)
            inds = rng.choice(inds, size=add_now, replace=False)
            floored[inds] += 1
            need_to_add -= add_now
            if need_to_add == 0:
                break
    return floored.astype(int)


def stratified_test_indices(y: np.ndarray, train_size: float, random_state: int) -> np.ndarray:
    """Positional test indices for sklearn's stratified train_test_split.

    train_test_split(train_size=0.7, stratify=y, random_state=42) draws these
    rows. Membership does not depend on the final shuffle of the test fold.
    """
    n_samples = int(y.shape[0])
    n_train = int(np.floor(train_size * n_samples))
    n_test = n_samples - n_train
    _classes, y_indices, class_counts = np.unique(y, return_inverse=True, return_counts=True)
    class_indices = np.split(np.argsort(y_indices, kind="stable"), np.cumsum(class_counts)[:-1])
    rng = np.random.RandomState(random_state)
    n_i = _approximate_mode(class_counts, n_train, rng)
    t_i = _approximate_mode(class_counts - n_i, n_test, rng)
    test: list[int] = []
    for index in range(len(class_counts)):
        permutation = rng.permutation(int(class_counts[index]))
        chosen = class_indices[index].take(permutation, mode="clip")
        start = int(n_i[index])
        test.extend(chosen[start : start + int(t_i[index])].tolist())
    return np.asarray(test, dtype=int)


def score_test_set(card: dict, frame: pd.DataFrame) -> tuple[list[int], list[float]]:
    features = card["features"]
    work = frame[features].copy()
    for feature in features:
        spec = card["feature_spec"][feature]
        if spec["type"] != "categorical":
            continue
        mapped = work[feature].astype(str).map(spec["mapping"])
        missing = int(mapped.isna().sum())
        if missing:
            raise SystemExit(f"{feature} tiene {missing} valores fuera del modelo.")
        work[feature] = mapped

    target = frame[card["target"]].astype(int).to_numpy()
    test_index = stratified_test_indices(target, train_size=0.7, random_state=42)
    x_test = work.iloc[test_index]
    y_test = target[test_index]
    means = card["scaler"]["mean"]
    scales = card["scaler"]["scale"]
    coefficients = card["model"]["coefficients"]
    intercept = float(card["model"]["intercept"])
    matrix = x_test[features].to_numpy(dtype=float)
    probabilities = []
    for row in matrix:
        logit = intercept
        for value, mean, scale, coefficient in zip(row, means, scales, coefficients):
            denominator = scale if scale else 1.0
            logit += float(coefficient) * ((float(value) - mean) / denominator)
        if logit >= 0:
            probability = 1.0 / (1.0 + math.exp(-logit))
        else:
            exponential = math.exp(logit)
            probability = exponential / (1.0 + exponential)
        probabilities.append(probability)
    return [int(value) for value in y_test], probabilities


def main() -> None:
    card = load_card(CARD_PATH)
    frame = pd.read_csv(DATA)
    labels, probabilities = score_test_set(card, frame)
    report = evaluate_threshold(labels, probabilities, 0.5)
    expected = card["confusion_matrix"]["counts"]
    got = [[report["tn"], report["fp"]], [report["fn"], report["tp"]]]
    if got != expected:
        raise SystemExit(f"La matriz en 0,5 no coincide con la ficha: {got} != {expected}")
    metric_gap = abs(report["f1_weighted"] - card["metrics"]["f1_weighted"])
    accuracy_gap = abs(report["accuracy"] - card["metrics"]["accuracy"])
    if metric_gap > 1e-9 or accuracy_gap > 1e-9:
        raise SystemExit(f"Métricas distintas: f1 {metric_gap} acc {accuracy_gap}")
    higher = evaluate_threshold(labels, probabilities, 0.8)
    if not (higher["fp"] < report["fp"] and higher["fn"] > report["fn"]):
        raise SystemExit("Subir el umbral no movió los errores en la dirección esperada.")
    write_scores(OUT, labels, probabilities)
    stored_payload = json.loads(OUT.read_text(encoding="utf-8"))
    stored_labels, stored_probabilities = stored_payload["y"], stored_payload["p"]
    stored = evaluate_threshold(stored_labels, stored_probabilities, 0.5)
    stored_matrix = [[stored["tn"], stored["fp"]], [stored["fn"], stored["tp"]]]
    if stored_matrix != expected:
        raise SystemExit(f"Al redondear, la matriz cambió: {stored_matrix} != {expected}")
    print(
        f"Escrito {OUT} n={report['n']} "
        f"TN={report['tn']} FP={report['fp']} FN={report['fn']} TP={report['tp']}"
    )


if __name__ == "__main__":
    main()
