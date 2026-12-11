"""Fit the logistic model on the correlation-diagram predictors.

Uses scikit-learn for the regression and a small SMOTE so the two classes
weigh the same in training. imbalanced-learn is not required. The working
copy of Loan.csv may be trimmed, so the full file is read from git HEAD.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "docs"))

from export_test_scores import stratified_test_indices, write_scores  # noqa: E402
from model_runtime import evaluate_threshold, predict  # noqa: E402
from selected_features import PREDICTORS, TARGET  # noqa: E402

DATA = ROOT / "data" / "Loan.csv"
OUT = ROOT / "docs" / "model_card.json"
SCORES = ROOT / "docs" / "test_scores.json"
RANDOM_STATE = 42
THRESHOLD = 0.5


def load_loans() -> pd.DataFrame:
    frame = pd.read_csv(DATA)
    needed = set(PREDICTORS) | {TARGET}
    if needed.issubset(frame.columns):
        return frame
    raw = subprocess.check_output(["git", "show", "HEAD:data/Loan.csv"], cwd=ROOT)
    frame = pd.read_csv(io.BytesIO(raw))
    missing = needed.difference(frame.columns)
    if missing:
        raise SystemExit(f"Faltan columnas en Loan.csv: {sorted(missing)}")
    return frame


def smote(features: np.ndarray, labels: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Match the minority class count to the majority class. k nearest neighbors."""
    rng = np.random.RandomState(RANDOM_STATE)
    minority = features[labels == 1]
    majority_count = int((labels == 0).sum())
    need = majority_count - len(minority)
    if need <= 0:
        return features, labels
    count = len(minority)
    neighbors_k = min(k, count - 1)
    distances = np.sqrt(np.sum((minority[:, None, :] - minority[None, :, :]) ** 2, axis=2))
    np.fill_diagonal(distances, np.inf)
    nearest = np.argpartition(distances, neighbors_k, axis=1)[:, :neighbors_k]
    synthetic = np.empty((need, features.shape[1]), dtype=float)
    for index in range(need):
        origin = int(rng.randint(0, count))
        neighbor = int(nearest[origin, rng.randint(0, neighbors_k)])
        gap = float(rng.rand())
        synthetic[index] = minority[origin] + gap * (minority[neighbor] - minority[origin])
    balanced_x = np.vstack([features, synthetic])
    balanced_y = np.concatenate([labels, np.ones(need, dtype=int)])
    return balanced_x, balanced_y


def curve_points(labels: np.ndarray, probabilities: np.ndarray, limit: int = 120) -> dict:
    fpr, tpr, _thresholds = roc_curve(labels, probabilities)
    if len(fpr) > limit:
        chosen = np.unique(np.linspace(0, len(fpr) - 1, limit).astype(int))
        fpr = fpr[chosen]
        tpr = tpr[chosen]
    return {
        "fpr": [round(float(value), 5) for value in fpr],
        "tpr": [round(float(value), 5) for value in tpr],
    }


def profile_from(frame: pd.DataFrame) -> dict:
    profile = {}
    for feature in PREDICTORS:
        value = float(frame[feature].median())
        if float(value).is_integer():
            profile[feature] = int(value)
        else:
            profile[feature] = round(value, 6)
    return profile


def main() -> None:
    frame = load_loans()
    y = frame[TARGET].astype(int).to_numpy()
    x = frame[PREDICTORS].to_numpy(dtype=float)
    test_index = stratified_test_indices(y, train_size=0.7, random_state=RANDOM_STATE)
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[test_index] = True
    x_train, x_test = x[~test_mask], x[test_mask]
    y_train, y_test = y[~test_mask], y[test_mask]

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    x_balanced, y_balanced = smote(x_train_scaled, y_train)

    model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    model.fit(x_balanced, y_balanced)
    proba = model.predict_proba(x_test_scaled)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    coefficients = model.coef_.ravel()
    intercept = float(model.intercept_.ravel()[0])

    manual = []
    for row in x_test_scaled[:25]:
        logit = intercept + float(np.dot(coefficients, row))
        if logit >= 0:
            probability = 1.0 / (1.0 + np.exp(-logit))
        else:
            exponential = np.exp(logit)
            probability = exponential / (1.0 + exponential)
        manual.append(probability)
    gap = float(np.max(np.abs(np.array(manual) - proba[:25])))
    if gap > 1e-6:
        raise SystemExit(f"La inferencia portable no coincide con scikit-learn: {gap}")

    matrix = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    metrics = {
        "model": "Regresión logística",
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_weighted": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        "f1_approved": float(f1_score(y_test, pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }
    feature_spec = {}
    for column in PREDICTORS:
        series = frame[column]
        feature_spec[column] = {
            "type": "numeric",
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
        }
    raw = frame[PREDICTORS]
    card = {
        "dataset": "Loan.csv",
        "rows": int(len(frame)),
        "approval_rate": float(y.mean()),
        "target": TARGET,
        "positive_label": "Aprobada",
        "negative_label": "No aprobada",
        "inputs": PREDICTORS,
        "diagram_count": len(PREDICTORS) + 1,
        "excluded_features": {
            "ApplicationDate": "Es la fecha de la solicitud, no una característica de la persona.",
            "RiskScore": (
                "Por sí solo separa las clases con AUC 0.987 y se reconstruye casi por completo "
                "cuando se conoce la decisión. Pedirlo en el formulario vaciaría la predicción."
            ),
        },
        "preprocessing": {
            "split": "70/30 estratificado, random_state=42",
            "encoding": "Este subconjunto no tiene variables categóricas.",
            "scaling": "StandardScaler ajustado solo con entrenamiento",
            "balancing": "SMOTE 1:1, random_state=42, solo sobre entrenamiento",
            "threshold": THRESHOLD,
            "features": (
                "Las 12 predictoras del diagrama de correlación. "
                "La decimotercera variable del diagrama es LoanApproved, la respuesta."
            ),
        },
        "selection_rule": (
            "Regresión logística entrenada solo con las variables del diagrama de correlación. "
            "Las métricas y la curva ROC son de las 6.000 solicitudes de prueba de ese modelo."
        ),
        "best_reported_model": "Regresión logística",
        "model_name": "Regresión logística",
        "model": {
            "type": "logistic",
            "coefficients": [float(value) for value in coefficients],
            "intercept": intercept,
            "threshold": THRESHOLD,
        },
        "scaler": {
            "mean": [float(value) for value in scaler.mean_],
            "scale": [float(value) for value in scaler.scale_],
        },
        "features": list(PREDICTORS),
        "feature_spec": feature_spec,
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["No aprobada", "Aprobada"],
            "counts": matrix,
        },
        "roc": curve_points(y_test, proba),
        "leaderboard": [metrics],
        "profiles": {
            "medio": profile_from(raw),
            "aprobada": profile_from(raw.loc[y == 1]),
            "rechazada": profile_from(raw.loc[y == 0]),
        },
        "probability_note": (
            "La probabilidad sale de un modelo entrenado con SMOTE sobre las variables del "
            "diagrama de correlación, así que las dos clases pesaron igual durante el ajuste. "
            "Ordena solicitudes; no es el porcentaje histórico de aprobación. "
            "En este archivo se aprueba cerca del 24% de las solicitudes."
        ),
        "portable_check_max_abs_diff": gap,
    }
    OUT.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    write_scores(SCORES, y_test.tolist(), proba)

    report = evaluate_threshold([int(value) for value in y_test], [float(value) for value in proba], 0.5)
    got = [[report["tn"], report["fp"]], [report["fn"], report["tp"]]]
    if got != matrix:
        raise SystemExit(f"La matriz portable no coincide: {got} != {matrix}")
    sample = {feature: float(frame.iloc[0][feature]) for feature in PREDICTORS}
    scored = predict(card, sample)
    print(
        f"AUC={metrics['roc_auc']:.4f} F1={metrics['f1_weighted']:.4f} "
        f"ACC={metrics['accuracy']:.4f} matriz={matrix} gap={gap:.3e} "
        f"fila0={scored['p_approved']:.4f}"
    )
    print(f"Escrito {OUT}")
    print(f"Escrito {SCORES}")


if __name__ == "__main__":
    main()
