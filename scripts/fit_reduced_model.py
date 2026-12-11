"""Fit the logistic model on independent inputs.

Numeric columns are standardized on the training fold. Categories become 0/1
indicators, with the most frequent class left out. The two classes are
balanced with weights: SMOTE would invent fractional categories. Monthly
income, the debt ratio, interest rate and credit score are not inputs.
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
from selected_features import CALCULATED, CATEGORICAL, INPUTS, LOOKED_UP, NUMERIC, TARGET  # noqa: E402

DATA = ROOT / "data" / "Loan.csv"
OUT = ROOT / "docs" / "model_card.json"
SCORES = ROOT / "docs" / "test_scores.json"
SIMILAR = ROOT / "docs" / "similar_loans.json"
RANDOM_STATE = 42
THRESHOLD = 0.5
REFERENCE_PER_EDUCATION = 400
NEIGHBORS = 25

VALUE_ES = {
    "Employed": "Empleado",
    "Self-Employed": "Independiente",
    "Unemployed": "Sin empleo",
    "High School": "Bachillerato",
    "Associate": "Técnico",
    "Bachelor": "Pregrado",
    "Master": "Maestría",
    "Doctorate": "Doctorado",
    "Married": "Casado",
    "Single": "Soltero",
    "Divorced": "Divorciado",
    "Widowed": "Viudo",
    "Mortgage": "Con hipoteca",
    "Own": "Propia",
    "Rent": "En arriendo",
    "Other": "Otra",
    "Home": "Vivienda",
    "Auto": "Vehículo",
    "Education": "Educación",
    "Debt Consolidation": "Unificar deudas",
}
LABEL_ES = {
    "EmploymentStatus": "Situación laboral",
    "EducationLevel": "Estudios",
    "MaritalStatus": "Estado civil",
    "HomeOwnershipStatus": "Vivienda",
    "LoanPurpose": "Destino del crédito",
}


def load_loans() -> pd.DataFrame:
    needed = set(INPUTS) | set(CALCULATED) | set(LOOKED_UP) | {TARGET, "Experience", "TotalAssets", "BaseInterestRate"}
    frame = pd.read_csv(DATA)
    if needed.issubset(frame.columns):
        return frame
    raw = subprocess.check_output(["git", "show", "HEAD:data/Loan.csv"], cwd=ROOT)
    frame = pd.read_csv(io.BytesIO(raw))
    missing = needed.difference(frame.columns)
    if missing:
        raise SystemExit(f"Faltan columnas en Loan.csv: {sorted(missing)}")
    return frame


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


def reference_levels(frame: pd.DataFrame) -> dict[str, str]:
    levels = {}
    for column in CATEGORICAL:
        levels[column] = str(frame[column].astype(str).value_counts().index[0])
    return levels


def design_columns(levels: dict[str, str], frame: pd.DataFrame) -> list[str]:
    columns = list(NUMERIC)
    for column in CATEGORICAL:
        present = sorted({str(value) for value in frame[column].astype(str).unique()})
        for level in present:
            if level == levels[column]:
                continue
            columns.append(f"{column}={level}")
    return columns


def design_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    matrix = np.empty((len(frame), len(columns)), dtype=float)
    for index, name in enumerate(columns):
        if "=" in name:
            column, level = name.split("=", 1)
            matrix[:, index] = (frame[column].astype(str).to_numpy() == level).astype(float)
        else:
            matrix[:, index] = frame[name].to_numpy(dtype=float)
    return matrix


def scale_train(train: np.ndarray, test: np.ndarray, columns: list[str]) -> tuple[np.ndarray, np.ndarray, list[float], list[float]]:
    """Standardize numeric columns. Indicators stay 0/1, so a category's coefficient is against its reference."""
    means = np.zeros(len(columns), dtype=float)
    scales = np.ones(len(columns), dtype=float)
    numeric_index = [index for index, name in enumerate(columns) if "=" not in name]
    scaler = StandardScaler()
    scaler.fit(train[:, numeric_index])
    train_scaled = train.copy()
    test_scaled = test.copy()
    train_scaled[:, numeric_index] = scaler.transform(train[:, numeric_index])
    test_scaled[:, numeric_index] = scaler.transform(test[:, numeric_index])
    for slot, index in enumerate(numeric_index):
        means[index] = float(scaler.mean_[slot])
        scales[index] = float(scaler.scale_[slot])
    return train_scaled, test_scaled, means.tolist(), scales.tolist()


def profile_from(frame: pd.DataFrame) -> dict:
    profile = {}
    for feature in NUMERIC:
        value = float(frame[feature].median())
        profile[feature] = int(round(value))
    for feature in CATEGORICAL:
        profile[feature] = str(frame[feature].astype(str).mode().iloc[0])
    return profile


def write_similar(frame: pd.DataFrame) -> None:
    parts = []
    for _level, group in frame.groupby(frame["EducationLevel"].astype(str)):
        take = min(REFERENCE_PER_EDUCATION, len(group))
        parts.append(group.sample(take, random_state=RANDOM_STATE))
    sample = pd.concat(parts, ignore_index=True)
    means = [float(frame[column].mean()) for column in NUMERIC]
    scales = [float(frame[column].std(ddof=0)) for column in NUMERIC]
    rows = []
    for record in sample.itertuples(index=False):
        row = [int(getattr(record, column)) if float(getattr(record, column)).is_integer() else round(float(getattr(record, column)), 6) for column in NUMERIC]
        row.extend(str(getattr(record, column)) for column in CATEGORICAL)
        row.append(round(float(record.InterestRate), 6))
        row.append(int(record.CreditScore))
        rows.append(row)
    payload = {
        "k": NEIGHBORS,
        "numeric": NUMERIC,
        "categorical": CATEGORICAL,
        "mean": [round(value, 6) for value in means],
        "scale": [round(value, 6) for value in scales],
        "n_source": int(len(frame)),
        "n_reference": int(len(sample)),
        "sample": (
            f"{REFERENCE_PER_EDUCATION} solicitudes por nivel de estudios, "
            "o todas las de ese nivel si hay menos. random_state=42."
        ),
        "rows": rows,
    }
    SIMILAR.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Escrito {SIMILAR} referencias={payload['n_reference']}")


def main() -> None:
    frame = load_loans()
    y = frame[TARGET].astype(int).to_numpy()
    levels = reference_levels(frame)
    columns = design_columns(levels, frame)
    x = design_matrix(frame, columns)
    test_index = stratified_test_indices(y, train_size=0.7, random_state=RANDOM_STATE)
    test_mask = np.zeros(len(y), dtype=bool)
    test_mask[test_index] = True
    x_train, x_test = x[~test_mask], x[test_mask]
    y_train, y_test = y[~test_mask], y[test_mask]
    x_train_scaled, x_test_scaled, means, scales = scale_train(x_train, x_test, columns)

    model = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    model.fit(x_train_scaled, y_train)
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
    for column in NUMERIC:
        series = frame[column]
        feature_spec[column] = {
            "type": "numeric",
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
        }
    for column in CATEGORICAL:
        classes = sorted({str(value) for value in frame[column].astype(str).unique()})
        feature_spec[column] = {
            "type": "categorical",
            "classes": classes,
            "reference": levels[column],
            "levels": [level for level in classes if level != levels[column]],
        }

    income_correlation = float(frame["MonthlyIncome"].corr(frame["AnnualIncome"]))
    age_correlation = float(frame["Experience"].corr(frame["Age"]))
    age_gap = frame["Age"] - frame["Experience"]
    assets_correlation = float(frame["TotalAssets"].corr(frame["NetWorth"]))
    rate_correlation = float(frame["InterestRate"].corr(frame["BaseInterestRate"]))
    reference_text = ", ".join(
        f"{LABEL_ES[column]}: {VALUE_ES.get(levels[column], levels[column])}" for column in CATEGORICAL
    )
    card = {
        "dataset": "Loan.csv",
        "rows": int(len(frame)),
        "approval_rate": float(y.mean()),
        "target": TARGET,
        "positive_label": "Aprobada",
        "negative_label": "No aprobada",
        "inputs": list(INPUTS),
        "numeric_inputs": list(NUMERIC),
        "categorical_inputs": list(CATEGORICAL),
        "calculated": list(CALCULATED),
        "looked_up": list(LOOKED_UP),
        "references": levels,
        "dependencies": {
            "MonthlyIncome": {
                "formula": "AnnualIncome / 12",
                "correlation_with_AnnualIncome": round(income_correlation, 3),
            },
            "DebtToIncomeRatio": {"formula": "MonthlyDebtPayments / MonthlyIncome"},
            "Experience": {
                "correlation_with_Age": round(age_correlation, 3),
                "difference_min": int(age_gap.min()),
                "difference_max": int(age_gap.max()),
            },
            "TotalAssets": {"correlation_with_NetWorth": round(assets_correlation, 3)},
            "InterestRate": {"correlation_with_BaseInterestRate": round(rate_correlation, 3)},
        },
        "excluded_features": {
            "ApplicationDate": "Es la fecha de la solicitud, no una característica de la persona.",
            "RiskScore": (
                "Por sí solo separa las clases y se reconstruye casi por completo "
                "cuando se conoce la decisión. Pedirlo vaciaría la predicción."
            ),
            "MonthlyIncome": (
                f"En el archivo se mueve casi igual que el ingreso anual (correlación {income_correlation:.2f}). "
                "El formulario lo calcula como ingreso anual / 12."
            ),
            "DebtToIncomeRatio": (
                "El formulario la calcula como deudas mensuales / ingreso mensual. "
                "Repite el ingreso y las deudas, así que no es una predictora aparte."
            ),
            "Experience": (
                f"Se mueve casi igual que la edad (correlación {age_correlation:.2f}). "
                f"La diferencia se queda entre {int(age_gap.min())} y {int(age_gap.max())} años."
            ),
            "TotalAssets": (
                f"Se mueve casi igual que el patrimonio neto (correlación {assets_correlation:.2f})."
            ),
            "InterestRate": (
                "No la fija quien pide el crédito. El formulario copia la mediana de créditos parecidos. "
                f"En el archivo va con la tasa base (correlación {rate_correlation:.2f})."
            ),
            "CreditScore": (
                "No se pide. El formulario copia la mediana del puntaje de créditos parecidos."
            ),
            "TotalDebtToIncomeRatio": "Depende de la cuota, las deudas y el ingreso.",
            "MonthlyLoanPayment": "Sale del monto, la tasa y el plazo.",
        },
        "preprocessing": {
            "split": "70/30 estratificado, random_state=42",
            "encoding": (
                "Indicadores 0/1. La clase más frecuente de cada categoría no tiene columna, "
                f"para no repetir el intercepto. Referencias: {reference_text}."
            ),
            "scaling": "StandardScaler solo en las numéricas, ajustado con entrenamiento. Los indicadores quedan en 0/1.",
            "balancing": (
                "Pesos de clase para que las dos clases pesen igual. "
                "No se usa SMOTE: con categorías fabricaría indicadores intermedios que no existen."
            ),
            "threshold": THRESHOLD,
            "features": (
                f"{len(INPUTS)} variables que la persona puede escribir: "
                f"{len(NUMERIC)} numéricas y {len(CATEGORICAL)} categóricas. "
                "El ingreso mensual, la deuda sobre ingreso, la tasa y el puntaje no entran."
            ),
        },
        "selection_rule": (
            "Regresión logística con las variables independientes que la persona escribe. "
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
        "scaler": {"mean": means, "scale": scales},
        "features": columns,
        "feature_spec": feature_spec,
        "metrics": metrics,
        "confusion_matrix": {
            "labels": ["No aprobada", "Aprobada"],
            "counts": matrix,
        },
        "roc": curve_points(y_test, proba),
        "leaderboard": [metrics],
        "profiles": {
            "medio": profile_from(frame),
            "aprobada": profile_from(frame.loc[y == 1]),
            "rechazada": profile_from(frame.loc[y == 0]),
        },
        "probability_note": (
            "La probabilidad sale de un modelo con pesos de clase, así que las dos clases "
            "pesaron igual durante el ajuste. Ordena solicitudes; no es el porcentaje histórico "
            "de aprobación. En este archivo se aprueba cerca del 24% de las solicitudes."
        ),
        "portable_check_max_abs_diff": gap,
    }
    OUT.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    write_scores(SCORES, y_test.tolist(), proba)
    write_similar(frame)

    report = evaluate_threshold([int(value) for value in y_test], [float(value) for value in proba], 0.5)
    got = [[report["tn"], report["fp"]], [report["fn"], report["tp"]]]
    if got != matrix:
        raise SystemExit(f"La matriz portable no coincide: {got} != {matrix}")
    sample = card["profiles"]["medio"]
    scored = predict(card, sample)
    if not 0.0 <= scored["p_approved"] <= 1.0:
        raise SystemExit("La probabilidad del perfil medio quedó fuera de 0 y 1.")
    print(
        f"AUC={metrics['roc_auc']:.4f} F1={metrics['f1_weighted']:.4f} "
        f"ACC={metrics['accuracy']:.4f} matriz={matrix} gap={gap:.3e} "
        f"medio={scored['p_approved']:.4f} columnas={len(columns)}"
    )
    print(f"Escrito {OUT}")
    print(f"Escrito {SCORES}")


if __name__ == "__main__":
    main()
