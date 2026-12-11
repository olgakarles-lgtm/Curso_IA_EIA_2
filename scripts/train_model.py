"""Compare extra classifiers. This does not publish the browser model.

The card, the ROC curve and the test scores used by the app are written by
scripts/fit_reduced_model.py, on the independent inputs only. Running this
file calls that script. The older multi-model routine stays as
train_comparisons and is not the published model.


The notebook fits LogisticRegression on this file, then lists ten more
classifiers in a template that never binds `df_all`. This script trains those
classifiers on Loan.csv with the same split, scaling and SMOTE settings, and
writes a portable model card for the Streamlit app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Loan.csv"
OUT = ROOT / "docs" / "model_card.json"
SCORES = ROOT / "docs" / "test_scores.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_test_scores import write_scores  # noqa: E402
from selected_features import PREDICTORS, TARGET  # noqa: E402
# ApplicationDate is an identifier. RiskScore alone separates the classes
# (AUC 0.987) and is reconstructed from the label, so it is not an input a
# person can provide when asking whether a loan would be approved.
DROP = [TARGET, "ApplicationDate", "RiskScore"]
RANDOM_STATE = 42
THRESHOLD = 0.5

CATEGORICAL = [
    "EmploymentStatus",
    "EducationLevel",
    "MaritalStatus",
    "HomeOwnershipStatus",
    "LoanPurpose",
]


def metrics_row(name: str, y_true, y_pred, y_proba) -> dict:
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_approved": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def profile_from(frame: pd.DataFrame, features: list[str]) -> dict:
    profile = {}
    for feature in features:
        series = frame[feature]
        if feature in CATEGORICAL:
            profile[feature] = str(series.mode().iloc[0])
        else:
            value = float(series.median())
            if float(value).is_integer():
                profile[feature] = int(value)
            else:
                profile[feature] = round(value, 6)
    return profile


def load_loans() -> pd.DataFrame:
    frame = pd.read_csv(DATA)
    needed = set(PREDICTORS) | {TARGET}
    if needed.issubset(frame.columns):
        return frame
    import io
    import subprocess

    raw = subprocess.check_output(["git", "show", "HEAD:data/Loan.csv"], cwd=ROOT)
    return pd.read_csv(io.BytesIO(raw))


def train_comparisons() -> None:
    df = load_loans()
    y = df[TARGET].astype(int)
    features = list(PREDICTORS)
    work = df[features].copy()

    encoders: dict[str, LabelEncoder] = {}
    for column in CATEGORICAL:
        if column not in work.columns:
            continue
        encoder = LabelEncoder()
        work[column] = encoder.fit_transform(work[column].astype(str))
        encoders[column] = encoder

    x_train, x_test, y_train, y_test = train_test_split(
        work,
        y,
        train_size=0.7,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    # The notebook split is unstratified. Stratifying keeps the 24% approval
    # rate in both folds. The random_state and 70/30 ratio stay the same.
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    sampler = SMOTE(random_state=RANDOM_STATE)
    x_balanced, y_balanced = sampler.fit_resample(x_train_scaled, y_train)

    candidates = {
        "Regresión logística": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "KNeighbors": KNeighborsClassifier(),
        "SGDClassifier": SGDClassifier(loss="log_loss", random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
            verbosity=0,
        ),
    }

    leaderboard = []
    fitted = {}
    for name, model in candidates.items():
        print(f"Entrenando {name}...", flush=True)
        model.fit(x_balanced, y_balanced)
        proba = model.predict_proba(x_test_scaled)[:, 1]
        pred = (proba >= THRESHOLD).astype(int)
        row = metrics_row(name, y_test, pred, proba)
        leaderboard.append(row)
        fitted[name] = model
        print(
            f"  F1={row['f1_weighted']:.4f} AUC={row['roc_auc']:.4f} ACC={row['accuracy']:.4f}",
            flush=True,
        )

    leaderboard.sort(key=lambda row: (row["f1_weighted"], row["roc_auc"], row["f1_approved"]), reverse=True)
    best_name = leaderboard[0]["model"]
    # Prefer logistic regression when it is essentially tied: it is the model
    # the notebook actually fits on this dataset, and its coefficients explain
    # a single application. A gap below 0.01 weighted F1 is not a material win.
    logistic = next(row for row in leaderboard if row["model"] == "Regresión logística")
    chosen_name = best_name
    choice_reason = "mayor F1 ponderado en el conjunto de prueba"
    if best_name != "Regresión logística" and leaderboard[0]["f1_weighted"] - logistic["f1_weighted"] < 0.01:
        chosen_name = "Regresión logística"
        choice_reason = (
            "el mejor F1 ponderado queda a menos de un punto de la regresión logística, "
            "que es el modelo entrenado en el notebook sobre este archivo y permite "
            "explicar cada solicitud con sus coeficientes"
        )
    chosen = fitted[chosen_name]
    if not hasattr(chosen, "coef_"):
        raise SystemExit(f"El modelo elegido no es lineal y no tiene exportación portable: {chosen_name}")

    proba = chosen.predict_proba(x_test_scaled)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    matrix = confusion_matrix(y_test, pred).tolist()
    chosen_metrics = next(row for row in leaderboard if row["model"] == chosen_name)

    coefficients = chosen.coef_.ravel()
    intercept = float(chosen.intercept_.ravel()[0])
    # Sanity check: pure-Python score must match predict_proba.
    sample = x_test_scaled[:25]
    manual = []
    for row in sample:
        logit = intercept + float(np.dot(coefficients, row))
        if logit >= 0:
            probability = 1 / (1 + np.exp(-logit))
        else:
            exponential = np.exp(logit)
            probability = exponential / (1 + exponential)
        manual.append(probability)
    gap = float(np.max(np.abs(np.array(manual) - proba[:25])))
    print(f"Elegido: {chosen_name}. Max abs diff proba={gap:.3e}")
    if gap > 1e-6:
        raise SystemExit("La inferencia portable no coincide con scikit-learn")

    feature_spec = {}
    for column in features:
        if column in CATEGORICAL:
            classes = [str(value) for value in encoders[column].classes_]
            feature_spec[column] = {
                "type": "categorical",
                "mapping": {label: index for index, label in enumerate(classes)},
                "classes": classes,
            }
        else:
            series = df[column]
            feature_spec[column] = {
                "type": "numeric",
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
            }

    raw = df[features]
    card = {
        "dataset": "Loan.csv",
        "rows": int(len(df)),
        "approval_rate": float(y.mean()),
        "target": TARGET,
        "positive_label": "Aprobada",
        "negative_label": "No aprobada",
        "excluded_features": {
            "ApplicationDate": "Es la fecha de la solicitud, no una característica de la persona.",
            "RiskScore": (
                "Por sí solo separa las clases con AUC 0.987 y se reconstruye casi por completo "
                "cuando se conoce la decisión. Pedirlo en el formulario vaciaría la predicción."
            ),
        },
        "preprocessing": {
            "split": "70/30 estratificado, random_state=42",
            "encoding": "LabelEncoder sobre las variables categóricas, ajustado con todo el archivo porque las categorías son cerradas",
            "scaling": "StandardScaler ajustado solo con entrenamiento",
            "balancing": "SMOTE 1:1, random_state=42, solo sobre entrenamiento",
            "threshold": THRESHOLD,
        },
        "selection_rule": "Mayor F1 ponderado en prueba; desempate por ROC-AUC. " + choice_reason,
        "best_reported_model": best_name,
        "model_name": chosen_name,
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
        "features": features,
        "feature_spec": feature_spec,
        "metrics": chosen_metrics,
        "confusion_matrix": {
            "labels": ["No aprobada", "Aprobada"],
            "counts": matrix,
        },
        "leaderboard": leaderboard,
        "profiles": {
            "medio": profile_from(raw, features),
            "aprobada": profile_from(raw.loc[y == 1], features),
            "rechazada": profile_from(raw.loc[y == 0], features),
        },
        "probability_note": (
            "La probabilidad sale de un modelo entrenado con SMOTE, así que las dos clases "
            "pesaron igual durante el ajuste. Ordena solicitudes; no es el porcentaje histórico "
            "de aprobación. En este archivo se aprueba cerca del 24% de las solicitudes."
        ),
        "portable_check_max_abs_diff": gap,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    write_scores(SCORES, y_test.tolist(), proba)
    print(f"Escrito {OUT}")
    print(f"Escrito {SCORES}")
    print(json.dumps(leaderboard, indent=2, ensure_ascii=False))


def main() -> None:
    from fit_reduced_model import main as fit_main

    fit_main()


if __name__ == "__main__":
    main()
