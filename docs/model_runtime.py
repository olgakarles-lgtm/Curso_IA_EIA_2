"""Portable scoring for the loan model card. Uses only the standard library."""

from __future__ import annotations

import json
import math
from pathlib import Path

CARD_PATH = Path(__file__).with_name("model_card.json")
SCORES_PATH = Path(__file__).with_name("test_scores.json")
SIMILAR_PATH = Path(__file__).with_name("similar_loans.json")
_SIMILAR_CACHE: dict | None = None

COMPUTED_FEATURES = ("MonthlyLoanPayment", "TotalDebtToIncomeRatio")
PERCENT_FEATURES = (
    "InterestRate",
    "BaseInterestRate",
    "CreditCardUtilizationRate",
    "UtilityBillsPaymentHistory",
    "DebtToIncomeRatio",
)


def load_card(path: Path | None = None) -> dict:
    return json.loads((path or CARD_PATH).read_text(encoding="utf-8"))


def load_test_scores(path: Path | None = None) -> tuple[list[int], list[float]]:
    """Labels and approval probabilities on the held-out 6,000 applications."""
    payload = json.loads((path or SCORES_PATH).read_text(encoding="utf-8"))
    return [int(value) for value in payload["y"]], [float(value) for value in payload["p"]]


def load_similar(path: Path | None = None) -> dict:
    """Reference loans used to copy interest rate and credit score."""
    global _SIMILAR_CACHE
    if path is None and _SIMILAR_CACHE is not None:
        return _SIMILAR_CACHE
    table = json.loads((path or SIMILAR_PATH).read_text(encoding="utf-8"))
    if path is None:
        _SIMILAR_CACHE = table
    return table


def monthly_income(annual_income: float) -> float:
    """Ingreso mensual = ingreso anual / 12."""
    return float(annual_income) / 12.0


def debt_to_income(monthly_debt: float, income: float) -> float | None:
    """Deuda actual sobre ingreso = deudas mensuales / ingreso mensual."""
    income = float(income)
    if income <= 0:
        return None
    return float(monthly_debt) / income


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        raise ValueError("No hay créditos de referencia.")
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (float(ordered[middle - 1]) + float(ordered[middle])) / 2.0


def lookup_similar(values: dict, table: dict | None = None) -> dict:
    """Median interest rate and credit score of the nearest reference loans.

    Distance is standardized Euclidean on the numeric inputs, plus one unit
    for each categorical value that does not match.
    """
    table = table or load_similar()
    numeric = table["numeric"]
    categorical = table["categorical"]
    means = table["mean"]
    scales = table["scale"]
    query_numeric = []
    for name, mean, scale in zip(numeric, means, scales):
        denominator = scale if scale else 1.0
        query_numeric.append((float(values[name]) - mean) / denominator)
    query_categorical = [str(values[name]) for name in categorical]
    numeric_count = len(numeric)
    category_count = len(categorical)
    nearest: list[tuple[float, float, float]] = []
    limit = int(table["k"])
    for row in table["rows"]:
        distance = 0.0
        for query, raw, mean, scale in zip(query_numeric, row, means, scales):
            denominator = scale if scale else 1.0
            gap = query - ((float(raw) - mean) / denominator)
            distance += gap * gap
        for offset, query in enumerate(query_categorical):
            if query != row[numeric_count + offset]:
                distance += 1.0
        rate = float(row[numeric_count + category_count])
        score = float(row[numeric_count + category_count + 1])
        nearest.append((distance, rate, score))
    nearest.sort(key=lambda item: item[0])
    chosen = nearest[:limit]
    return {
        "interest_rate": _median([item[1] for item in chosen]),
        "credit_score": int(round(_median([item[2] for item in chosen]))),
        "k": len(chosen),
        "n_reference": int(table["n_reference"]),
        "n_source": int(table["n_source"]),
    }


def derived_fields(values: dict, table: dict | None = None) -> dict:
    """Fields the form shows and does not ask for."""
    income = monthly_income(values["AnnualIncome"])
    looked = lookup_similar(values, table)
    return {
        "MonthlyIncome": income,
        "DebtToIncomeRatio": debt_to_income(values["MonthlyDebtPayments"], income),
        "InterestRate": looked["interest_rate"],
        "CreditScore": looked["credit_score"],
        "lookup_k": looked["k"],
        "lookup_n": looked["n_reference"],
        "lookup_source": looked["n_source"],
    }


def monthly_payment(principal: float, annual_rate: float, months: int) -> float:
    """Installment used in Loan.csv. Matches the standard annuity formula."""
    months = int(months)
    principal = float(principal)
    if months <= 0:
        return 0.0
    monthly_rate = float(annual_rate) / 12.0
    if monthly_rate == 0:
        return principal / months
    growth = (1.0 + monthly_rate) ** months
    return principal * (monthly_rate * growth) / (growth - 1.0)


def total_debt_ratio(monthly_debt: float, payment: float, monthly_income: float) -> float:
    income = float(monthly_income)
    if income <= 0:
        return 0.0
    return (float(monthly_debt) + float(payment)) / income


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exponential = math.exp(logit)
    return exponential / (1.0 + exponential)


def _design_row(card: dict, values: dict) -> list[float]:
    """Numeric inputs, then a 0/1 indicator for each non-reference category."""
    missing = [feature for feature in card["inputs"] if feature not in values]
    if missing:
        raise KeyError("Faltan datos: " + ", ".join(missing))
    encoded = []
    for feature in card["features"]:
        if "=" in feature:
            column, level = feature.split("=", 1)
            label = str(values[column])
            classes = card["feature_spec"][column]["classes"]
            if label not in classes:
                raise ValueError(f"Valor no reconocido en {column}: {label}")
            encoded.append(1.0 if label == level else 0.0)
        else:
            encoded.append(float(values[feature]))
    return encoded


def predict(card: dict, values: dict, threshold: float | None = None) -> dict:
    """Score one application. `values` uses the raw units of Loan.csv.

    Categorical inputs stay as labels. Indicators are built here. Calculated
    and looked-up fields are not model inputs.
    """
    encoded = _design_row(card, values)
    scaled = []
    for raw_value, mean, scale in zip(encoded, card["scaler"]["mean"], card["scaler"]["scale"]):
        denominator = scale if scale else 1.0
        scaled.append((raw_value - mean) / denominator)

    features = card["features"]
    coefficients = card["model"]["coefficients"]
    logit = float(card["model"]["intercept"])
    by_input: dict[str, float] = {}
    for feature, coefficient, z_value in zip(features, coefficients, scaled):
        effect = float(coefficient) * z_value
        logit += effect
        origin = feature.split("=", 1)[0]
        by_input[origin] = by_input.get(origin, 0.0) + effect
    contributions = [
        {"feature": feature, "contribution": by_input[feature], "value": values[feature]}
        for feature in card["inputs"]
    ]

    probability = _sigmoid(logit)
    if threshold is None:
        threshold = float(card["model"]["threshold"])
    else:
        threshold = float(threshold)
    prediction = 1 if probability >= threshold else 0
    contributions.sort(key=lambda item: item["contribution"], reverse=True)
    return {
        "prediction": prediction,
        "label": card["positive_label"] if prediction == 1 else card["negative_label"],
        "p_approved": probability,
        "p_denied": 1.0 - probability,
        "p_class": probability if prediction == 1 else 1.0 - probability,
        "threshold": threshold,
        "logit": logit,
        "contributions": contributions,
    }


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    total = precision + recall
    return (2.0 * precision * recall / total) if total else 0.0


def evaluate_threshold(labels: list[int], probabilities: list[float], threshold: float) -> dict:
    """Confusion counts and rates on the test set at one decision threshold.

    The positive class is approval. A Type I error is a false approval
    (false positive). A Type II error is a missed approval (false negative).
    """
    threshold = float(threshold)
    true_negative = false_positive = false_negative = true_positive = 0
    for label, probability in zip(labels, probabilities):
        predicted = 1 if probability >= threshold else 0
        if label == 0 and predicted == 0:
            true_negative += 1
        elif label == 0 and predicted == 1:
            false_positive += 1
        elif label == 1 and predicted == 0:
            false_negative += 1
        else:
            true_positive += 1

    total = true_negative + false_positive + false_negative + true_positive
    actual_negative = true_negative + false_positive
    actual_positive = false_negative + true_positive
    predicted_negative = true_negative + false_negative
    predicted_positive = true_positive + false_positive
    hits = true_negative + true_positive
    errors = false_positive + false_negative
    precision_approved = _ratio(true_positive, predicted_positive)
    recall_approved = _ratio(true_positive, actual_positive)
    precision_denied = _ratio(true_negative, predicted_negative)
    recall_denied = _ratio(true_negative, actual_negative)
    f1_approved = _f1(precision_approved, recall_approved)
    f1_denied = _f1(precision_denied, recall_denied)
    return {
        "threshold": threshold,
        "n": total,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
        "hits": hits,
        "errors": errors,
        "actual_negative": actual_negative,
        "actual_positive": actual_positive,
        "accuracy": _ratio(hits, total),
        "error_rate": _ratio(errors, total),
        "type_i_rate": _ratio(false_positive, actual_negative),
        "type_ii_rate": _ratio(false_negative, actual_positive),
        "precision_approved": precision_approved,
        "recall_approved": recall_approved,
        "specificity": recall_denied,
        "f1_approved": f1_approved,
        "f1_weighted": _ratio(f1_approved * actual_positive + f1_denied * actual_negative, total),
    }


def outside_training_range(card: dict, values: dict) -> list[dict]:
    flags = []
    for feature, raw_value in values.items():
        spec = card["feature_spec"].get(feature)
        if spec is None or spec["type"] != "numeric":
            continue
        value = float(raw_value)
        if value < spec["min"] or value > spec["max"]:
            flags.append(
                {
                    "feature": feature,
                    "value": value,
                    "min": spec["min"],
                    "max": spec["max"],
                }
            )
    return flags


if __name__ == "__main__":
    if monthly_income(12_000) != 1_000:
        raise SystemExit("El ingreso mensual no es el anual dividido entre 12.")
    if debt_to_income(100, 1_000) != 0.1 or debt_to_income(100, 0) is not None:
        raise SystemExit("La deuda sobre ingreso no usa deudas mensuales / ingreso mensual.")

    card = load_card()
    for name in ("medio", "aprobada", "rechazada"):
        profile = card["profiles"][name]
        scored = predict(card, profile)
        derived = derived_fields(profile)
        print(
            f"{name}: {scored['label']} p={scored['p_approved']:.3f} "
            f"mensual={derived['MonthlyIncome']:.0f} tasa={derived['InterestRate']:.3f} "
            f"puntaje={derived['CreditScore']}"
        )
    if SCORES_PATH.exists():
        labels, probabilities = load_test_scores()
        report = evaluate_threshold(labels, probabilities, 0.5)
        expected = card["confusion_matrix"]["counts"]
        got = [[report["tn"], report["fp"]], [report["fn"], report["tp"]]]
        if got != expected:
            raise SystemExit(f"Matriz en 0,5 no coincide: {got} != {expected}")
        print(
            f"scores n={report['n']} acc={report['accuracy']:.4f} "
            f"f1={report['f1_weighted']:.4f} tipoI={report['fp']} tipoII={report['fn']}"
        )
    print("runtime ok")
