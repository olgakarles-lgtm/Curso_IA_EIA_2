"""Portable scoring for the loan model card. Uses only the standard library."""

from __future__ import annotations

import json
import math
from pathlib import Path

CARD_PATH = Path(__file__).with_name("model_card.json")
SCORES_PATH = Path(__file__).with_name("test_scores.json")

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


def predict(card: dict, values: dict, threshold: float | None = None) -> dict:
    """Score one application. `values` uses the raw units of Loan.csv."""
    features = card["features"]
    missing = [feature for feature in features if feature not in values]
    if missing:
        raise KeyError("Faltan datos: " + ", ".join(missing))

    encoded = []
    for feature in features:
        spec = card["feature_spec"][feature]
        raw = values[feature]
        if spec["type"] == "categorical":
            label = str(raw)
            if label not in spec["mapping"]:
                raise ValueError(f"Valor no reconocido en {feature}: {label}")
            encoded.append(float(spec["mapping"][label]))
        else:
            encoded.append(float(raw))

    scaled = []
    for raw_value, mean, scale in zip(encoded, card["scaler"]["mean"], card["scaler"]["scale"]):
        denominator = scale if scale else 1.0
        scaled.append((raw_value - mean) / denominator)

    coefficients = card["model"]["coefficients"]
    logit = float(card["model"]["intercept"])
    contributions = []
    for feature, coefficient, z_value, raw_value in zip(features, coefficients, scaled, [values[f] for f in features]):
        effect = float(coefficient) * z_value
        logit += effect
        contributions.append(
            {
                "feature": feature,
                "contribution": effect,
                "value": raw_value,
            }
        )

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
        spec = card["feature_spec"][feature]
        if spec["type"] != "numeric":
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
    import csv

    card = load_card()
    data_path = Path(__file__).resolve().parents[1] / "data" / "Loan.csv"
    with data_path.open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    payment = monthly_payment(float(row["LoanAmount"]), float(row["InterestRate"]), int(float(row["LoanDuration"])))
    gap = abs(payment - float(row["MonthlyLoanPayment"]))
    ratio = total_debt_ratio(float(row["MonthlyDebtPayments"]), payment, float(row["MonthlyIncome"]))
    ratio_gap = abs(ratio - float(row["TotalDebtToIncomeRatio"]))
    if gap > 1e-6 or ratio_gap > 1e-6:
        raise SystemExit(f"Formula mismatch payment={gap} ratio={ratio_gap}")

    values = {}
    for feature in card["features"]:
        spec = card["feature_spec"][feature]
        raw = row[feature]
        values[feature] = raw if spec["type"] == "categorical" else float(raw)
    result = predict(card, values)
    print(f"row0 label={result['label']} p_approved={result['p_approved']:.4f}")
    for name in ("medio", "aprobada", "rechazada"):
        profile = dict(card["profiles"][name])
        profile["MonthlyLoanPayment"] = monthly_payment(
            profile["LoanAmount"], profile["InterestRate"], int(profile["LoanDuration"])
        )
        profile["TotalDebtToIncomeRatio"] = total_debt_ratio(
            profile["MonthlyDebtPayments"], profile["MonthlyLoanPayment"], profile["MonthlyIncome"]
        )
        scored = predict(card, profile)
        print(f"{name}: {scored['label']} p={scored['p_approved']:.3f}")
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
