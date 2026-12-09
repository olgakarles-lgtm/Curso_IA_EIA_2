"""Portable scoring for the loan model card. Uses only the standard library."""

from __future__ import annotations

import json
import math
from pathlib import Path

CARD_PATH = Path(__file__).with_name("model_card.json")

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


def predict(card: dict, values: dict) -> dict:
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
    threshold = float(card["model"]["threshold"])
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
    print("runtime ok")
