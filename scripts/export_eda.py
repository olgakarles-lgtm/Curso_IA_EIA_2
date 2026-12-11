"""Summarize Loan.csv for the exploratory section of the browser app.

The summary is static JSON. GitHub Pages cannot run pandas, and the browser
build should not download the full file. If the working copy of Loan.csv was
trimmed, the script reads the full training file from git HEAD.
"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Loan.csv"
CARD = ROOT / "docs" / "model_card.json"
OUT = ROOT / "docs" / "eda_summary.json"

HISTOGRAM_BINS = 12
SAMPLE_PER_CLASS = 6
FOCUS = [
    "AnnualIncome",
    "CreditScore",
    "LoanAmount",
    "InterestRate",
    "MonthlyIncome",
    "DebtToIncomeRatio",
    "TotalDebtToIncomeRatio",
    "NetWorth",
    "Age",
    "LoanDuration",
    "Experience",
    "MonthlyDebtPayments",
]


def load_frame() -> pd.DataFrame:
    frame = pd.read_csv(DATA)
    if {"LoanDuration", "LoanApproved", "MonthlyIncome"}.issubset(frame.columns):
        return frame
    raw = subprocess.check_output(["git", "show", "HEAD:data/Loan.csv"], cwd=ROOT)
    return pd.read_csv(io.BytesIO(raw))


def histogram(series: pd.Series) -> dict:
    values = series.astype(float).to_numpy()
    counts, edges = np.histogram(values, bins=HISTOGRAM_BINS)
    return {
        "counts": [int(value) for value in counts],
        "edges": [round(float(value), 4) for value in edges],
    }


def category_rows(frame: pd.DataFrame, column: str) -> list[dict]:
    grouped = (
        frame.groupby(column, dropna=False)["LoanApproved"]
        .agg(count="size", approved="sum")
        .reset_index()
        .sort_values("count", ascending=False)
    )
    rows = []
    for record in grouped.to_dict(orient="records"):
        count = int(record["count"])
        approved = int(record["approved"])
        rows.append(
            {
                "value": str(record[column]),
                "count": count,
                "approved": approved,
                "denied": count - approved,
                "approval_rate": round(approved / count, 4) if count else 0.0,
            }
        )
    return rows


def main() -> None:
    frame = load_frame()
    card = json.loads(CARD.read_text(encoding="utf-8"))
    categorical = [
        feature
        for feature, spec in card["feature_spec"].items()
        if spec["type"] == "categorical" and feature in frame.columns
    ]
    numeric = [
        feature
        for feature, spec in card["feature_spec"].items()
        if spec["type"] == "numeric" and feature in frame.columns
    ]
    target = frame["LoanApproved"].astype(int)
    approved = int(target.sum())
    denied = int((target == 0).sum())

    stats = []
    for feature in numeric:
        series = frame[feature].astype(float)
        stats.append(
            {
                "feature": feature,
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std()), 4),
                "min": round(float(series.min()), 4),
                "p50": round(float(series.median()), 4),
                "max": round(float(series.max()), 4),
            }
        )

    focus = [feature for feature in FOCUS if feature in numeric]
    full_columns = [feature for feature in numeric if feature != "RiskScore"] + ["LoanApproved"]
    full = frame[full_columns].astype(float).corr()
    full_labels = list(full.columns)
    full_matrix = [[round(float(full.loc[row, column]), 2) for column in full_labels] for row in full_labels]
    correlated = frame[focus + ["LoanApproved"]].astype(float).corr()
    labels = list(correlated.columns)
    matrix = [[round(float(correlated.loc[row, column]), 3) for column in labels] for row in labels]
    with_target = (
        correlated["LoanApproved"]
        .drop(labels=["LoanApproved"])
        .abs()
        .sort_values(ascending=False)
    )

    sample_columns = [
        "Age",
        "EmploymentStatus",
        "EducationLevel",
        "AnnualIncome",
        "CreditScore",
        "LoanAmount",
        "LoanDuration",
        "InterestRate",
        "MonthlyIncome",
        "DebtToIncomeRatio",
        "LoanPurpose",
        "NetWorth",
        "LoanApproved",
    ]
    sample_columns = [column for column in sample_columns if column in frame.columns]
    denied_rows = frame.loc[target == 0, sample_columns].iloc[::800].head(SAMPLE_PER_CLASS)
    approved_rows = frame.loc[target == 1, sample_columns].iloc[::200].head(SAMPLE_PER_CLASS)
    sample = pd.concat([denied_rows, approved_rows], ignore_index=True)

    payload = {
        "rows": int(len(frame)),
        "approved": approved,
        "denied": denied,
        "approval_rate": round(approved / len(frame), 4),
        "numeric": stats,
        "categorical": {column: category_rows(frame, column) for column in categorical},
        "histograms": {feature: histogram(frame[feature]) for feature in numeric},
        "correlation": {"features": labels, "matrix": matrix},
        "full_correlation": {"features": full_labels, "matrix": full_matrix},
        "strongest_with_approval": [
            {"feature": feature, "correlation": round(float(correlated.loc[feature, "LoanApproved"]), 3)}
            for feature in with_target.index
        ],
        "sample_columns": sample_columns,
        "sample": json.loads(sample.to_json(orient="records")),
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Escrito {OUT} filas={payload['rows']} aprobadas={approved}")


if __name__ == "__main__":
    main()
