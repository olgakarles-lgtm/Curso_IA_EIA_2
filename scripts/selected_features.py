"""Variables del diagrama de correlación que usa la aplicación.

El diagrama muestra trece nombres. Doce son predictoras y LoanApproved es
la respuesta. En ese grupo no hay variables categóricas.
"""

from __future__ import annotations

TARGET = "LoanApproved"
PREDICTORS = [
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
DIAGRAM = PREDICTORS + [TARGET]
