"""Variables independientes que usa la aplicación.

El formulario pide estas columnas. El ingreso mensual y la deuda actual sobre
ingreso se calculan. La tasa y el puntaje se copian de créditos parecidos.
Esas cuatro no entran al modelo: repetirían información que ya está en las
columnas que la persona escribe, o serían una función de esas mismas columnas.
"""

from __future__ import annotations

TARGET = "LoanApproved"

NUMERIC = [
    "Age",
    "AnnualIncome",
    "MonthlyDebtPayments",
    "LoanAmount",
    "LoanDuration",
    "NetWorth",
    "NumberOfDependents",
    "JobTenure",
    "LengthOfCreditHistory",
    "BankruptcyHistory",
    "PreviousLoanDefaults",
]

CATEGORICAL = [
    "EmploymentStatus",
    "EducationLevel",
    "MaritalStatus",
    "HomeOwnershipStatus",
    "LoanPurpose",
]

INPUTS = NUMERIC + CATEGORICAL
CALCULATED = ["MonthlyIncome", "DebtToIncomeRatio"]
LOOKED_UP = ["InterestRate", "CreditScore"]

# Correlación y descriptivos: solo las numéricas que entran al modelo, más la respuesta.
DIAGRAM = NUMERIC + [TARGET]

# Nombre antiguo. El entrenador de varios clasificadores ya no publica la ficha.
PREDICTORS = list(INPUTS)
