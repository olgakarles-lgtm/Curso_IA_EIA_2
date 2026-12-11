"""Evaluación de crédito: cuatro secciones, modelo local y analista de Groq en el formulario."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st

from groq_client import chat, choose_model, list_chat_models
from model_runtime import (
    PERCENT_FEATURES,
    derived_fields,
    evaluate_threshold,
    load_card,
    load_test_scores,
    outside_training_range,
    predict,
)

CARD = load_card()
TEST_LABELS, TEST_PROBABILITIES = load_test_scores()
BASE_REPORT = evaluate_threshold(TEST_LABELS, TEST_PROBABILITIES, 0.5)
EDA = json.loads(Path(__file__).with_name("eda_summary.json").read_text(encoding="utf-8"))

SECTIONS = (
    "Descripción del problema",
    "Estadísticos y análisis exploratorio",
    "Desempeño del modelo",
    "Formulario de evaluación de crédito",
)

LABELS = {
    "Age": "Edad",
    "AnnualIncome": "Ingreso anual",
    "CreditScore": "Puntaje de crédito",
    "EmploymentStatus": "Situación laboral",
    "EducationLevel": "Estudios",
    "Experience": "Años de experiencia",
    "LoanAmount": "Monto solicitado",
    "LoanDuration": "Plazo",
    "MaritalStatus": "Estado civil",
    "NumberOfDependents": "Personas a cargo",
    "HomeOwnershipStatus": "Vivienda",
    "MonthlyDebtPayments": "Deudas mensuales actuales",
    "CreditCardUtilizationRate": "Uso de las tarjetas",
    "NumberOfOpenCreditLines": "Líneas de crédito abiertas",
    "NumberOfCreditInquiries": "Consultas de crédito recientes",
    "DebtToIncomeRatio": "Deuda actual sobre ingreso",
    "BankruptcyHistory": "Quiebra previa",
    "LoanPurpose": "Destino del crédito",
    "PreviousLoanDefaults": "Incumplimientos previos",
    "PaymentHistory": "Historial de pago",
    "LengthOfCreditHistory": "Antigüedad del historial",
    "SavingsAccountBalance": "Ahorros",
    "CheckingAccountBalance": "Cuenta corriente",
    "TotalAssets": "Activos",
    "TotalLiabilities": "Pasivos",
    "MonthlyIncome": "Ingreso mensual",
    "UtilityBillsPaymentHistory": "Servicios pagados a tiempo",
    "JobTenure": "Antigüedad en el empleo",
    "NetWorth": "Patrimonio neto",
    "BaseInterestRate": "Tasa base de referencia",
    "InterestRate": "Tasa de interés",
    "MonthlyLoanPayment": "Cuota mensual",
    "TotalDebtToIncomeRatio": "Deuda total sobre ingreso",
}

VALUE_LABELS = {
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

WHY = {
    "MonthlyIncome": "Se calcula como el ingreso anual dividido entre 12. No se pide y no entra al modelo.",
    "AnnualIncome": "Es el ingreso del año. El mensual sale de dividirlo entre 12.",
    "MonthlyDebtPayments": "Son las deudas que ya se pagan cada mes. Con el ingreso mensual forman la razón de deuda.",
    "DebtToIncomeRatio": "Se calcula como las deudas mensuales divididas entre el ingreso mensual. No se pide.",
    "NetWorth": "Es lo que queda al restar las deudas de los bienes. Los activos, por separado, se mueven casi igual.",
    "LoanAmount": "Es el monto que se pide. Un monto mayor, con el resto fijo, empuja a no aprobar.",
    "LoanDuration": "Es el plazo en meses. Reparte el monto en más o menos cuotas.",
    "InterestRate": "No se escribe. Se copia la mediana de la tasa en créditos parecidos del archivo.",
    "LoanPurpose": "El destino entra como categoría: vivienda, vehículo, estudio, deudas u otro.",
    "CreditScore": "No se escribe. Se copia la mediana del puntaje en créditos parecidos del archivo.",
    "LengthOfCreditHistory": "Son los años de historial de crédito observado.",
    "BankruptcyHistory": "Indica si hubo una quiebra previa. En el archivo es sí o no.",
    "PreviousLoanDefaults": "Indica si hubo incumplimientos de créditos anteriores.",
    "Age": "Sitúa la etapa de la persona. La experiencia total no se pide: en el archivo se mueve casi igual que la edad.",
    "EmploymentStatus": "Empleado, independiente o sin empleo. Cambia la continuidad del ingreso.",
    "EducationLevel": "Los estudios entran como categoría, no como una escala de más a menos.",
    "JobTenure": "Es la antigüedad en el empleo actual. En el archivo no se mueve con la edad.",
    "MaritalStatus": "El estado civil entra como categoría. En este archivo casi no separa las aprobaciones.",
    "NumberOfDependents": "Las personas a cargo aumentan los gastos que compiten con la cuota.",
    "HomeOwnershipStatus": "Vivienda propia, con hipoteca, en arriendo u otra.",
}

GROUPS = (
    (
        "Persona",
        "Edad, hogar, estudios, trabajo y dos antecedentes. La experiencia total no se pide: se mueve casi igual que la edad.",
        [
            "Age",
            "JobTenure",
            "LengthOfCreditHistory",
            "NumberOfDependents",
            "MaritalStatus",
            "EducationLevel",
            "EmploymentStatus",
            "HomeOwnershipStatus",
            "BankruptcyHistory",
            "PreviousLoanDefaults",
        ],
    ),
    (
        "Ingreso y deudas",
        "Se escriben el ingreso anual, las deudas mensuales y el patrimonio. El ingreso mensual y la deuda sobre ingreso se calculan.",
        ["AnnualIncome", "MonthlyDebtPayments", "NetWorth"],
    ),
    (
        "El crédito pedido",
        "Se escriben el monto, el plazo y el destino. La tasa y el puntaje salen de créditos parecidos del archivo.",
        ["LoanAmount", "LoanDuration", "LoanPurpose"],
    ),
)

PROFILES = (
    ("cero", "En cero"),
    ("medio", "Valores medios"),
    ("aprobada", "Suele aprobarse"),
    ("rechazada", "Suele rechazarse"),
)
PROFILE_BY_LABEL = {label: key for key, label in PROFILES}

YES_NO = {"BankruptcyHistory", "PreviousLoanDefaults"}
INTEGER_FEATURES = {
    "Age",
    "CreditScore",
    "LoanDuration",
    "NumberOfDependents",
    "BankruptcyHistory",
    "PreviousLoanDefaults",
    "LengthOfCreditHistory",
    "JobTenure",
    "AnnualIncome",
    "MonthlyDebtPayments",
    "LoanAmount",
    "NetWorth",
}
MONEY_FEATURES = {
    "AnnualIncome",
    "MonthlyIncome",
    "MonthlyDebtPayments",
    "LoanAmount",
    "NetWorth",
}
FIELD_UNIT = {
    "Age": "años",
    "JobTenure": "años",
    "LengthOfCreditHistory": "años",
    "NumberOfDependents": "personas",
    "AnnualIncome": "dólares",
    "MonthlyDebtPayments": "dólares",
    "NetWorth": "dólares",
    "LoanAmount": "dólares",
    "LoanDuration": "meses",
}
# min is what the box can show, so every number can open at 0.
# floor is the lowest value Evaluar accepts. step is 1 so a click can replace the digits.
FORM_LIMITS = {
    "Age": {"min": 0, "max": 100, "floor": 18, "step": 1},
    "JobTenure": {"min": 0, "max": 50, "floor": 0, "step": 1},
    "LengthOfCreditHistory": {"min": 0, "max": 50, "floor": 0, "step": 1},
    "NumberOfDependents": {"min": 0, "max": 10, "floor": 0, "step": 1},
    "AnnualIncome": {"min": 0, "max": 1_000_000, "floor": 0, "step": 1},
    "MonthlyDebtPayments": {"min": 0, "max": 20_000, "floor": 0, "step": 1},
    "NetWorth": {"min": 0, "max": 5_000_000, "floor": 0, "step": 1},
    "LoanAmount": {"min": 0, "max": 500_000, "floor": 1000, "step": 1},
    "LoanDuration": {"min": 0, "max": 120, "floor": 12, "step": 12},
}
FORM_GROUPS = tuple((title, features) for title, _text, features in GROUPS)
_grouped = [feature for _, _, features in GROUPS for feature in features]
_form_fields = [feature for _, features in FORM_GROUPS for feature in features]
_number_fields = [feature for feature in CARD["numeric_inputs"] if feature not in YES_NO]
if set(_grouped) != set(CARD["inputs"]) or not set(CARD["inputs"]) <= set(WHY):
    raise RuntimeError("La descripción no cubre las variables que se piden.")
if set(_form_fields) != set(CARD["inputs"]):
    raise RuntimeError("El formulario no pide las variables que la persona escribe.")
if set(FORM_LIMITS) != set(_number_fields) or set(FIELD_UNIT) != set(_number_fields):
    raise RuntimeError("Cada campo numérico necesita unidad y límites.")
if set(CARD["calculated"]) != {"MonthlyIncome", "DebtToIncomeRatio"}:
    raise RuntimeError("El cálculo automático no coincide con ingreso mensual y deuda sobre ingreso.")
if set(CARD["looked_up"]) != {"InterestRate", "CreditScore"}:
    raise RuntimeError("La consulta al archivo no coincide con tasa y puntaje.")
_diagram = list(EDA["correlation"]["features"])
if _diagram[-1] != "LoanApproved" or set(_diagram[:-1]) != set(CARD["numeric_inputs"]):
    raise RuntimeError("La correlación no coincide con las numéricas del modelo.")
if set(EDA["histograms"]) != set(CARD["numeric_inputs"]):
    raise RuntimeError("Falta el histograma de alguna numérica.")
if set(EDA["categorical"]) != set(CARD["categorical_inputs"]):
    raise RuntimeError("Falta alguna categoría en los estadísticos.")


def feature_label(name: str) -> str:
    if name == "LoanApproved":
        return "Aprobación"
    if "=" in name:
        column, level = name.split("=", 1)
        return f"{LABELS.get(column, column)}: {VALUE_LABELS.get(level, level)}"
    return LABELS.get(name, name)


def widget_key(feature: str) -> str:
    return f"in_{feature}"


def _count(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    digits = f"{abs(value):,.0f}".replace(",", ".")
    return f"{sign}$ {digits}"


def _percent(value: float) -> str:
    percent = value * 100
    digits = f"{percent:.2f}" if 0 < abs(percent) < 0.1 else f"{percent:.1f}"
    return digits.replace(".", ",") + " %"


def _plain(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def display_value(feature: str, value) -> str:
    if value is None:
        return "No se calcula"
    spec = CARD["feature_spec"].get(feature)
    if spec and spec["type"] == "categorical":
        return VALUE_LABELS.get(str(value), str(value))
    if feature in YES_NO:
        return "Sí" if int(value) == 1 else "No"
    if feature in PERCENT_FEATURES or feature == "DebtToIncomeRatio":
        return _percent(float(value))
    if feature in MONEY_FEATURES:
        return _money(float(value))
    if feature in INTEGER_FEATURES:
        suffix = ""
        if feature == "LoanDuration":
            suffix = " meses"
        elif feature in ("Age", "JobTenure", "LengthOfCreditHistory"):
            suffix = " años"
        elif feature == "NumberOfDependents":
            suffix = " personas"
        return f"{int(round(float(value)))}{suffix}"
    return _plain(float(value))


def _tick(feature: str, value: float) -> str:
    if feature in MONEY_FEATURES:
        return _money(value)
    if feature in PERCENT_FEATURES or feature == "DebtToIncomeRatio":
        return _percent(value)
    if feature in INTEGER_FEATURES:
        return str(int(round(value)))
    return _plain(value)


def _widget_default(feature: str, raw) -> object:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        label = str(raw)
        return label if label in spec["classes"] else spec["reference"]
    if feature in YES_NO:
        return "Sí" if int(round(float(raw))) == 1 else "No"
    if feature == "LoanDuration":
        months = int(round(float(raw)))
        if months <= 0:
            return 0
        snapped = int(round(months / 12.0) * 12)
        return min(120, max(12, snapped))
    return int(round(float(raw)))


def _zero_widget(feature: str) -> object:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        return None
    if feature in YES_NO:
        return "No"
    return 0


def apply_profile(name: str) -> None:
    for feature in CARD["inputs"]:
        if name == "cero":
            st.session_state[widget_key(feature)] = _zero_widget(feature)
        else:
            st.session_state[widget_key(feature)] = _widget_default(feature, CARD["profiles"][name][feature])
    st.session_state["profile_name"] = name


def read_widget(feature: str):
    key = widget_key(feature)
    if key not in st.session_state:
        name = st.session_state.get("profile_name", "cero")
        if name == "cero":
            st.session_state[key] = _zero_widget(feature)
        else:
            st.session_state[key] = _widget_default(feature, CARD["profiles"][name][feature])
    raw = st.session_state[key]
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        if raw in (None, ""):
            return None
        return str(raw)
    if feature in YES_NO:
        return 1 if raw == "Sí" else 0
    return int(raw)


def build_application() -> dict:
    return {feature: read_widget(feature) for feature in CARD["inputs"]}


def field_label(feature: str) -> str:
    return f"{LABELS[feature]} ({FIELD_UNIT[feature]})"


def _limit_text(feature: str, widget_value: float) -> str:
    if feature in MONEY_FEATURES:
        return _money(float(widget_value))
    return f"{int(widget_value)} {FIELD_UNIT[feature]}"


def category_options(feature: str) -> list[str]:
    spec = CARD["feature_spec"][feature]
    rest = [label for label in spec["classes"] if label != spec["reference"]]
    return [spec["reference"], *rest]


def collect_form_errors() -> list[str]:
    errors = []
    for feature in CARD["categorical_inputs"]:
        value = st.session_state.get(widget_key(feature))
        if value in (None, ""):
            errors.append(f"{LABELS[feature]}: elige una opción.")
    for feature in _number_fields:
        rule = FORM_LIMITS[feature]
        value = float(st.session_state.get(widget_key(feature), 0))
        if feature == "LoanDuration" and value % 12 != 0:
            errors.append("Plazo (meses): elige un múltiplo de 12, entre 12 y 120.")
            continue
        if value < float(rule["floor"]) or value > float(rule["max"]):
            errors.append(
                f"{field_label(feature)}: entre {_limit_text(feature, rule['floor'])} "
                f"y {_limit_text(feature, rule['max'])}."
            )
    age = float(st.session_state.get(widget_key("Age"), 0))
    age_rule = FORM_LIMITS["Age"]
    age_ok = float(age_rule["floor"]) <= age <= float(age_rule["max"])
    if age_ok:
        for feature, sentence in (
            ("JobTenure", "La antigüedad en el empleo no puede superar la edad."),
            ("LengthOfCreditHistory", "La antigüedad del historial no puede superar la edad."),
        ):
            rule = FORM_LIMITS[feature]
            value = float(st.session_state.get(widget_key(feature), 0))
            if float(rule["floor"]) <= value <= float(rule["max"]) and value > age:
                errors.append(sentence)
    return errors


def _visible_label(feature: str) -> str:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical" or feature in YES_NO:
        return LABELS[feature]
    return field_label(feature)


def _field_help(feature: str) -> str:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        return "Elige una opción. Empieza en blanco."
    if feature in YES_NO:
        return "Elige sí o no."
    rule = FORM_LIMITS[feature]
    if feature == "LoanDuration":
        return "Entre 12 y 120 meses, de 12 en 12. Al hacer clic se selecciona el número para escribir otro."
    return (
        f"Entre {_limit_text(feature, rule['floor'])} y {_limit_text(feature, rule['max'])}. "
        "Al hacer clic se selecciona el número para escribir otro."
    )


def field(feature: str) -> None:
    key = widget_key(feature)
    spec = CARD["feature_spec"][feature]
    with st.container(gap=None):
        st.markdown(
            f'<p class="field-label" title="{html.escape(_field_help(feature))}">'
            f"{html.escape(_visible_label(feature))}</p>",
            unsafe_allow_html=True,
        )
        if spec["type"] == "categorical":
            st.selectbox(
                LABELS[feature],
                category_options(feature),
                index=None,
                format_func=lambda label: VALUE_LABELS.get(label, label),
                key=key,
                placeholder="",
                label_visibility="collapsed",
            )
            return
        if feature in YES_NO:
            st.selectbox(
                LABELS[feature],
                ["No", "Sí"],
                key=key,
                label_visibility="collapsed",
            )
            return
        rule = FORM_LIMITS[feature]
        st.number_input(
            field_label(feature),
            min_value=rule["min"],
            max_value=rule["max"],
            step=rule["step"],
            key=key,
            label_visibility="collapsed",
        )


def arm_number_inputs() -> None:
    """Select the whole number on click so the next digit replaces the zero."""
    import streamlit.components.v1 as components

    components.html(
        """
        <script>
        const root = window.parent.document;
        function arm(doc) {
          if (!doc || !doc.querySelectorAll) return;
          doc.querySelectorAll('[data-testid="stNumberInput"] input, input[type="number"]').forEach((el) => {
            if (el.dataset.selectOnFocus === "1") return;
            el.dataset.selectOnFocus = "1";
            const selectAll = () => { try { el.select(); } catch (err) {} };
            el.addEventListener("focus", selectAll);
            el.addEventListener("mouseup", (event) => { event.preventDefault(); selectAll(); });
          });
        }
        function scan(doc) {
          arm(doc);
          doc.querySelectorAll("iframe").forEach((frame) => {
            try { if (frame.contentDocument) scan(frame.contentDocument); } catch (err) {}
          });
        }
        scan(root);
        </script>
        """,
        height=0,
    )


FORM_COLUMNS = 5


def render_fields(features: list[str]) -> None:
    for start in range(0, len(features), FORM_COLUMNS):
        row = features[start : start + FORM_COLUMNS]
        columns = st.columns(FORM_COLUMNS, vertical_alignment="bottom", gap="small")
        for column, feature in zip(columns, row):
            with column:
                field(feature)


def current_threshold() -> float:
    return float(st.session_state.get("decision_threshold", 0.5))


def input_features() -> list[str]:
    return list(CARD["inputs"])


def snapshot_inputs() -> None:
    """Keep form values when that page is not on screen.

    Streamlit drops a widget's session value if the widget is not drawn.
    The copy lives under a key that is not a widget.
    """
    saved = st.session_state.setdefault("saved_inputs", {})
    for feature in input_features():
        key = widget_key(feature)
        if key in st.session_state:
            saved[key] = st.session_state[key]


def restore_inputs() -> None:
    for key, value in st.session_state.get("saved_inputs", {}).items():
        st.session_state.setdefault(key, value)


def go(section: str) -> None:
    st.session_state.nav = section


def system_prompt(case: dict | None, threshold: float) -> str:
    metrics = CARD["metrics"]
    coefficients = sorted(
        zip(CARD["features"], CARD["model"]["coefficients"]),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    coefficient_lines = "\n".join(
        f"- {feature_label(name)} ({name}): {coef:+.3f}" for name, coef in coefficients
    )
    case_block = ""
    if case:
        case_block = (
            "\n\nSolicitud vigente. Es la única que puedes comentar. "
            "La clase y la probabilidad de aprobación son las de este JSON:\n"
            + json.dumps(case, ensure_ascii=False)
        )
    asked = len(CARD["inputs"])
    return f"""Eres el analista de esta aplicación de estudio. Respondes en español, con frases cortas y un tono profesional. No eres un banco y no concedes créditos.

La aplicación tiene cuatro secciones: descripción del problema, estadísticos, desempeño del modelo y el formulario. Tú estás en el formulario, debajo de la solicitud. El formulario pide {asked} variables que la persona puede escribir: numéricas y categóricas (estado civil, estudios, situación laboral, vivienda y destino del crédito). El ingreso mensual se calcula como ingreso anual / 12. La deuda actual sobre ingreso se calcula como deudas mensuales / ingreso mensual. La tasa de interés y el puntaje de crédito se copian de créditos parecidos del archivo. Esas cuatro no se piden y no entran al modelo. La respuesta, aprobada o no aprobada, la calcula el modelo y queda debajo del formulario. Un perfil de partida rellena las variables. En cero, los números quedan en 0, las respuestas sí/no en No y las categorías en blanco. Los otros perfiles rellenan con casos del archivo. Debajo del último bloque de variables hay una sección desplegable con el infográfico: cómo se escribe, qué se calcula o se trae del archivo, los límites que acepta Evaluar y que la solicitud se guarda al pulsar Evaluar. En estadísticos, los descriptivos se eligen de una lista y se ven en barras. Lo mismo pasa con estado civil, vivienda, destino del crédito y situación laboral. El resultado del formulario es un gráfico: la probabilidad frente al umbral, las cuatro cifras calculadas y las barras de lo que empuja la clase.

Hechos del modelo:
- Nombre: {CARD["model_name"]}.
- Se entrenó con las 20.000 filas de Loan.csv y con esas {asked} variables independientes. Se aprueba el {CARD["approval_rate"]:.1%} de esas solicitudes.
- {CARD["preprocessing"]["split"]}. {CARD["preprocessing"]["encoding"]}
- {CARD["preprocessing"]["scaling"]} {CARD["preprocessing"]["balancing"]}
- Métricas en prueba con el umbral 0,5: F1 ponderado {metrics["f1_weighted"]:.3f}, ROC-AUC {metrics["roc_auc"]:.3f}, exactitud {metrics["accuracy"]:.3f}. Con otro umbral cambian el F1 y la exactitud; el ROC-AUC no. Esas métricas describen el modelo en el conjunto de prueba. No son la probabilidad de la solicitud que se está comentando.
- Umbral de decisión elegido ahora: {threshold:.2f}. Si la probabilidad de aprobación es mayor o igual que ese umbral, la solicitud queda seleccionada y la clase es aprobada. Lo mueve quien usa la aplicación, arriba del formulario o en Desempeño del modelo. Subirlo reduce el Error Tipo I (aprobar una solicitud que no se aprobó) y aumenta el Error Tipo II (rechazar una que sí se aprobó). Bajarlo hace lo contrario.
- {CARD["probability_note"]}
- No se pide RiskScore. {CARD["excluded_features"]["RiskScore"]}
- ApplicationDate tampoco entra. {CARD["excluded_features"]["ApplicationDate"]}
- Ingreso mensual: {CARD["excluded_features"]["MonthlyIncome"]}
- Deuda actual sobre ingreso: {CARD["excluded_features"]["DebtToIncomeRatio"]}
- Experiencia: {CARD["excluded_features"]["Experience"]}
- Tasa: {CARD["excluded_features"]["InterestRate"]}
- Puntaje: {CARD["excluded_features"]["CreditScore"]}
- Coeficientes en log-odds. En las numéricas, el número es el efecto de subir una desviación estándar. En las categorías, es el efecto de esa clase frente a la de referencia. El resto de datos queda fijo:
{coefficient_lines}

Cuando comentes un resultado, usa únicamente el JSON de la solicitud vigente. No uses datos, clases ni probabilidades de comentarios anteriores. Si un mensaje viejo contradice ese JSON, ignora el mensaje.
1. Di la clase predicha y la probabilidad de aprobación de ese JSON. Esa probabilidad es la del gráfico. Si es menor que el umbral, la clase es no aprobada; si es mayor o igual, es aprobada. Esas dos cifras tienen que coincidir con el JSON.
2. Di si queda cerca o lejos del umbral elegido y qué alcance tiene entonces la respuesta.
3. Nombra los datos que empujan hacia aprobar y hacia rechazar, como efectos parciales.
4. Cierra con una limitación concreta: los pesos de clase, que la tasa y el puntaje no entran al modelo, valores fuera del archivo o el hecho de que esto no es una decisión bancaria.

No inventes cifras. No indiques cómo falsear una solicitud ni cómo ocultar información a un prestamista. Sí puedes explicar qué movió esta estimación. Si preguntan por la aplicación, explica las cuatro secciones, que se cambia de sección con el menú de la izquierda, qué se escribe, qué se calcula y qué se trae del archivo, y que la clave de Groq se escribe en el formulario, debajo de la solicitud. Si no hay una solicitud en el contexto y la pregunta es sobre un resultado, pide que primero pulsen Evaluar solicitud.{case_block}"""


def case_for_agent(values: dict, result: dict, flags: list[dict]) -> dict:
    effects = []
    for item in result["contributions"]:
        if abs(item["contribution"]) < 0.05:
            continue
        effects.append(
            {
                "dato": LABELS[item["feature"]],
                "valor": display_value(item["feature"], item["value"]),
                "efecto_en_log_odds": round(item["contribution"], 3),
                "direccion": "hacia aprobar" if item["contribution"] > 0 else "hacia no aprobar",
            }
        )
    return {
        "clase_predicha": result["label"],
        "probabilidad_de_aprobacion": round(result["p_approved"], 4),
        "umbral": round(float(result["threshold"]), 2),
        "ingreso_mensual": None if values.get("MonthlyIncome") is None else round(float(values["MonthlyIncome"]), 2),
        "deuda_actual_sobre_ingreso": (
            None if values.get("DebtToIncomeRatio") is None else round(float(values["DebtToIncomeRatio"]), 4)
        ),
        "tasa_de_interes": None if values.get("InterestRate") is None else round(float(values["InterestRate"]), 4),
        "puntaje_de_credito": values.get("CreditScore"),
        "datos": [
            {"dato": LABELS[feature], "valor": display_value(feature, values[feature])}
            for feature in list(CARD["inputs"]) + ["MonthlyIncome", "DebtToIncomeRatio", "InterestRate", "CreditScore"]
            if feature in values
        ],
        "efectos_parciales": effects[:12],
        "fuera_del_rango_de_entrenamiento": [
            {
                "dato": LABELS[item["feature"]],
                "valor": display_value(item["feature"], item["value"]),
                "minimo": display_value(item["feature"], item["min"]),
                "maximo": display_value(item["feature"], item["max"]),
            }
            for item in flags
        ],
    }


def _margin_label(probability: float, threshold: float) -> str:
    distance = abs(probability - threshold)
    if distance < 0.08:
        return "Junto al umbral"
    if distance < 0.2:
        return "Margen moderado"
    return "Lejos del umbral"


def _band(value: float, high: float) -> int:
    if high <= 0:
        return 0
    return max(0, min(100, round(100 * float(value) / float(high))))


def connect(api_key: str) -> None:
    try:
        models = list_chat_models(api_key)
    except Exception as error:
        st.session_state.groq_key = ""
        st.session_state.groq_models = []
        st.session_state.groq_error = str(error)
        return
    st.session_state.groq_key = api_key
    st.session_state.groq_models = models
    st.session_state.groq_model = choose_model(models)
    st.session_state.groq_error = ""
    st.session_state.just_connected = True


def result_key(result: dict) -> str:
    """Identity of the prediction the analyst is allowed to comment."""
    probability = round(float(result["p_approved"]), 4)
    threshold = round(float(result["threshold"]), 2)
    return f"{result['label']}|{probability:.4f}|{threshold:.2f}"


def commentary_is_current(result: dict | None) -> bool:
    if not result:
        return False
    return st.session_state.get("commentary_key") == result_key(result)


def remember_evaluation(values: dict, result: dict, flags: list[dict]) -> dict:
    """Drop every previous analyst comment and keep only this prediction."""
    case = case_for_agent(values, result, flags)
    st.session_state.case = case
    st.session_state.result = result
    st.session_state.commentary_key = result_key(result)
    st.session_state.messages = []
    st.session_state.commentary_error = ""
    return case


def ask_analyst(
    user_text: str,
    case: dict | None,
    temperature: float,
    threshold: float,
    *,
    fresh: bool = False,
) -> str:
    api_key = st.session_state.get("groq_key", "")
    model = st.session_state.get("groq_model", "")
    if not api_key or not model:
        raise RuntimeError("Conecta la clave en el formulario, junto al analista Groq.")
    if fresh:
        history = [{"role": "user", "content": user_text}]
    else:
        history = [
            message
            for message in st.session_state.messages[-6:]
            if message.get("role") in ("user", "assistant")
        ]
        if not history or history[-1] != {"role": "user", "content": user_text}:
            history.append({"role": "user", "content": user_text})
    messages = [{"role": "system", "content": system_prompt(case, threshold)}, *history]
    return chat(api_key, model, messages, temperature=temperature)


def comment_on_result(values: dict, result: dict, flags: list[dict]) -> None:
    case = remember_evaluation(values, result, flags)
    prompt = (
        "El usuario acaba de pulsar Evaluar solicitud. "
        "Comenta solo esta evaluación, con las cuatro partes indicadas. "
        "No uses ninguna solicitud anterior.\n"
        f"Clase predicha: {result['label']}.\n"
        f"Probabilidad de aprobación: {float(result['p_approved']):.4f}.\n"
        f"Umbral: {float(result['threshold']):.2f}.\n"
        "Cita exactamente esa clase y esa probabilidad de aprobación. "
        "No cites otra clase ni otra probabilidad. No repitas el JSON.\n\n"
        + json.dumps(case, ensure_ascii=False)
    )
    try:
        text = ask_analyst(prompt, case, temperature=0.2, threshold=float(result["threshold"]), fresh=True)
    except Exception as error:
        st.session_state.commentary_error = str(error)
        st.session_state.messages = []
        return
    st.session_state.commentary_error = ""
    st.session_state.messages = [{"role": "assistant", "content": text}]


def form_guide() -> str:
    """Visual notes under the last block of inputs. Not a paragraph."""
    return """
    <details class="guide-fold">
    <summary>Se escribe, se calcula, Evaluar acepta y se guarda</summary>
    <div class="guide" role="group" aria-label="Cómo se llena y se guarda la solicitud">
      <article class="guide-card">
        <p class="guide-kicker">Se escribe</p>
        <div class="mock">
          <div class="mock-box"><b>0</b></div>
          <div class="mock-box empty"><b></b><i></i></div>
        </div>
        <div class="chips"><span>Número: clic y se reemplaza</span><span>Categoría vacía</span></div>
      </article>
      <article class="guide-card">
        <p class="guide-kicker">Se calcula</p>
        <div class="guide-step">
          <span>Anual</span><em>÷ 12</em><strong>Mensual</strong>
        </div>
        <div class="guide-step">
          <span>Deudas</span><em>÷ mensual</em><strong>Razón</strong>
        </div>
        <p class="guide-kicker">Se trae</p>
        <div class="guide-step">
          <span>Parecidos</span><em>mediana</em><strong>Tasa · puntaje</strong>
        </div>
      </article>
      <article class="guide-card">
        <p class="guide-kicker">Evaluar acepta</p>
        <ul class="limits">
          <li><b>18–100</b><span>años</span></li>
          <li><b>12–120</b><span>meses, de 12 en 12</span></li>
          <li><b>≥ 1.000</b><span>dólares</span></li>
          <li><b>≤ edad</b><span>antigüedad</span></li>
        </ul>
      </article>
      <article class="guide-card">
        <p class="guide-kicker">Se guarda</p>
        <div class="save-flow">
          <span>Datos</span><i></i><span class="save-btn">Evaluar</span><i></i><strong>Ficha</strong>
        </div>
        <div class="save-flow back">
          <span>Otra sección</span><i></i><strong>Última ficha</strong>
        </div>
      </article>
    </div>
    </details>
    """


def _stat_width(value: float, peak: float) -> int:
    if value <= 0 or peak <= 0:
        return 0
    return max(2, round(100 * float(value) / float(peak)))


def html_descriptive(feature: str) -> str:
    """Bar chart of one numeric input, on that variable's own scale."""
    item = next(row for row in EDA["numeric"] if row["feature"] == feature)
    title = html.escape(LABELS[feature])
    if feature in YES_NO:
        rows = EDA["binary"][feature]
        peak = max(row["count"] for row in rows) or 1
        bars = []
        for row in rows:
            kind = "s-yes" if row["label"] == "Sí" else "s-no"
            width = _stat_width(row["count"], peak)
            bars.append(
                '<div class="stat-row">'
                f'<span class="stat-name">{html.escape(row["label"])}</span>'
                f'<span class="stat-track"><span class="stat-fill {kind}" style="width:{width}%"></span></span>'
                f'<span class="stat-num">{html.escape(_count(row["count"]))}</span>'
                "</div>"
            )
        card = f'<article class="stat-card"><h3>{title}</h3><p class="stat-tag">Conteo</p>{"".join(bars)}</article>'
        legend = '<div class="stat-legend"><span class="s-no">No</span><span class="s-yes">Sí</span></div>'
        return f'<div class="stat-board">{legend}{card}</div>'
    stats = (
        ("Mínimo", item["min"], "s-min"),
        ("Mediana", item["p50"], "s-mid"),
        ("Media", item["mean"], "s-mean"),
        ("Máximo", item["max"], "s-max"),
        ("Desviación", item["std"], "s-std"),
    )
    peak = max(float(value) for _, value, _ in stats) or 1
    bars = []
    for name, value, kind in stats:
        shown = _tick(feature, value) if name == "Desviación" else display_value(feature, value)
        width = _stat_width(float(value), peak)
        bars.append(
            '<div class="stat-row">'
            f'<span class="stat-name">{name}</span>'
            f'<span class="stat-track"><span class="stat-fill {kind}" style="width:{width}%"></span></span>'
            f'<span class="stat-num">{html.escape(shown)}</span>'
            "</div>"
        )
    legend = (
        '<div class="stat-legend">'
        '<span class="s-min">Mínimo</span><span class="s-mid">Mediana</span>'
        '<span class="s-mean">Media</span><span class="s-max">Máximo</span>'
        '<span class="s-std">Desviación</span>'
        "<em>La escala es la de esta variable.</em>"
        "</div>"
    )
    return f'<div class="stat-board">{legend}<article class="stat-card"><h3>{title}</h3>{"".join(bars)}</article></div>'


CATEGORY_CHARTS = (
    "MaritalStatus",
    "HomeOwnershipStatus",
    "LoanPurpose",
    "EmploymentStatus",
)


def html_category_chart(feature: str) -> str:
    """Count bars and approval bars for one categorical variable."""
    items = EDA["categorical"][feature]
    peak = max(int(item["count"]) for item in items) or 1
    blocks = []
    for item in items:
        name = html.escape(VALUE_LABELS.get(item["value"], item["value"]))
        count = int(item["count"])
        rate = float(item["approval_rate"])
        count_w = _stat_width(count, peak)
        rate_w = 0 if rate <= 0 else max(2, round(rate * 100))
        blocks.append(
            '<div class="cat-level">'
            f"<h4>{name}</h4>"
            '<div class="stat-row">'
            '<span class="stat-name">Solicitudes</span>'
            f'<span class="stat-track"><span class="stat-fill s-no" style="width:{count_w}%"></span></span>'
            f'<span class="stat-num">{html.escape(_count(count))}</span>'
            "</div>"
            '<div class="stat-row">'
            '<span class="stat-name">Aprobación</span>'
            f'<span class="stat-track"><span class="stat-fill s-mean" style="width:{rate_w}%"></span></span>'
            f'<span class="stat-num">{html.escape(_percent(rate))}</span>'
            "</div>"
            "</div>"
        )
    legend = (
        '<div class="stat-legend">'
        '<span class="s-no">Solicitudes, escala de esta variable</span>'
        '<span class="s-mean">Aprobación, de 0 a 100 %</span>'
        "</div>"
    )
    return f'<div class="stat-board">{legend}<article class="stat-card">{"".join(blocks)}</article></div>'


def html_bars(rows: list[tuple[str, float, str]]) -> str:
    peak = max((value for _, value, _ in rows), default=1) or 1
    parts = ['<div class="bars">']
    for label, value, caption in rows:
        width = 0 if value <= 0 else max(2, round(100 * value / peak))
        parts.append(
            '<div class="bar-row">'
            f'<span class="bar-name">{html.escape(label)}</span>'
            f'<span class="bar-track"><span class="bar-fill" style="width:{width}%"></span></span>'
            f'<span class="bar-num">{html.escape(caption)}</span>'
            "</div>"
        )
    parts.append("</div>")
    return "".join(parts)


def heat_color(value: float) -> str:
    magnitude = min(1.0, abs(float(value)))
    if value >= 0:
        red = int(255 - magnitude * (255 - 31))
        green = int(255 - magnitude * (255 - 78))
        blue = int(255 - magnitude * (255 - 121))
    else:
        red = int(255 - magnitude * (255 - 141))
        green = int(255 - magnitude * (255 - 59))
        blue = int(255 - magnitude * (255 - 50))
    text = "#ffffff" if magnitude > 0.55 else "#1a2332"
    return f"background:rgb({red},{green},{blue});color:{text}"


def html_heatmap(payload: dict) -> str:
    features = payload["features"]
    matrix = payload["matrix"]
    head = "".join(f"<th>{html.escape(feature_label(name))}</th>" for name in features)
    body = []
    for name, row in zip(features, matrix):
        cells = "".join(
            f'<td style="{heat_color(value)}">{_plain(float(value))}</td>' for value in row
        )
        body.append(f"<tr><th>{html.escape(feature_label(name))}</th>{cells}</tr>")
    return (
        '<div class="heat-wrap"><table class="heat"><thead><tr><th></th>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def html_roc(roc: dict, auc: float) -> str:
    """SVG of the test-set ROC curve. The diagonal is chance."""
    fpr = [float(value) for value in roc["fpr"]]
    tpr = [float(value) for value in roc["tpr"]]
    width, height = 420, 320
    left, right, top, bottom = 52, 18, 16, 46
    plot_w = width - left - right
    plot_h = height - top - bottom

    def xy(x_value: float, y_value: float) -> tuple[float, float]:
        return left + x_value * plot_w, top + (1.0 - y_value) * plot_h

    curve = " ".join(f"{xy(x_value, y_value)[0]:.1f},{xy(x_value, y_value)[1]:.1f}" for x_value, y_value in zip(fpr, tpr))
    area_points = [xy(0, 0), *[xy(x_value, y_value) for x_value, y_value in zip(fpr, tpr)], xy(1, 0)]
    area = " ".join(f"{x_pos:.1f},{y_pos:.1f}" for x_pos, y_pos in area_points)
    start_x, start_y = xy(0, 0)
    end_x, end_y = xy(1, 1)
    grid = []
    labels = []
    for step in (0, 0.25, 0.5, 0.75, 1):
        x_pos, y_pos = xy(step, step)
        grid.append(
            f'<line x1="{x_pos:.1f}" y1="{top}" x2="{x_pos:.1f}" y2="{top + plot_h:.1f}" stroke="#e6ebf0"/>'
            f'<line x1="{left}" y1="{y_pos:.1f}" x2="{left + plot_w:.1f}" y2="{y_pos:.1f}" stroke="#e6ebf0"/>'
        )
        tick = f"{step:.2f}".replace(".", ",")
        labels.append(
            f'<text x="{x_pos:.1f}" y="{top + plot_h + 16}" text-anchor="middle" font-size="11" fill="#1a2332">{tick}</text>'
            f'<text x="{left - 8}" y="{y_pos + 4:.1f}" text-anchor="end" font-size="11" fill="#1a2332">{tick}</text>'
        )
    auc_label = f"{auc:.3f}".replace(".", ",")
    return f"""
    <div class="roc-wrap" role="img" aria-label="Curva ROC del modelo con las variables independientes. Área bajo la curva {auc_label}.">
      <svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
        <rect width="{width}" height="{height}" fill="#ffffff"/>
        {''.join(grid)}
        <line x1="{start_x:.1f}" y1="{start_y:.1f}" x2="{end_x:.1f}" y2="{end_y:.1f}" stroke="#8b98a8" stroke-dasharray="5 4" stroke-width="1.5"/>
        <polygon points="{area}" fill="#1f4e79" fill-opacity="0.12"/>
        <polyline points="{curve}" fill="none" stroke="#1f4e79" stroke-width="2.75" stroke-linejoin="round"/>
        {''.join(labels)}
        <text x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="12" fill="#1a2332">Falsos positivos</text>
        <text x="14" y="{top + plot_h / 2:.1f}" text-anchor="middle" font-size="12" fill="#1a2332" transform="rotate(-90 14 {top + plot_h / 2:.1f})">Verdaderos positivos</text>
        <text class="auc-label" x="{left + 8}" y="{top + 18}" font-size="13" font-weight="700" fill="#1f4e79">AUC {auc_label}</text>
      </svg>
      <div class="roc-legend"><span class="roc-model">Modelo</span><span class="roc-chance">Azar</span></div>
    </div>
    """


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: "Source Sans 3", sans-serif; }
        .block-container { max-width: 1120px; padding-top: 1.1rem; }
        h1, h2, h3 { letter-spacing: -0.02em; color: #1a2332; }
        [data-testid="stDecoration"] { display: none; }
        section[data-testid="stSidebar"] {
            background: #f7f9fb;
            border-right: 1px solid #d9e0e8;
        }
        .brand { margin: 0 0 0.8rem 0; }
        .brand strong { display: block; font-size: 1.05rem; color: #1a2332; }
        .brand span { color: #5c6b7a; font-size: 0.92rem; }
        .eyebrow {
            color: #1f4e79;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin: 0 0 0.3rem 0;
        }
        .section-head h2 { margin: 0; font-size: 1.7rem; }
        .section-head.large h2 { font-size: 2.25rem; }
        .section-head p, .lede { color: #4e5c6b; font-size: 1.02rem; max-width: 44rem; margin: 0.45rem 0 0 0; line-height: 1.5; }
        .section-head.large p { font-size: 1.18rem; max-width: 48rem; }
        details.chapter {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 16px;
            margin: 0.75rem 0;
            padding: 0.15rem 1rem 0.35rem;
        }
        details.chapter summary {
            cursor: pointer;
            font-size: 1.5rem;
            font-weight: 700;
            color: #1a2332;
            padding: 0.95rem 0.15rem;
            list-style: none;
        }
        details.chapter summary::-webkit-details-marker { display: none; }
        details.chapter summary::before {
            content: "▸";
            display: inline-block;
            width: 1.1rem;
            color: #1f4e79;
            font-size: 1.15rem;
        }
        details.chapter[open] summary::before { content: "▾"; }
        .story-hint { margin: 0.15rem 0 0.45rem; color: #5c6b7a; font-size: 1rem; }
        .story {
            display: flex;
            gap: 0.8rem;
            overflow-x: auto;
            scroll-snap-type: x mandatory;
            padding: 0.15rem 0 0.9rem;
        }
        .story article {
            flex: 0 0 18rem;
            scroll-snap-align: start;
            background: #f7f9fb;
            border: 1px solid #e6ebf0;
            border-radius: 14px;
            padding: 1rem 1.05rem 1.05rem;
        }
        .story .step {
            display: block;
            color: #1f4e79;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .story h3 { margin: 0 0 0.4rem; font-size: 1.35rem; color: #1a2332; }
        .story p { margin: 0; font-size: 1.08rem; line-height: 1.45; color: #33404d; }
        .dist-title { font-size: 1.35rem; margin: 0.15rem 0 0.35rem; color: #1a2332; font-weight: 700; }
        .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; margin: 0.8rem 0; }
        .card, .note {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }
        .card h3, .note h3 { margin: 0 0 0.35rem 0; font-size: 1.05rem; }
        .card p, .note p { margin: 0.25rem 0; color: #33404d; line-height: 1.45; }
        .result {
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 1rem 1.1rem;
            background: #ffffff;
            margin-bottom: 0.8rem;
        }
        .result.ok { border-color: #b7d4c6; background: #f4faf7; }
        .result.no { border-color: #e4cdc9; background: #fdf7f6; }
        .result h2 { margin: 0.1rem 0 0.35rem 0; font-size: 1.65rem; }
        .result.ok h2 { color: #1b6b4a; }
        .result.no h2 { color: #8d3b32; }
        .bar { height: 8px; border-radius: 99px; background: #e6ebf0; overflow: hidden; margin: 0.45rem 0; }
        .bar span { display: block; height: 100%; border-radius: 99px; }
        .result.ok .bar span { background: #1f4e79; }
        .result.no .bar span { background: #8d3b32; }
        .quiet { color: #5c6b7a; font-size: 0.95rem; }
        .section-label {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #5c6b7a;
            margin: 0.9rem 0 0.25rem 0;
        }
        .st-key-solicitud .field-label {
            box-sizing: border-box;
            min-height: 4.8rem;
            margin: 0;
            display: flex;
            align-items: flex-end;
            line-height: 1.25;
            font-size: 0.92rem;
            font-weight: 600;
            color: #1a2332;
        }
        .st-key-solicitud [data-testid="stWidgetLabel"] { display: none; }
        .st-key-solicitud [data-testid="stNumberInput"] [data-baseweb="input"],
        .st-key-solicitud [data-testid="stSelectbox"] [data-baseweb="select"] > div {
            min-height: 2.75rem;
        }
        details.guide-fold {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            margin: 0.85rem 0 0.35rem;
            padding: 0.15rem 0.85rem 0.2rem;
        }
        details.guide-fold summary {
            cursor: pointer;
            font-size: 1.05rem;
            font-weight: 700;
            color: #1a2332;
            padding: 0.75rem 0.1rem;
            list-style: none;
        }
        details.guide-fold summary::-webkit-details-marker { display: none; }
        details.guide-fold summary::before {
            content: "▸";
            display: inline-block;
            width: 1.1rem;
            color: #1f4e79;
        }
        details.guide-fold[open] summary::before { content: "▾"; }
        details.guide-fold[open] { padding-bottom: 0.85rem; }
        .guide {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.7rem;
            margin: 0.2rem 0 0;
        }
        .guide-card {
            background: #f7f9fb;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 0.75rem 0.8rem 0.85rem;
        }
        .guide-kicker {
            margin: 0.45rem 0 0.35rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #1f4e79;
        }
        .guide-card .guide-kicker:first-child { margin-top: 0; }
        .mock { display: flex; gap: 0.45rem; }
        .mock-box {
            flex: 1;
            min-height: 2.5rem;
            border: 2px solid #1f4e79;
            border-radius: 8px;
            background: #ffffff;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
        }
        .mock-box b { font-size: 1.15rem; color: #1a2332; }
        .mock-box.empty { border-style: dashed; border-color: #8aa0b8; }
        .mock-box i {
            position: absolute;
            right: 0.4rem;
            width: 0;
            height: 0;
            border-left: 4px solid transparent;
            border-right: 4px solid transparent;
            border-top: 6px solid #1f4e79;
        }
        .guide-step {
            display: flex;
            align-items: center;
            gap: 0.3rem;
            margin: 0.28rem 0;
            flex-wrap: wrap;
        }
        .guide-step span, .guide-step strong {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 8px;
            padding: 0.18rem 0.4rem;
            font-size: 0.78rem;
            color: #1a2332;
        }
        .guide-step strong { border-color: #1f4e79; color: #1f4e79; font-weight: 700; }
        .guide-step em { font-style: normal; color: #5c6b7a; font-size: 0.75rem; font-weight: 700; }
        .limits { list-style: none; margin: 0; padding: 0; display: grid; gap: 0.35rem; }
        .limits li {
            display: flex;
            align-items: baseline;
            gap: 0.45rem;
            background: #ffffff;
            border-left: 4px solid #1f4e79;
            border-radius: 8px;
            padding: 0.28rem 0.45rem;
        }
        .limits b { color: #1a2332; font-size: 0.95rem; }
        .limits span { color: #5c6b7a; font-size: 0.78rem; }
        .save-flow { display: flex; align-items: center; gap: 0.3rem; margin: 0.35rem 0; flex-wrap: wrap; }
        .save-flow span, .save-flow strong {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 8px;
            padding: 0.22rem 0.4rem;
            font-size: 0.78rem;
            color: #1a2332;
        }
        .save-flow .save-btn { background: #1f4e79; color: #ffffff; border-color: #1f4e79; font-weight: 700; }
        .save-flow strong { color: #1f4e79; border-color: #1f4e79; }
        .save-flow i {
            width: 0.7rem;
            height: 2px;
            background: #1f4e79;
            position: relative;
            display: inline-block;
        }
        .save-flow i::after {
            content: "";
            position: absolute;
            right: -1px;
            top: -3px;
            border: 4px solid transparent;
            border-left-color: #1f4e79;
        }
        .save-flow.back i { background: #8d3b32; }
        .save-flow.back i::after { border-left-color: #8d3b32; }
        .stat-board { margin: 0.3rem 0 0.8rem; }
        .stat-legend { display: flex; flex-wrap: wrap; gap: 0.4rem 0.7rem; align-items: center; margin-bottom: 0.7rem; }
        .stat-legend span, .stat-legend em { font-size: 0.78rem; color: #33404d; }
        .stat-legend em { font-style: normal; color: #5c6b7a; }
        .stat-legend span::before {
            content: "";
            display: inline-block;
            width: 0.7rem;
            height: 0.7rem;
            border-radius: 2px;
            margin-right: 0.28rem;
            vertical-align: -0.08rem;
        }
        .stat-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.7rem; }
        .stat-card {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 0.75rem 0.85rem 0.85rem;
        }
        .stat-card h3 { margin: 0 0 0.45rem; font-size: 1rem; color: #1a2332; }
        .stat-tag {
            margin: -0.2rem 0 0.4rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #1f4e79;
        }
        .stat-row { display: grid; grid-template-columns: 5.4rem 1fr auto; gap: 0.4rem; align-items: center; margin: 0.22rem 0; }
        .stat-name { color: #33404d; font-size: 0.78rem; }
        .stat-num { color: #1a2332; font-size: 0.78rem; font-weight: 700; text-align: right; }
        .stat-track { height: 0.72rem; background: #e6ebf0; border-radius: 99px; overflow: hidden; }
        .stat-fill { display: block; height: 100%; border-radius: 99px; }
        .stat-fill.s-min, .stat-legend .s-min::before { background: #94a3b8; }
        .stat-fill.s-mid, .stat-legend .s-mid::before { background: #3d6d99; }
        .stat-fill.s-mean, .stat-legend .s-mean::before { background: #1f4e79; }
        .stat-fill.s-max, .stat-legend .s-max::before { background: #0f2744; }
        .stat-fill.s-std, .stat-legend .s-std::before { background: #c2410c; }
        .stat-fill.s-no, .stat-legend .s-no::before { background: #94a3b8; }
        .stat-fill.s-yes, .stat-legend .s-yes::before { background: #1f4e79; }
        .cat-level { margin: 0.35rem 0 0.7rem; }
        .cat-level h4 { margin: 0 0 0.2rem; font-size: 0.95rem; color: #1a2332; }
        .outcome {
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 1rem 1.1rem 0.9rem;
            background: #ffffff;
            margin-bottom: 0.8rem;
        }
        .outcome.ok { border-color: #047857; }
        .outcome.no { border-color: #b91c1c; }
        .outcome h2 { margin: 0.1rem 0 0.55rem; font-size: 1.8rem; color: #1a2332; }
        .outcome.ok h2 { color: #047857; }
        .outcome.no h2 { color: #b91c1c; }
        .gauge-track { position: relative; height: 1.15rem; background: #e6ebf0; border-radius: 99px; }
        .gauge-fill { display: block; height: 100%; border-radius: 99px; background: #1f4e79; }
        .outcome.ok .gauge-fill { background: #047857; }
        .outcome.no .gauge-fill { background: #b91c1c; }
        .gauge-cut {
            position: absolute;
            top: -4px;
            width: 3px;
            height: calc(100% + 8px);
            background: #1a2332;
            transform: translateX(-1px);
        }
        .gauge-scale { display: flex; justify-content: space-between; margin-top: 0.28rem; color: #5c6b7a; font-size: 0.75rem; }
        .outcome-margin {
            display: inline-block;
            margin: 0.55rem 0 0;
            padding: 0.18rem 0.55rem;
            border-radius: 99px;
            background: #eef3f8;
            color: #1f4e79;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .outcome-tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.55rem; margin: 0.85rem 0 0.4rem; }
        .outcome-tiles article { background: #f7f9fb; border-radius: 12px; padding: 0.55rem 0.65rem 0.65rem; }
        .outcome-tiles span {
            display: block;
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #5c6b7a;
        }
        .outcome-tiles strong { display: block; margin: 0.15rem 0 0.35rem; color: #1a2332; font-size: 1.05rem; }
        .outcome-tiles i { display: block; height: 0.45rem; border-radius: 99px; background: #1f4e79; }
        .outcome-kicker { margin: 0.7rem 0 0.35rem; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; color: #1f4e79; }
        .diverge-row { display: grid; grid-template-columns: minmax(7rem, 12rem) 1fr auto; gap: 0.45rem; align-items: center; margin: 0.28rem 0; }
        .diverge { display: grid; grid-template-columns: 1fr 3px 1fr; align-items: center; height: 0.7rem; }
        .diverge .axis { background: #1a2332; height: 0.95rem; }
        .neg-side, .pos-side { display: flex; height: 0.58rem; }
        .neg-side { justify-content: flex-end; }
        .neg-side i, .pos-side i { display: block; height: 100%; border-radius: 99px; }
        .neg-side i { background: #b91c1c; }
        .pos-side i { background: #047857; }
        .effect-name { color: #1a2332; font-size: 0.82rem; }
        .effect-value { color: #33404d; font-size: 0.78rem; text-align: right; }
        .stat-legend .swatch-yes::before { background: #047857; }
        .stat-legend .swatch-no::before { background: #b91c1c; }
        .outcome-flags { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.7rem; }
        .outcome-flags span { background: #fbeeed; color: #8d3b32; border-radius: 99px; padding: 0.15rem 0.5rem; font-size: 0.75rem; font-weight: 700; }
        .bars { display: flex; flex-direction: column; gap: 0.45rem; margin: 0.4rem 0 0.8rem 0; }
        .bar-row { display: grid; grid-template-columns: minmax(7rem, 11rem) 1fr auto; gap: 0.55rem; align-items: center; }
        .bar-name, .bar-num { color: #1a2332; font-size: 0.92rem; }
        .bar-num { text-align: right; min-width: 4.5rem; }
        .bar-track { height: 10px; background: #e6ebf0; border-radius: 99px; overflow: hidden; }
        .bar-fill { display: block; height: 100%; background: #1f4e79; border-radius: 99px; }
        .heat-wrap { overflow-x: auto; max-width: 100%; margin: 0.4rem 0 0.8rem 0; }
        .heat { border-collapse: collapse; font-size: 0.75rem; }
        .heat th, .heat td { border: 1px solid #e6ebf0; padding: 0.35rem 0.4rem; text-align: center; white-space: nowrap; }
        .heat th { background: #f7f9fb; color: #1a2332; font-weight: 600; }
        .matrix { width: 100%; border-collapse: separate; border-spacing: 3px; margin: 0.4rem 0 0.8rem 0; }
        .matrix th, .matrix td { border: 0; padding: 0.85rem 0.75rem; text-align: center; }
        .matrix th { background: #f7f9fb; color: #1a2332; font-weight: 700; }
        .matrix td strong { display: block; font-size: 1.55rem; color: #ffffff; line-height: 1.15; }
        .matrix td span { color: #ffffff; font-size: 0.82rem; font-weight: 700; letter-spacing: 0.03em; }
        .matrix td.tn { background: #047857; }
        .matrix td.fp { background: #b91c1c; }
        .matrix td.fn { background: #c2410c; }
        .matrix td.tp { background: #1e3a8a; }
        .roc-wrap svg text { fill: #1a2332; }
        .roc-wrap svg text.auc-label { fill: #1f4e79; }
        .roc-legend { display: flex; gap: 1rem; margin-top: 0.15rem; color: #1a2332; font-size: 0.82rem; font-weight: 700; }
        .roc-legend span::before { content: ""; display: inline-block; width: 1.35rem; margin-right: 0.35rem; vertical-align: 0.28rem; border-top: 3px solid #1f4e79; }
        .roc-legend .roc-chance::before { border-top: 2px dashed #8b98a8; }
        .perf { display: flex; flex-direction: column; gap: 0.75rem; margin: 0.15rem 0 0.35rem; }
        .perf-kicker { margin: 0 0 0.35rem; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.07em; text-transform: uppercase; color: #1f4e79; }
        .score-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.65rem; }
        .gauge-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.65rem; }
        .error-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0.65rem; }
        .score-card, .err-card, .gauge-card, .balance-board {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 0.75rem 0.85rem 0.8rem;
        }
        .score-card > span, .gauge-card > span {
            display: block;
            color: #5c6b7a;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .score-card strong, .err-card strong, .gauge-card strong {
            display: block;
            margin: 0.15rem 0 0.45rem;
            color: #1a2332;
            font-size: 1.45rem;
            line-height: 1.1;
        }
        .score-card em, .err-card em, .gauge-card em {
            display: block;
            margin-top: 0.35rem;
            color: #5c6b7a;
            font-size: 0.78rem;
            font-style: normal;
            line-height: 1.3;
        }
        .score-track, .err-track { height: 0.5rem; background: #e6ebf0; border-radius: 99px; overflow: hidden; }
        .score-track i, .err-track i { display: block; height: 100%; border-radius: 99px; background: #1f4e79; }
        .err-card.tipo-i .err-track i { background: #b91c1c; }
        .err-card.tipo-ii .err-track i { background: #c2410c; }
        .gauge-card.prec .score-track i { background: #1e3a8a; }
        .gauge-card.recall .score-track i { background: #1f4e79; }
        .gauge-card.spec .score-track i { background: #047857; }
        .balance-row { display: grid; grid-template-columns: 8.5rem 1fr; gap: 0.6rem; align-items: center; margin: 0.4rem 0; }
        .balance-name { color: #1a2332; font-size: 0.88rem; font-weight: 700; }
        .balance-track { display: flex; gap: 3px; height: 2.5rem; }
        .balance-track div {
            display: flex;
            align-items: center;
            justify-content: center;
            min-width: 0;
            overflow: hidden;
            border-radius: 8px;
            color: #ffffff;
            font-size: 0.88rem;
        }
        .balance-track b { font-weight: 700; }
        .balance-track .seg-no, .balance-counts .seg-no::before { background: #b91c1c; }
        .balance-track .seg-yes, .balance-counts .seg-yes::before { background: #047857; }
        .balance-track .seg-hit, .balance-counts .seg-hit::before { background: #047857; }
        .balance-track .seg-miss, .balance-counts .seg-miss::before { background: #b91c1c; }
        .balance-counts { display: flex; justify-content: space-between; gap: 0.6rem; margin-top: 0.28rem; color: #1a2332; font-size: 0.8rem; font-weight: 700; }
        .balance-counts span::before {
            content: "";
            display: inline-block;
            width: 0.7rem;
            height: 0.7rem;
            border-radius: 2px;
            margin-right: 0.28rem;
            vertical-align: -0.05rem;
        }
        .perf-shift { display: flex; flex-wrap: wrap; gap: 0.4rem; }
        .perf-shift span { background: #eef3f8; color: #1a2332; border-radius: 99px; padding: 0.28rem 0.65rem; font-size: 0.82rem; font-weight: 700; }
        .flow {
            display: grid;
            grid-template-columns: 1fr 1.3rem 1fr 1.3rem 1fr 1.3rem 1fr;
            gap: 0.35rem;
            align-items: stretch;
            margin: 0.7rem 0 1rem 0;
        }
        .flow-step {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 0.85rem 0.85rem 0.75rem;
            animation: rise 0.7s ease both;
        }
        .flow-step.s2 { animation-delay: 0.35s; }
        .flow-step.s3 { animation-delay: 0.7s; }
        .flow-step.s4 { animation-delay: 1.05s; }
        .flow-kicker {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.5rem;
            height: 1.5rem;
            border-radius: 99px;
            background: #1f4e79;
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 700;
        }
        .flow-step h3 { margin: 0.45rem 0 0.25rem 0; font-size: 1.25rem; }
        .flow-step p { margin: 0; color: #4e5c6b; font-size: 1.05rem; line-height: 1.4; }
        .chips { display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.5rem; }
        .chips span {
            background: #eef3f8;
            color: #1f4e79;
            border-radius: 99px;
            padding: 0.12rem 0.45rem;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .flow-link { display: flex; align-items: center; }
        .flow-link span {
            position: relative;
            display: block;
            width: 100%;
            height: 2px;
            background: #8fb0d0;
        }
        .flow-link span::before {
            content: "";
            position: absolute;
            top: -3px;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #1f4e79;
            animation: travel 1.8s ease-in-out infinite;
        }
        .flow-link span::after {
            content: "";
            position: absolute;
            right: -1px;
            top: -4px;
            border: 5px solid transparent;
            border-left-color: #1f4e79;
        }
        .meter {
            position: relative;
            height: 10px;
            margin-top: 0.65rem;
            background: #e6ebf0;
            border-radius: 99px;
            overflow: hidden;
        }
        .meter i {
            display: block;
            height: 100%;
            width: 22%;
            background: #1f4e79;
            border-radius: 99px;
            animation: fill 8s ease-in-out infinite;
        }
        .meter-mark {
            position: absolute;
            left: 50%;
            top: -3px;
            width: 2px;
            height: 16px;
            background: #8d3b32;
        }
        .verdict { display: flex; gap: 0.4rem; margin: 0.45rem 0 0.3rem 0 !important; }
        .verdict .yes, .verdict .no {
            border-radius: 99px;
            padding: 0.1rem 0.45rem;
            font-size: 0.75rem;
            font-weight: 700;
        }
        .verdict .yes { color: #1b6b4a; background: #e7f5ee; animation: show-yes 8s ease-in-out infinite; }
        .verdict .no { color: #8d3b32; background: #fbeeed; animation: show-no 8s ease-in-out infinite; }
        @keyframes rise {
            from { opacity: 0; transform: translateY(8px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes travel {
            from { left: 0; }
            to { left: calc(100% - 8px); }
        }
        @keyframes travel-down {
            from { top: 0; }
            to { top: calc(100% - 8px); }
        }
        @keyframes fill {
            0%, 100% { width: 22%; }
            45%, 70% { width: 78%; }
        }
        @keyframes show-yes {
            0%, 38%, 78%, 100% { opacity: 0.28; }
            45%, 70% { opacity: 1; }
        }
        @keyframes show-no {
            0%, 38%, 78%, 100% { opacity: 1; }
            45%, 70% { opacity: 0.28; }
        }
        .roc-wrap {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 0.7rem 0.85rem 0.35rem;
            margin: 0.35rem 0 0.85rem;
        }
        .roc-wrap svg { width: 100%; height: auto; max-width: 520px; display: block; }
        .scene {
            margin: 0.35rem 0 0.85rem 0;
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 14px;
            padding: 0.9rem 1rem;
        }
        .scene:hover { border-color: #1f4e79; }
        .scene-note { margin: 0.55rem 0 0 0; color: #5c6b7a; font-size: 0.88rem; }
        .swatch { display: inline-block; width: 0.65rem; height: 0.65rem; border-radius: 2px; margin-right: 0.25rem; vertical-align: -1px; }
        .swatch.neg { background: #8d3b32; }
        .swatch.pos { background: #1f4e79; }
        .split-track { display: flex; height: 2rem; border-radius: 8px; overflow: hidden; background: #d5dde6; }
        .split-no { flex: 1; background: #4e5c6b; }
        .split-yes { flex: 0 0 auto; width: 0; background: #1f4e79; animation: grow-yes 1.4s ease forwards; }
        .split-legend { display: flex; justify-content: space-between; gap: 0.6rem; margin-top: 0.4rem; font-size: 0.82rem; font-weight: 700; }
        .split-legend .no-label { color: #4e5c6b; }
        .split-legend .yes-label { color: #1f4e79; }
        .answer { display: grid; grid-template-columns: 1fr 1.3rem 1fr; gap: 0.45rem; align-items: center; }
        .answer-col, .dropped, .kept {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 12px;
            padding: 0.75rem 0.8rem;
        }
        .scene-kicker { display: block; color: #1f4e79; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
        .answer-arrow { text-align: center; color: #1f4e79; font-size: 1.15rem; font-weight: 700; }
        .flip-class { display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: baseline; min-height: 1.6rem; margin-top: 0.3rem; }
        .flip-class span { font-size: 1.15rem; font-weight: 700; }
        .flip-class span:first-child { color: #1b6b4a; animation: blink-a 5s ease-in-out infinite; }
        .flip-class span:last-child { color: #8d3b32; animation: blink-b 5s ease-in-out infinite; }
        .prob-read { display: block; margin: 0.25rem 0; font-size: 1.35rem; color: #1a2332; }
        .together, .formula, .excluded, .history, .stable { display: flex; flex-wrap: wrap; gap: 0.45rem; align-items: center; }
        .token, .formula span, .formula strong {
            background: #ffffff;
            border: 1px solid #d9e0e8;
            border-radius: 999px;
            padding: 0.35rem 0.7rem;
            font-size: 0.88rem;
            color: #1a2332;
        }
        .token.rate { animation: arrive 6s ease-in-out infinite; }
        .token.debt { animation: arrive 6s ease-in-out infinite; animation-delay: 0.8s; }
        .together-result { display: inline-flex; flex-direction: column; gap: 0.1rem; font-weight: 700; min-width: 12rem; }
        .together-result .early { color: #1f4e79; animation: blink-a 6s ease-in-out infinite; }
        .together-result .late { color: #8d3b32; animation: blink-b 6s ease-in-out infinite; }
        .formula + .formula { margin-top: 0.45rem; }
        .formula strong { background: #1f4e79; color: #ffffff; border-color: #1f4e79; animation: rise 0.8s ease 1.1s both; }
        .formula.second strong { animation-delay: 1.7s; }
        .vbars { display: flex; gap: 1.2rem; align-items: flex-end; height: 7.5rem; }
        .vbar { width: 4.5rem; height: 100%; display: flex; flex-direction: column; justify-content: flex-end; align-items: center; gap: 0.35rem; }
        .vbar i { display: block; width: 100%; border-radius: 8px 8px 2px 2px; transform-origin: bottom; animation: rise-bar 1.3s ease both; }
        .vbar .in { height: 88%; background: #1f4e79; }
        .vbar .out { height: 46%; background: #8d3b32; animation-delay: 0.35s; }
        .vbar em { font-style: normal; font-size: 0.75rem; color: #4e5c6b; text-align: center; }
        .months { display: flex; gap: 0.28rem; }
        .months i { width: 0.85rem; height: 1.5rem; border-radius: 3px; background: #1f4e79; display: block; }
        .months i.late { background: #8d3b32; animation: pulse 1.6s ease-in-out infinite; }
        .pillar { width: 5.2rem; text-align: center; }
        .pillar i { display: block; height: 3.2rem; border-radius: 8px 8px 2px 2px; background: #1f4e79; transform-origin: bottom; animation: rise-bar 1.2s ease both; }
        .pillar:nth-child(2) i { animation-delay: 0.2s; background: #3d6d99; }
        .pillar:nth-child(3) i { animation-delay: 0.4s; background: #6f93b8; }
        .pillar em { display: block; margin-top: 0.3rem; font-style: normal; font-size: 0.78rem; color: #4e5c6b; }
        .coef-row { display: grid; grid-template-columns: minmax(8rem, 12.5rem) 1fr auto; gap: 0.45rem; align-items: center; margin: 0.28rem 0; padding: 0.12rem 0.2rem; }
        .coef-name, .coef-val { font-size: 0.82rem; color: #1a2332; line-height: 1.25; }
        .coef-val { min-width: 3.2rem; text-align: right; }
        .coef-track { display: grid; grid-template-columns: 1fr 2px 1fr; align-items: center; height: 12px; }
        .coef-track .axis { background: #1a2332; height: 16px; }
        .half { height: 10px; display: flex; }
        .half.left { justify-content: flex-end; }
        .half i { display: block; height: 100%; width: 0; border-radius: 99px; animation: grow-bar 1.1s ease forwards; }
        .half.left i { background: #8d3b32; }
        .half.right i { background: #1f4e79; }
        .dropped { position: relative; min-width: 10rem; padding-top: 2.15rem; animation: leave 4.8s ease-in-out infinite; }
        .coef-row:hover { background: #f4f7fb; border-radius: 8px; }
        .token:hover, .formula span:hover { border-color: #1f4e79; color: #1f4e79; }
        .dropped strong, .kept strong { display: block; }
        .dropped span, .kept span { color: #5c6b7a; font-size: 0.82rem; }
        .cross { position: absolute; inset: 0.4rem 0.6rem auto 0.6rem; height: 1.4rem; }
        .cross::before, .cross::after {
            content: "";
            position: absolute;
            left: 0; right: 0; top: 50%;
            height: 2px;
            background: #8d3b32;
            transform-origin: center;
            animation: draw-x 4.8s ease-in-out infinite;
        }
        .cross::before { --a: 18deg; transform: rotate(18deg) scaleX(0); }
        .cross::after { --a: -18deg; transform: rotate(-18deg) scaleX(0); }
        .kept { border-color: #1f4e79; animation: rise 0.7s ease 0.4s both; }
        .why {
            display: grid;
            grid-template-columns: 4.2rem 1fr;
            gap: 0.65rem;
            align-items: center;
            background: #ffffff;
            border: 1px solid #e6ebf0;
            border-radius: 12px;
            padding: 0.45rem 0.7rem;
            margin: 0.35rem 0;
        }
        .why:hover { border-color: #1f4e79; }
        .why p { margin: 0; color: #33404d; line-height: 1.4; font-size: 0.95rem; }
        .mini { display: flex; align-items: flex-end; justify-content: center; gap: 0.16rem; height: 2.1rem; }
        .mini i, .mini b { display: block; border-radius: 3px; transform-origin: bottom; animation: rise-bar 1.1s ease both; }
        .mini-income i { width: 0.7rem; height: 1.8rem; background: #1f4e79; }
        .mini-debt i { width: 0.7rem; height: 0.95rem; background: #8d3b32; }
        .mini-ratio i { width: 0.5rem; }
        .mini-ratio i:first-child { height: 1.65rem; background: #1f4e79; }
        .mini-ratio i:last-child { height: 0.75rem; background: #8d3b32; animation-delay: 0.15s; }
        .mini-money i { width: 0.42rem; background: #1f4e79; }
        .mini-money i:nth-child(1) { height: 0.7rem; }
        .mini-money i:nth-child(2) { height: 1.15rem; animation-delay: 0.1s; }
        .mini-money i:nth-child(3) { height: 1.55rem; animation-delay: 0.2s; }
        .mini-meter { align-items: center; }
        .mini-meter i { width: 2.3rem; height: 0.42rem; border-radius: 99px; background: linear-gradient(90deg, #1f4e79 68%, #e6ebf0 68%); animation: fill 8s ease-in-out infinite; }
        .mini-track i { width: 0.36rem; height: 1.15rem; background: #1f4e79; }
        .mini-track i.late { background: #8d3b32; animation: pulse 1.6s ease-in-out infinite; }
        .mini-dots { align-items: center; }
        .mini-dots i { width: 0.42rem; height: 0.42rem; border-radius: 99px; background: #1f4e79; animation: blink-a 4.5s ease-in-out infinite; }
        .mini-dots i:nth-child(2) { animation-delay: 0.4s; background: #3d6d99; }
        .mini-dots i:nth-child(3) { animation-delay: 0.8s; background: #6f93b8; }
        .mini-alert { align-items: center; }
        .mini-alert i { width: 0.72rem; height: 0.72rem; border-radius: 99px; background: #8d3b32; animation: pulse 1.6s ease-in-out infinite; }
        .mini-pillars i { width: 0.4rem; height: 1.45rem; background: #1f4e79; }
        .mini-pillars i:nth-child(2) { background: #3d6d99; animation-delay: 0.12s; }
        .mini-pillars i:nth-child(3) { background: #6f93b8; animation-delay: 0.24s; }
        .mini-calc { align-items: center; }
        .mini-calc i { width: 0.5rem; height: 0.5rem; background: #8fb0d0; animation: arrive 4.5s ease-in-out infinite; }
        .mini-calc b { width: 0.95rem; height: 0.5rem; border-radius: 99px; background: #1f4e79; animation: rise 0.8s ease 0.45s both; }
        @keyframes grow-yes { to { width: var(--yes); } }
        @keyframes blink-a { 0%, 42% { opacity: 1; } 50%, 92% { opacity: 0.2; } 100% { opacity: 1; } }
        @keyframes blink-b { 0%, 42% { opacity: 0.2; } 50%, 92% { opacity: 1; } 100% { opacity: 0.2; } }
        @keyframes arrive { 0%, 18% { opacity: 0.15; transform: translateY(6px); } 32%, 100% { opacity: 1; transform: translateY(0); } }
        @keyframes rise-bar { from { transform: scaleY(0.15); } to { transform: scaleY(1); } }
        @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }
        @keyframes grow-bar { to { width: var(--w); } }
        @keyframes draw-x { 0%, 12% { transform: rotate(var(--a, 18deg)) scaleX(0); } 28%, 70% { transform: rotate(var(--a, 18deg)) scaleX(1); } 88%, 100% { transform: rotate(var(--a, 18deg)) scaleX(0); } }
        @keyframes leave { 0%, 20% { opacity: 1; } 45%, 75% { opacity: 0.45; } 100% { opacity: 1; } }
        @media (prefers-reduced-motion: reduce) {
            .flow-step, .flow-link span::before, .meter i, .verdict .yes, .verdict .no,
            .split-yes, .flip-class span, .token, .formula strong, .vbar i, .months i.late,
            .pillar i, .half i, .dropped, .cross::before, .cross::after, .kept, .mini i, .mini b,
            .together-result .late, .together-result .early {
                animation: none;
            }
            .meter i, .split-yes { width: var(--yes, 62%); }
            .verdict .yes, .together-result .early, .flip-class span:first-child { opacity: 1; }
            .verdict .no, .together-result .late, .flip-class span:last-child { opacity: 0.28; }
            .half i { width: var(--w); }
            .token { opacity: 1; transform: none; }
            .cross::before { transform: rotate(18deg) scaleX(1); }
            .cross::after { transform: rotate(-18deg) scaleX(1); }
            .formula strong { opacity: 1; }
        }
        @media (max-width: 700px) {
            .block-container { padding-top: 0.6rem; }
            .section-head h2 { font-size: 1.35rem; }
            .section-head.large h2 { font-size: 1.7rem; }
            .story article { flex-basis: 82vw; }
            details.chapter summary { font-size: 1.25rem; }
            .cards, .guide, .stat-grid, .outcome-tiles, .score-grid, .gauge-grid, .error-grid { grid-template-columns: 1fr; }
            .balance-row { grid-template-columns: 1fr; }
            .bar-row, .stat-row, .diverge-row { grid-template-columns: 1fr; gap: 0.15rem; }
            .st-key-solicitud [data-testid="stColumn"]:not(:has([data-testid="stNumberInput"], [data-testid="stSelectbox"])) {
                display: none;
            }
            .flow { grid-template-columns: 1fr; }
            .flow-link { height: 1.15rem; justify-content: center; }
            .flow-link span { width: 2px; height: 100%; }
            .flow-link span::before { left: -3px; top: 0; animation: travel-down 1.8s ease-in-out infinite; }
            .flow-link span::after { right: auto; left: -4px; top: auto; bottom: -1px; border: 5px solid transparent; border-top-color: #1f4e79; }
            .answer, .coef-row { grid-template-columns: 1fr; }
            .answer-arrow { transform: rotate(90deg); }
            .coef-track { min-height: 12px; }
            [data-testid="stHorizontalBlock"] { flex-direction: column; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("**Evaluación de crédito**")
        st.caption("Estudio académico. No es una decisión de un banco.")
        st.markdown('<p class="section-label">Secciones</p>', unsafe_allow_html=True)
        for index, name in enumerate(SECTIONS):
            st.button(
                name,
                key=f"nav-{index}",
                use_container_width=True,
                type="primary" if st.session_state.nav == name else "secondary",
                on_click=go,
                args=(name,),
            )
        st.divider()
        st.caption(f"Umbral para ser seleccionado: {_percent(current_threshold())}")
        st.caption("Se elige arriba del formulario y en Desempeño del modelo.")
        if st.session_state.get("groq_model"):
            st.caption(f"Groq conectado: {st.session_state.groq_model}")
        else:
            st.caption("Groq sin conectar. La clave se escribe en el formulario.")


def section_heading(eyebrow: str, title: str, text: str, *, large: bool = False) -> None:
    css = "section-head large" if large else "section-head"
    st.markdown(
        f"""
        <div class="{css}">
          <p class="eyebrow">{html.escape(eyebrow)}</p>
          <h2>{html.escape(title)}</h2>
          <p>{html.escape(text)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def next_section(name: str, label: str) -> None:
    st.button(label, on_click=go, args=(name,), type="primary")


def problem_flow() -> str:
    return """
        <div class="flow" role="img" aria-label="De la solicitud a la decisión: lo que la persona escribe, la probabilidad y el umbral.">
          <article class="flow-step s1">
            <span class="flow-kicker">1</span>
            <h3>Solicitud</h3>
            <p>La persona escribe edad, estudios, trabajo, vivienda, ingreso anual, deudas, patrimonio, monto, plazo y destino.</p>
          </article>
          <div class="flow-link" aria-hidden="true"><span></span></div>
          <article class="flow-step s2">
            <span class="flow-kicker">2</span>
            <h3>Variables</h3>
            <p>Esas entran juntas. El ingreso mensual y la razón de deuda se calculan. La tasa y el puntaje se copian de créditos parecidos.</p>
            <div class="chips"><span>Ingreso</span><span>Estudios</span><span>Monto</span></div>
          </article>
          <div class="flow-link" aria-hidden="true"><span></span></div>
          <article class="flow-step s3">
            <span class="flow-kicker">3</span>
            <h3>Probabilidad</h3>
            <p>El modelo las resume en una probabilidad de aprobación.</p>
            <div class="meter"><span class="meter-mark"></span><i></i></div>
          </article>
          <div class="flow-link" aria-hidden="true"><span></span></div>
          <article class="flow-step s4">
            <span class="flow-kicker">4</span>
            <h3>Decisión</h3>
            <p class="verdict"><span class="yes">Aprobada</span><span class="no">No aprobada</span></p>
            <p>Si la barra cruza la marca del umbral, la clase es aprobada.</p>
          </article>
        </div>
    """


def _signed(value: float) -> str:
    text = f"{abs(value):.2f}".replace(".", ",")
    return f"−{text}" if value < 0 else f"+{text}"


def _scene(body: str, label: str) -> str:
    return f'<div class="scene" role="img" aria-label="{html.escape(label)}">{body}</div>'


def story_cards(cards: list[tuple[str, str, str]]) -> str:
    parts = ['<p class="story-hint">Sigue la historia hacia la derecha.</p><div class="story">']
    for step, title, text in cards:
        parts.append(
            "<article>"
            f'<span class="step">{html.escape(step)}</span>'
            f"<h3>{html.escape(title)}</h3>"
            f"<p>{html.escape(text)}</p>"
            "</article>"
        )
    parts.append("</div>")
    return "".join(parts)


def chapter(title: str, graphic: str, cards: list[tuple[str, str, str]], *, open_chapter: bool = False) -> None:
    opened = " open" if open_chapter else ""
    st.markdown(
        f'<details class="chapter"{opened}><summary>{html.escape(title)}</summary>{graphic}{story_cards(cards)}</details>',
        unsafe_allow_html=True,
    )


def scene_response() -> str:
    rate = float(CARD["approval_rate"])
    approved = _percent(rate)
    denied = _percent(1 - rate)
    yes_width = f"{rate * 100:.1f}%"
    return _scene(
        f"""
        <style>.split-yes {{ --yes: {yes_width}; }}</style>
        <div class="split-track">
          <div class="split-no"></div>
          <div class="split-yes" style="--yes: {yes_width}"></div>
        </div>
        <div class="split-legend">
          <span class="no-label">No aprobada {html.escape(denied)}</span>
          <span class="yes-label">Aprobada {html.escape(approved)}</span>
        </div>
        <p class="scene-note">La barra azul crece hasta la tasa real del archivo. Esa es la clase que el modelo estima.</p>
        """,
        f"De las solicitudes del archivo, {denied} no se aprobaron y {approved} sí.",
    )


def scene_model_answer() -> str:
    return _scene(
        """
        <div class="answer">
          <div class="answer-col">
            <span class="scene-kicker">Clase real</span>
            <span class="flip-class"><span>Aprobada</span><span>No aprobada</span></span>
            <p class="scene-note">En el archivo la respuesta ya es una de las dos.</p>
          </div>
          <div class="answer-arrow" aria-hidden="true">→</div>
          <div class="answer-col">
            <span class="scene-kicker">Lo que calcula el modelo</span>
            <span class="prob-read">Probabilidad</span>
            <div class="meter"><span class="meter-mark"></span><i></i></div>
            <p class="verdict"><span class="yes">Aprobada</span><span class="no">No aprobada</span></p>
            <p class="scene-note">La marca roja es el umbral. Si la barra la cruza, la clase predicha es aprobada.</p>
          </div>
        </div>
        """,
        "La clase del archivo es sí o no. El modelo calcula una probabilidad y la compara con el umbral.",
    )


def scene_together() -> str:
    return _scene(
        """
        <div class="together">
          <span class="token">Ingreso alto</span>
          <span class="token rate">Monto alto</span>
          <span class="token debt">Sin empleo</span>
          <span class="together-result">
            <span class="early">No basta un solo dato</span>
            <span class="late">Se leen juntos</span>
          </span>
        </div>
        <div class="formula">
          <span>Ingreso anual</span><span>÷ 12</span><strong>Ingreso mensual</strong>
        </div>
        <div class="formula second">
          <span>Deudas mensuales</span><span>÷ ingreso mensual</span><strong>Deuda / ingreso</strong>
        </div>
        <p class="scene-note">Esas dos cuentas salen de lo que la persona escribe. No se vuelven a pedir y no entran al modelo.</p>
        """,
        "Ingreso, monto y situación laboral se leen juntos. El ingreso mensual y la deuda sobre ingreso se calculan.",
    )


def scene_group(title: str) -> str:
    if title == "Ingreso y deudas":
        return _scene(
            """
            <div class="vbars">
              <div class="vbar"><i class="in"></i><em>Ingreso</em></div>
              <div class="vbar"><i class="out"></i><em>Deudas</em></div>
            </div>
            <p class="scene-note">Se escriben el ingreso anual, las deudas mensuales y el patrimonio. El mensual y la razón de deuda se calculan.</p>
            """,
            "Ingreso frente a deudas. El ingreso mensual y la razón de deuda se calculan.",
        )
    elif title == "El crédito pedido":
        return _scene(
            """
            <div class="formula">
              <span>Monto</span><span>Plazo</span><span>Destino</span><strong>Lo que se pide</strong>
            </div>
            <p class="scene-note">La tasa y el puntaje no se escriben: se copian de créditos parecidos del archivo.</p>
            """,
            "Monto, plazo y destino los escribe la persona. Tasa y puntaje salen de créditos parecidos.",
        )
    elif title == "Persona":
        return _scene(
            """
            <div class="stable">
              <div class="pillar"><i></i><em>Edad</em></div>
              <div class="pillar"><i></i><em>Estudios</em></div>
              <div class="pillar"><i></i><em>Trabajo</em></div>
            </div>
            <p class="scene-note">Estado civil, estudios, situación laboral y vivienda entran como categorías, no como una nota de mejor a peor.</p>
            """,
            "Edad, estudios y trabajo. Las categorías no forman una escala de mejor a peor.",
        )
    raise ValueError(title)


def scene_coefficients(ranked: list[tuple[str, float]]) -> str:
    span = max(abs(coef) for _, coef in ranked) or 1.0
    rows = []
    rules = []
    for index, (name, coef) in enumerate(ranked):
        width = f"{abs(coef) / span * 100:.1f}%"
        delay = f"{index * 0.12:.2f}s"
        rules.append(f".cbar-{index} {{ --w: {width}; animation-delay: {delay}; }}")
        bar = f'<i class="cbar-{index}" style="--w: {width}; animation-delay: {delay}"></i>'
        left = bar if coef < 0 else ""
        right = bar if coef > 0 else ""
        rows.append(
            "<div class=\"coef-row\">"
            f"<span class=\"coef-name\">{html.escape(feature_label(name))}</span>"
            "<span class=\"coef-track\">"
            f"<span class=\"half left\">{left}</span>"
            "<span class=\"axis\"></span>"
            f"<span class=\"half right\">{right}</span>"
            "</span>"
            f"<span class=\"coef-val\">{html.escape(_signed(coef))}</span>"
            "</div>"
        )
    return _scene(
        "<style>" + "".join(rules) + "</style>"
        + "".join(rows)
        + "<p class=\"scene-note\"><span class=\"swatch neg\"></span>Hacia la izquierda empuja a no aprobar. "
        "<span class=\"swatch pos\"></span>Hacia la derecha empuja a aprobar.</p>",
        "Seis coeficientes. El rojo, a la izquierda, empuja a no aprobar. El azul, a la derecha, empuja a aprobar.",
    )


def page_problem() -> None:
    section_heading(
        "Sección 1",
        "Descripción del problema",
        "El estudio estima si una solicitud parecida a las del archivo habría quedado aprobada. Entran las variables que la persona puede escribir, sin repetir las que se calculan entre sí.",
        large=True,
    )
    approved = _percent(CARD["approval_rate"])
    income_link = f"{CARD['dependencies']['MonthlyIncome']['correlation_with_AnnualIncome']:.2f}".replace(".", ",")
    age_link = f"{CARD['dependencies']['Experience']['correlation_with_Age']:.2f}".replace(".", ",")
    age_gap_min = CARD["dependencies"]["Experience"]["difference_min"]
    age_gap_max = CARD["dependencies"]["Experience"]["difference_max"]
    chapter(
        "El recorrido",
        problem_flow(),
        [
            (
                "01",
                "Solicitud",
                "La persona escribe su edad, estudios, trabajo, vivienda, estado civil, ingreso anual, deudas mensuales, patrimonio, monto, plazo y destino.",
            ),
            (
                "02",
                "Lo que entra",
                "Esas variables entran juntas. El ingreso mensual, la deuda sobre ingreso, la tasa y el puntaje no se piden.",
            ),
            (
                "03",
                "Probabilidad",
                "El modelo resume lo escrito en una probabilidad de aprobación entre cero y uno.",
            ),
            (
                "04",
                "Decisión",
                "Si esa probabilidad cruza el umbral, la clase predicha es aprobada. Si no llega, es no aprobada.",
            ),
        ],
        open_chapter=True,
    )
    chapter(
        "La respuesta",
        scene_response(),
        [
            ("01", "Nombre", "En el archivo se llama LoanApproved. Es la respuesta, no un dato de la solicitud."),
            ("02", "Dos clases", "Cada solicitud quedó aprobada o no aprobada. No hay una tercera clase."),
            (
                "03",
                "En el archivo",
                f"De las {_count(EDA['rows'])} solicitudes, {approved} quedaron aprobadas. El modelo estima esa probabilidad y no otorga el crédito.",
            ),
        ],
    )
    chapter(
        "La probabilidad y el umbral",
        scene_model_answer(),
        [
            ("01", "Clase real", "En el archivo la respuesta ya es aprobada o no aprobada."),
            ("02", "Probabilidad", "El modelo no copia esa clase: calcula una probabilidad entre cero y uno."),
            (
                "03",
                "Umbral",
                "El corte se elige arriba del formulario y también en Desempeño del modelo. Si la probabilidad llega al umbral, la solicitud queda seleccionada.",
            ),
        ],
    )
    chapter(
        "Sin repetir columnas",
        scene_together(),
        [
            (
                "01",
                "Juntas",
                "Lo que la persona escribe entra junto. Un ingreso alto no aprueba por sí solo, ni un monto alto rechaza por sí solo.",
            ),
            (
                "02",
                "Calculadas",
                f"El ingreso mensual es el anual dividido entre 12. En el archivo esas dos columnas se mueven casi igual (correlación {income_link}). La deuda actual sobre ingreso es las deudas mensuales divididas entre ese ingreso mensual.",
            ),
            (
                "03",
                "Del archivo",
                f"La tasa y el puntaje se copian de créditos parecidos. La experiencia no se pide: su correlación con la edad es {age_link} y la diferencia se queda entre {age_gap_min} y {age_gap_max} años.",
            ),
        ],
    )
    for title, text, features in GROUPS:
        cards = [("Grupo", title, text)]
        cards.extend(
            (f"{index:02d}", LABELS[feature], WHY[feature])
            for index, feature in enumerate(features, start=1)
        )
        chapter(title, scene_group(title), cards)
    ranked = sorted(
        zip(CARD["features"], CARD["model"]["coefficients"]),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:6]
    coefficient_cards = [
        (
            "Signo",
            "Cómo leerlo",
            "En las numéricas, el signo es el efecto de subir una desviación estándar. En las categorías, es el efecto de esa clase frente a la de referencia.",
        )
    ]
    for index, (name, coefficient) in enumerate(ranked, start=1):
        if "=" in name:
            direction = (
                "esa clase, frente a la de referencia, empuja hacia aprobar"
                if coefficient > 0
                else "esa clase, frente a la de referencia, empuja hacia no aprobar"
            )
        else:
            direction = (
                "empuja hacia aprobar cuando el valor estandarizado sube"
                if coefficient > 0
                else "empuja hacia no aprobar cuando el valor estandarizado sube"
            )
        coefficient_cards.append(
            (f"{index:02d}", feature_label(name), f"Coeficiente {_signed(coefficient)}: {direction}.")
        )
    chapter("Lo que más mueve la estimación", scene_coefficients(ranked), coefficient_cards)
    next_section(SECTIONS[1], "Seguir a estadísticos y análisis")


def render_distribution(feature: str) -> None:
    st.markdown(
        f'<p class="dist-title">{html.escape(feature_label(feature))}</p>',
        unsafe_allow_html=True,
    )
    if feature == "LoanApproved":
        st.markdown(
            html_bars(
                [
                    ("No aprobada", EDA["denied"], _count(EDA["denied"])),
                    ("Aprobada", EDA["approved"], _count(EDA["approved"])),
                ]
            ),
            unsafe_allow_html=True,
        )
        return
    if feature in EDA.get("binary", {}):
        st.markdown(
            html_bars(
                [(item["label"], item["count"], _count(item["count"])) for item in EDA["binary"][feature]]
            ),
            unsafe_allow_html=True,
        )
        return
    if feature in EDA["categorical"]:
        bars = []
        for item in EDA["categorical"][feature]:
            label = VALUE_LABELS.get(item["value"], item["value"])
            bars.append((label, item["count"], f"{_count(item['count'])} · {_percent(item['approval_rate'])}"))
        st.markdown(html_bars(bars), unsafe_allow_html=True)
        st.caption("La cifra de la derecha es el conteo y la tasa de aprobación de esa categoría.")
        return
    histogram = EDA["histograms"][feature]
    edges = histogram["edges"]
    bars = []
    for count, left_edge, right_edge in zip(histogram["counts"], edges, edges[1:]):
        label = f"{_tick(feature, left_edge)} – {_tick(feature, right_edge)}"
        bars.append((label, count, _count(count)))
    st.markdown(html_bars(bars), unsafe_allow_html=True)


def page_eda() -> None:
    section_heading(
        "Sección 2",
        "Estadísticos y análisis exploratorio",
        "Los estadísticos son de las variables independientes del modelo, sobre las 20.000 solicitudes de Loan.csv.",
    )
    left, right, third = st.columns(3)
    left.metric("Solicitudes", _count(EDA["rows"]))
    right.metric("Aprobadas", _count(EDA["approved"]))
    third.metric("Tasa de aprobación", _percent(EDA["approval_rate"]))
    st.markdown('<h3 class="dist-title">Distribuciones</h3>', unsafe_allow_html=True)
    st.markdown(
        "Elige una variable del modelo o la respuesta. Las numéricas se muestran como histograma. "
        "Las categorías muestran el conteo y la tasa de aprobación. "
        "La clase no aprobada es la mayoritaria: cerca de tres de cada cuatro solicitudes."
    )
    features = [feature for feature in CARD["numeric_inputs"] if feature not in YES_NO]
    features += list(CARD["categorical_inputs"])
    features += [feature for feature in CARD["numeric_inputs"] if feature in YES_NO]
    features.append("LoanApproved")
    selected = st.selectbox(
        "Elige la variable",
        features,
        index=features.index("AnnualIncome"),
        format_func=feature_label,
        key="eda_distribution",
        help="Se muestra solo la distribución de la variable elegida.",
    )
    render_distribution(selected)

    st.markdown('<p class="section-label">Estadísticos descriptivos</p>', unsafe_allow_html=True)
    descriptive_features = [
        row["feature"] for row in EDA["numeric"] if row["feature"] in set(CARD["numeric_inputs"])
    ]
    chosen_descriptive = st.selectbox(
        "Elige la variable",
        descriptive_features,
        index=descriptive_features.index("AnnualIncome"),
        format_func=feature_label,
        key="eda_descriptive",
        help="Se muestra el gráfico de mínimo, mediana, media, máximo y desviación de esa variable.",
    )
    st.markdown(html_descriptive(chosen_descriptive), unsafe_allow_html=True)

    st.markdown('<p class="section-label">Categorías</p>', unsafe_allow_html=True)
    chosen_category = st.selectbox(
        "Elige la categoría",
        CATEGORY_CHARTS,
        format_func=feature_label,
        key="eda_category",
        help="Barras de solicitudes y de aprobación para estado civil, vivienda, destino o situación laboral.",
    )
    st.markdown(html_category_chart(chosen_category), unsafe_allow_html=True)

    st.markdown('<p class="section-label">Correlación</p>', unsafe_allow_html=True)
    st.markdown(
        "Estas son las numéricas del modelo y la respuesta. "
        "No están el ingreso mensual ni la deuda sobre ingreso, porque se calculan a partir de otras columnas. "
        "Azul es relación positiva y rojo es negativa."
    )
    strongest = EDA["strongest_with_approval"][:4]
    reading = ", ".join(
        f"{LABELS[item['feature']]} ({item['correlation']:+.2f})".replace(".", ",")
        for item in strongest
    )
    st.markdown(f"Con la aprobación, las relaciones más marcadas de este grupo son {reading}.")
    st.markdown(html_heatmap(EDA["correlation"]), unsafe_allow_html=True)

    st.markdown('<p class="section-label">Muestra del archivo</p>', unsafe_allow_html=True)
    st.markdown(
        "Doce solicitudes reales, con las variables que el formulario pide: seis no aprobadas y seis aprobadas."
    )
    sample_rows = []
    for record in EDA["sample"]:
        row = {}
        for column in EDA["sample_columns"]:
            if column == "LoanApproved":
                row["Decisión"] = "Aprobada" if int(record[column]) == 1 else "No aprobada"
            else:
                row[LABELS[column]] = display_value(column, record[column])
        sample_rows.append(row)
    st.dataframe(sample_rows, hide_index=True, use_container_width=True)
    next_section(SECTIONS[2], "Seguir a desempeño del modelo")


def _movement(current: int, baseline: int, name: str) -> str:
    diff = current - baseline
    if diff == 0:
        return f"{name} no cambia"
    direction = "sube" if diff > 0 else "baja"
    return f"{name} {direction} en {_count(abs(diff))}"


def threshold_control() -> float:
    if "threshold_slider" not in st.session_state:
        st.session_state.threshold_slider = float(st.session_state.decision_threshold)
    threshold = st.slider(
        "Umbral para ser seleccionado",
        min_value=0.01,
        max_value=0.99,
        step=0.01,
        format="%.2f",
        key="threshold_slider",
        help="Probabilidad mínima para quedar seleccionada. Subirlo reduce el Error Tipo I y aumenta el Error Tipo II.",
    )
    st.session_state.decision_threshold = float(threshold)
    return float(threshold)


def _meter(value: float) -> int:
    if value <= 0:
        return 0
    return max(2, min(100, round(float(value) * 100)))


def _segment(css: str, count: int, total: int) -> str:
    if count <= 0 or total <= 0:
        return ""
    inner = f"<b>{html.escape(_count(count))}</b>" if count / total >= 0.16 else ""
    return f'<div class="{css}" style="flex:{int(count)} 1 0">{inner}</div>'


def _split_row(
    name: str,
    left_count: int,
    right_count: int,
    left_css: str,
    right_css: str,
    left_label: str,
    right_label: str,
    aria: str,
) -> str:
    total = left_count + right_count
    track = (
        f'<div class="balance-track" role="img" aria-label="{html.escape(aria)}">'
        f"{_segment(left_css, left_count, total)}{_segment(right_css, right_count, total)}"
        "</div>"
        '<div class="balance-counts">'
        f'<span class="{left_css}">{html.escape(left_label)} {html.escape(_count(left_count))}</span>'
        f'<span class="{right_css}">{html.escape(right_label)} {html.escape(_count(right_count))}</span>'
        "</div>"
    )
    return (
        '<div class="balance-row">'
        f'<span class="balance-name">{html.escape(name)}</span>'
        f"<div>{track}</div>"
        "</div>"
    )


def _score_card(label: str, value: float, note: str, *, as_percent: bool = False) -> str:
    shown = _percent(value) if as_percent else f"{float(value):.3f}".replace(".", ",")
    return (
        '<article class="score-card">'
        f"<span>{html.escape(label)}</span>"
        f"<strong>{html.escape(shown)}</strong>"
        f'<div class="score-track"><i style="width:{_meter(value)}%"></i></div>'
        f"<em>{html.escape(note)}</em>"
        "</article>"
    )


def _error_card(css: str, title: str, count: int, rate: float, note: str) -> str:
    return (
        f'<article class="err-card {css}">'
        f'<span class="perf-kicker">{html.escape(title)}</span>'
        f"<strong>{html.escape(_count(count))}</strong>"
        f'<div class="err-track"><i style="width:{_meter(rate)}%"></i></div>'
        f"<em>{html.escape(_percent(rate))} · {html.escape(note)}</em>"
        "</article>"
    )


def _gauge_card(css: str, label: str, value: float, note: str) -> str:
    return (
        f'<article class="gauge-card {css}">'
        f"<span>{html.escape(label)}</span>"
        f"<strong>{html.escape(_percent(value))}</strong>"
        f'<div class="score-track"><i style="width:{_meter(value)}%"></i></div>'
        f"<em>{html.escape(note)}</em>"
        "</article>"
    )


def html_performance(report: dict, roc_auc: float, threshold: float) -> str:
    """Infographic for the test-set scores at the current threshold."""
    denied = int(report["actual_negative"])
    approved = int(report["actual_positive"])
    predicted_no = int(report["tn"]) + int(report["fn"])
    predicted_yes = int(report["tp"]) + int(report["fp"])
    hits = int(report["hits"])
    errors = int(report["errors"])
    scores = "".join(
        (
            _score_card("ROC-AUC", roc_auc, "No cambia con el umbral"),
            _score_card("Exactitud", report["accuracy"], "Aciertos sobre el total", as_percent=True),
            _score_card("F1 ponderado", report["f1_weighted"], "Equilibra las dos clases"),
            _score_card("F1 de aprobadas", report["f1_approved"], "Precisión y reconocimiento"),
        )
    )
    real_row = _split_row(
        "Clase real",
        denied,
        approved,
        "seg-no",
        "seg-yes",
        "No aprobada",
        "Aprobada",
        f"Clase real: {_count(denied)} no aprobadas y {_count(approved)} aprobadas.",
    )
    predicted_row = _split_row(
        "Clase predicha",
        predicted_no,
        predicted_yes,
        "seg-no",
        "seg-yes",
        "No aprobada",
        "Aprobada",
        f"Clase predicha: {_count(predicted_no)} no aprobadas y {_count(predicted_yes)} aprobadas.",
    )
    hit_row = _split_row(
        "Resultado",
        hits,
        errors,
        "seg-hit",
        "seg-miss",
        "Acierto",
        "Error",
        f"{_count(hits)} aciertos y {_count(errors)} errores.",
    )
    shift = ""
    if abs(threshold - 0.5) >= 0.005:
        shift = (
            '<div class="perf-shift">'
            f'<span>{html.escape(_movement(report["fp"], BASE_REPORT["fp"], "Tipo I"))}</span>'
            f'<span>{html.escape(_movement(report["fn"], BASE_REPORT["fn"], "Tipo II"))}</span>'
            "</div>"
        )
    return (
        '<div class="perf">'
        f'<div class="score-grid">{scores}</div>'
        '<section class="balance-board">'
        f'<p class="perf-kicker">Solicitudes de la prueba · umbral {html.escape(_percent(threshold))}</p>'
        f"{real_row}{predicted_row}"
        "</section>"
        '<div class="error-grid">'
        + _error_card("tipo-i", "Error Tipo I", int(report["fp"]), report["type_i_rate"], "de las no aprobadas reales")
        + _error_card("tipo-ii", "Error Tipo II", int(report["fn"]), report["type_ii_rate"], "de las aprobadas reales")
        + "</div>"
        '<section class="balance-board">'
        '<p class="perf-kicker">Aciertos y errores</p>'
        f"{hit_row}"
        "</section>"
        '<div class="gauge-grid">'
        + _gauge_card("prec", "Precisión", report["precision_approved"], "De las que aprueba, las que sí lo estaban")
        + _gauge_card("recall", "Reconocimiento", report["recall_approved"], "De las aprobadas reales, las que reconoce")
        + _gauge_card("spec", "Especificidad", report["specificity"], "De las no aprobadas, las que rechaza")
        + "</div>"
        f"{shift}"
        "</div>"
    )


def page_model() -> None:
    section_heading(
        "Sección 3",
        "Desempeño del modelo",
        "Las cifras son de las 6.000 solicitudes de prueba del modelo con las variables independientes. El umbral de aquí es el mismo que el de arriba del formulario.",
    )
    roc_auc = CARD["metrics"]["roc_auc"]
    st.markdown('<h3 class="dist-title">Curva ROC</h3>', unsafe_allow_html=True)
    st.markdown(html_roc(CARD["roc"], roc_auc), unsafe_allow_html=True)
    threshold = threshold_control()
    report = evaluate_threshold(TEST_LABELS, TEST_PROBABILITIES, threshold)
    st.markdown(html_performance(report, roc_auc, threshold), unsafe_allow_html=True)
    st.markdown('<p class="section-label">Matriz de confusión</p>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <table class="matrix">
          <thead>
            <tr><th></th><th>Predicho: no aprobada</th><th>Predicho: aprobada</th></tr>
          </thead>
          <tbody>
            <tr>
              <th>Real: no aprobada</th>
              <td class="tn"><span>Acierto</span><strong>{_count(report["tn"])}</strong></td>
              <td class="fp"><span>Error Tipo I</span><strong>{_count(report["fp"])}</strong></td>
            </tr>
            <tr>
              <th>Real: aprobada</th>
              <td class="fn"><span>Error Tipo II</span><strong>{_count(report["fn"])}</strong></td>
              <td class="tp"><span>Acierto</span><strong>{_count(report["tp"])}</strong></td>
            </tr>
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Cómo se obtuvo este modelo"):
        st.markdown(CARD["selection_rule"])
        for row in CARD["leaderboard"]:
            st.write(f"{row['model']}: F1 {row['f1_weighted']:.3f} · AUC {row['roc_auc']:.3f}")
    next_section(SECTIONS[3], "Seguir al formulario")


def html_outcome(values: dict, result: dict, flags: list[dict]) -> str:
    """Graphic result: probability against the threshold, derived figures, and effect bars."""
    kind = "ok" if result["prediction"] == 1 else "no"
    probability = float(result["p_approved"])
    threshold = float(result["threshold"])
    prob_w = max(2, min(100, round(probability * 100)))
    cut = max(0, min(100, round(threshold * 100)))
    income = float(values.get("MonthlyIncome") or 0)
    income_high = float(CARD["feature_spec"]["AnnualIncome"]["max"]) / 12
    ratio = values.get("DebtToIncomeRatio")
    rate = float(values.get("InterestRate") or 0)
    score = float(values.get("CreditScore") or 0)
    ratio_label = "No se calcula" if ratio is None else _percent(float(ratio))
    ratio_w = 0 if ratio is None else _band(float(ratio), 1)
    tiles = (
        ("Ingreso mensual", _money(income), _band(income, income_high)),
        ("Deuda sobre ingreso", ratio_label, ratio_w),
        ("Tasa de interés", _percent(rate), _band(rate, 1)),
        ("Puntaje", f"{int(score)}", _band(max(0, score - 300), 550)),
    )
    tile_html = []
    for label, shown, width in tiles:
        tile_html.append(
            "<article>"
            f"<span>{html.escape(label)}</span>"
            f"<strong>{html.escape(shown)}</strong>"
            f'<i style="width:{width}%"></i>'
            "</article>"
        )
    effects = [item for item in result["contributions"] if abs(float(item["contribution"])) > 0.05][:8]
    peak = max((abs(float(item["contribution"])) for item in effects), default=1) or 1
    rows = []
    for item in effects:
        width = max(8, round(100 * abs(float(item["contribution"])) / peak))
        positive = float(item["contribution"]) > 0
        neg = width if not positive else 0
        pos = width if positive else 0
        rows.append(
            '<div class="diverge-row">'
            f'<span class="effect-name">{html.escape(LABELS[item["feature"]])}</span>'
            '<div class="diverge">'
            f'<span class="neg-side"><i style="width:{neg}%"></i></span>'
            '<span class="axis"></span>'
            f'<span class="pos-side"><i style="width:{pos}%"></i></span>'
            "</div>"
            f'<span class="effect-value">{html.escape(display_value(item["feature"], item["value"]))}</span>'
            "</div>"
        )
    if not rows:
        rows.append('<div class="diverge-row"><span class="effect-name">Sin un dato que destaque</span></div>')
    flag_html = ""
    if flags:
        chips = "".join(f"<span>{html.escape(LABELS[item['feature']])}</span>" for item in flags)
        flag_html = f'<div class="outcome-flags">{chips}</div>'
    return (
        f'<div class="outcome {kind}">'
        '<p class="eyebrow">Resultado del modelo</p>'
        f"<h2>{html.escape(result['label'])}</h2>"
        '<div class="gauge" role="img" aria-label="Probabilidad de aprobación frente al umbral">'
        '<div class="gauge-track">'
        f'<span class="gauge-fill" style="width:{prob_w}%"></span>'
        f'<i class="gauge-cut" style="left:{cut}%"></i>'
        "</div>"
        '<div class="gauge-scale">'
        "<span>0</span>"
        f"<span>Umbral {html.escape(_percent(threshold))}</span>"
        "<span>1</span>"
        "</div></div>"
        f'<p class="outcome-margin">{html.escape(_margin_label(probability, threshold))}</p>'
        f'<div class="outcome-tiles">{"".join(tile_html)}</div>'
        '<p class="outcome-kicker">Lo que mueve la clase</p>'
        '<div class="stat-legend"><span class="swatch-yes">Hacia aprobar</span><span class="swatch-no">Hacia no aprobar</span></div>'
        f'{"".join(rows)}{flag_html}</div>'
    )


def render_result(values: dict, result: dict, flags: list[dict]) -> None:
    st.markdown(html_outcome(values, result, flags), unsafe_allow_html=True)
    if flags:
        names = ", ".join(LABELS[item["feature"]].lower() for item in flags)
        st.warning(f"Estos datos quedan fuera del rango del archivo: {names}. La estimación en esa zona es más frágil.")


def page_form() -> None:
    section_heading(
        "Sección 4",
        "Formulario de evaluación de crédito",
        "Elige el umbral para ser seleccionado. Se piden solo los datos que la persona escribe. El analista Groq comenta el resultado en esta misma página.",
    )
    threshold = threshold_control()
    st.caption(
        f"Con el umbral en {_percent(threshold)}, la solicitud queda seleccionada si la probabilidad de aprobación llega a ese valor. "
        "El mismo corte está en Desempeño del modelo."
    )
    restore_inputs()
    if "profile_label" not in st.session_state:
        st.session_state.profile_label = dict(PROFILES)[st.session_state.profile_name]
    profile_label = st.radio(
        "Punto de partida",
        [label for _, label in PROFILES],
        horizontal=True,
        key="profile_label",
        help="En cero deja los números en 0, las respuestas sí/no en No y las categorías en blanco. Los otros perfiles rellenan con casos del archivo.",
    )
    if PROFILE_BY_LABEL[profile_label] != st.session_state.get("profile_name"):
        apply_profile(PROFILE_BY_LABEL[profile_label])
        snapshot_inputs()
        st.rerun()
    with st.form("solicitud"):
        for title, features in FORM_GROUPS:
            st.markdown(f'<p class="section-label">{html.escape(title)}</p>', unsafe_allow_html=True)
            render_fields(features)
        st.markdown(form_guide(), unsafe_allow_html=True)
        submitted = st.form_submit_button("Evaluar solicitud", use_container_width=True, type="primary")
    arm_number_inputs()
    if submitted:
        errors = collect_form_errors()
        if errors:
            st.error("Revisa estos datos antes de evaluar. " + " ".join(errors))
            submitted = False
    if submitted:
        draft = build_application()
        values = dict(draft)
        values.update(derived_fields(draft))
        result = predict(CARD, draft, threshold=threshold)
        flags = outside_training_range(CARD, draft)
        st.session_state["application"] = values
        st.session_state.flags = flags
        if st.session_state.get("groq_key"):
            comment_on_result(values, result, flags)
        else:
            remember_evaluation(values, result, flags)
            st.session_state.commentary_error = (
                "La estimación está lista. Conecta la clave de Groq, más abajo, para comentar estos datos y esta predicción."
            )
    application = st.session_state.get("application")
    live_result = predict(CARD, application, threshold=threshold) if application else None
    if live_result:
        render_result(application, live_result, st.session_state.get("flags") or [])
        comment_current = commentary_is_current(live_result)
        if st.session_state.get("commentary_key") and not comment_current:
            st.caption(
                "El comentario del analista no corresponde a este resultado. "
                "Pulsa Evaluar solicitud para actualizarlo."
            )
        elif comment_current and (
            st.session_state.get("commentary_error") or st.session_state.get("messages")
        ):
            st.caption("El comentario del analista está más abajo.")
    else:
        st.markdown(
            """
            <div class="outcome">
              <p class="eyebrow">Resultado</p>
              <h2>Todavía sin evaluar</h2>
              <div class="gauge"><div class="gauge-track"></div></div>
              <div class="outcome-tiles">
                <article><span>Ingreso mensual</span><strong>—</strong><i style="width:0"></i></article>
                <article><span>Deuda sobre ingreso</span><strong>—</strong><i style="width:0"></i></article>
                <article><span>Tasa de interés</span><strong>—</strong><i style="width:0"></i></article>
                <article><span>Puntaje</span><strong>—</strong><i style="width:0"></i></article>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    snapshot_inputs()
    render_analyst()


def render_analyst() -> None:
    st.divider()
    st.markdown('<p class="section-label">Analista Groq</p>', unsafe_allow_html=True)
    st.markdown(
        "La clave se usa solo en esta sesión del navegador y no se guarda en GitHub. "
        "Cada evaluación borra el comentario anterior y deja solo el de esta solicitud."
    )
    with st.form("conexion"):
        api_key = st.text_input("Clave API", type="password", placeholder="gsk_…")
        connect_clicked = st.form_submit_button("Conectar", use_container_width=True)
    if connect_clicked:
        if api_key.strip():
            connect(api_key.strip())
            st.rerun()
        else:
            st.session_state.groq_error = "Escribe la clave antes de conectar."
    if st.session_state.get("groq_error"):
        st.error(st.session_state.groq_error)
    models = st.session_state.get("groq_models") or []
    if models:
        current = st.session_state.get("groq_model", models[0])
        if current not in models:
            current = models[0]
        selected = st.selectbox("Modelo de la cuenta", models, index=models.index(current))
        st.session_state.groq_model = selected
        st.success(f"Conectado. En uso: {selected}")
    else:
        st.info("Sin conectar, el formulario sigue estimando. El comentario espera la clave.")

    application = st.session_state.get("application")
    current = predict(CARD, application, threshold=current_threshold()) if application else None
    comment_current = commentary_is_current(current)
    if current:
        st.markdown('<p class="section-label">Solicitud evaluada</p>', unsafe_allow_html=True)
        one, two, three = st.columns(3)
        one.metric("Clase", current["label"])
        two.metric("Probabilidad", _percent(current["p_approved"]))
        three.metric("Umbral usado", _percent(current["threshold"]))
    else:
        st.caption("Cuando evalúes una solicitud, aquí quedan sus datos, la clase y el comentario.")

    if comment_current and st.session_state.get("commentary_error"):
        st.warning(st.session_state.commentary_error)
        if st.button("Reintentar el comentario", use_container_width=True):
            if application and current:
                comment_on_result(application, current, st.session_state.get("flags") or [])
                st.rerun()
    if comment_current:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        if not st.session_state.messages and not st.session_state.get("commentary_error"):
            st.caption("Aquí aparece el comentario de esta evaluación.")
    elif current:
        st.caption("El comentario visible es solo el de la evaluación actual. Pulsa Evaluar solicitud para generarlo.")
    else:
        st.caption("Aquí aparece el comentario de la evaluación actual.")
    prompt = st.chat_input("Pregunta sobre el resultado, la aplicación o el modelo")
    if prompt:
        if application and current:
            if not comment_current:
                case = case_for_agent(application, current, st.session_state.get("flags") or [])
                st.session_state.case = case
                st.session_state.result = current
                st.session_state.commentary_key = result_key(current)
                st.session_state.commentary_error = ""
                st.session_state.messages = []
        else:
            st.session_state.case = None
            st.session_state.commentary_key = ""
            st.session_state.messages = []
        st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            answer = ask_analyst(
                prompt,
                st.session_state.get("case"),
                temperature=0.3,
                threshold=current_threshold(),
            )
        except Exception as error:
            st.session_state.messages.append({"role": "assistant", "content": f"No pude consultar Groq. {error}"})
        else:
            st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()


def init_state() -> None:
    if st.session_state.get("nav") not in SECTIONS:
        st.session_state.nav = SECTIONS[0]
    if "decision_threshold" not in st.session_state:
        st.session_state.decision_threshold = 0.5
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "profile_name" not in st.session_state:
        apply_profile("cero")
        st.session_state.profile_label = "En cero"
        snapshot_inputs()


def autoload_key() -> None:
    import os

    saved_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not saved_key:
        try:
            saved_key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            saved_key = ""
    if saved_key and not st.session_state.get("groq_key") and not st.session_state.get("groq_tried_secret"):
        st.session_state.groq_tried_secret = True
        connect(saved_key)


def refresh_commentary_after_connect() -> None:
    if not st.session_state.pop("just_connected", False):
        return
    application = st.session_state.get("application")
    if not application or not st.session_state.get("groq_key"):
        return
    result = predict(CARD, application, threshold=current_threshold())
    st.session_state.result = result
    comment_on_result(application, result, st.session_state.get("flags") or [])


def main() -> None:
    st.set_page_config(
        page_title="Evaluación de crédito",
        page_icon=":material/account_balance:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    inject_css()
    autoload_key()
    refresh_commentary_after_connect()
    render_sidebar()
    st.markdown(
        """
        <div class="brand">
          <strong>Evaluación de crédito</strong>
          <span>Estudio de una mesa de crédito. Elige una sección en el menú de la izquierda.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    pages = {
        SECTIONS[0]: page_problem,
        SECTIONS[1]: page_eda,
        SECTIONS[2]: page_model,
        SECTIONS[3]: page_form,
    }
    pages[st.session_state.nav]()


if __name__ == "__main__":
    main()
