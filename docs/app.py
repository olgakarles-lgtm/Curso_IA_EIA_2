"""Solicitud de crédito: modelo local y analista de Groq."""

from __future__ import annotations

import json

import streamlit as st

from groq_client import chat, choose_model, list_chat_models
from model_runtime import (
    COMPUTED_FEATURES,
    PERCENT_FEATURES,
    evaluate_threshold,
    load_card,
    load_test_scores,
    monthly_payment,
    outside_training_range,
    predict,
    total_debt_ratio,
)

CARD = load_card()
TEST_LABELS, TEST_PROBABILITIES = load_test_scores()
BASE_REPORT = evaluate_threshold(TEST_LABELS, TEST_PROBABILITIES, 0.5)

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

PROFILES = (
    ("medio", "Valores medios"),
    ("aprobada", "Suele aprobarse"),
    ("rechazada", "Suele rechazarse"),
)
PROFILE_BY_LABEL = {label: key for key, label in PROFILES}

INTEGER_FEATURES = {
    "Age",
    "CreditScore",
    "Experience",
    "LoanDuration",
    "NumberOfDependents",
    "NumberOfOpenCreditLines",
    "NumberOfCreditInquiries",
    "BankruptcyHistory",
    "PreviousLoanDefaults",
    "PaymentHistory",
    "LengthOfCreditHistory",
    "JobTenure",
}
MONEY_FEATURES = {
    "AnnualIncome",
    "MonthlyIncome",
    "MonthlyDebtPayments",
    "LoanAmount",
    "SavingsAccountBalance",
    "CheckingAccountBalance",
    "TotalAssets",
    "TotalLiabilities",
    "NetWorth",
    "MonthlyLoanPayment",
}
DURATIONS = list(range(12, 121, 12))

CAPACITY_FIELDS = ["MonthlyIncome", "AnnualIncome", "MonthlyDebtPayments", "NetWorth"]
CREDIT_FIELDS = ["LoanAmount", "LoanDuration", "InterestRate", "LoanPurpose"]
PERSON_FIELDS = [
    "CreditScore",
    "LengthOfCreditHistory",
    "Age",
    "Experience",
    "EmploymentStatus",
    "BankruptcyHistory",
    "PreviousLoanDefaults",
    "EducationLevel",
]
_SHOWN_FIELDS = set(CAPACITY_FIELDS + CREDIT_FIELDS + PERSON_FIELDS)
SECONDARY_FIELDS = [
    feature
    for feature in CARD["features"]
    if feature not in COMPUTED_FEATURES and feature not in _SHOWN_FIELDS
]
_missing = [
    feature
    for feature in CARD["features"]
    if feature not in COMPUTED_FEATURES and feature not in _SHOWN_FIELDS and feature not in SECONDARY_FIELDS
]
if _missing or len(SECONDARY_FIELDS) + len(_SHOWN_FIELDS) + len(COMPUTED_FEATURES) != len(CARD["features"]):
    raise RuntimeError("El formulario no cubre todas las variables del modelo.")


def widget_key(feature: str) -> str:
    return f"in_{feature}"


def display_value(feature: str, value) -> str:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        return VALUE_LABELS.get(str(value), str(value))
    if feature in ("BankruptcyHistory", "PreviousLoanDefaults"):
        return "Sí" if int(value) == 1 else "No"
    if feature in PERCENT_FEATURES or feature == "TotalDebtToIncomeRatio":
        return _percent(float(value))
    if feature in MONEY_FEATURES:
        return _money(float(value))
    if feature in INTEGER_FEATURES:
        suffix = ""
        if feature == "LoanDuration":
            suffix = " meses"
        elif feature in ("Age", "Experience", "JobTenure", "LengthOfCreditHistory"):
            suffix = " años"
        return f"{int(round(float(value)))}{suffix}"
    return f"{float(value):.2f}".replace(".", ",")


def _money(value: float) -> str:
    sign = "-" if value < 0 else ""
    digits = f"{abs(value):,.0f}".replace(",", ".")
    return f"{sign}$ {digits}"


def _percent(value: float) -> str:
    percent = value * 100
    digits = f"{percent:.2f}" if 0 < abs(percent) < 0.1 else f"{percent:.1f}"
    return digits.replace(".", ",") + " %"


def _widget_default(feature: str, raw) -> object:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        label = str(raw)
        return label if label in spec["classes"] else spec["classes"][0]
    if feature == "LoanDuration":
        return min(DURATIONS, key=lambda item: abs(item - int(float(raw))))
    if feature in ("BankruptcyHistory", "PreviousLoanDefaults"):
        return 1 if int(round(float(raw))) == 1 else 0
    if feature in PERCENT_FEATURES:
        return round(float(raw) * 100, 2)
    if feature in INTEGER_FEATURES:
        return int(round(float(raw)))
    return round(float(raw), 2)


def apply_profile(name: str) -> None:
    profile = CARD["profiles"][name]
    for feature, raw in profile.items():
        if feature in COMPUTED_FEATURES:
            continue
        st.session_state[widget_key(feature)] = _widget_default(feature, raw)
    st.session_state["profile_name"] = name


def read_widget(feature: str):
    raw = st.session_state[widget_key(feature)]
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        return str(raw)
    if feature in PERCENT_FEATURES:
        return float(raw) / 100.0
    if feature in INTEGER_FEATURES or feature in ("BankruptcyHistory", "PreviousLoanDefaults"):
        return int(raw)
    return float(raw)


def build_application() -> dict:
    values = {feature: read_widget(feature) for feature in CARD["features"] if feature not in COMPUTED_FEATURES}
    values["MonthlyLoanPayment"] = monthly_payment(
        values["LoanAmount"], values["InterestRate"], int(values["LoanDuration"])
    )
    values["TotalDebtToIncomeRatio"] = total_debt_ratio(
        values["MonthlyDebtPayments"], values["MonthlyLoanPayment"], values["MonthlyIncome"]
    )
    return values


def field(feature: str) -> None:
    label = LABELS[feature]
    spec = CARD["feature_spec"][feature]
    key = widget_key(feature)
    help_text = f"En el archivo, {LABELS[feature].lower()} va de {_bound_text(feature)}."
    if spec["type"] == "categorical":
        st.selectbox(
            label,
            spec["classes"],
            format_func=lambda value: VALUE_LABELS.get(value, value),
            key=key,
            help=help_text,
        )
        return
    if feature == "LoanDuration":
        st.selectbox(label, DURATIONS, format_func=lambda months: f"{months} meses", key=key, help=help_text)
        return
    if feature in ("BankruptcyHistory", "PreviousLoanDefaults"):
        st.selectbox(label, [0, 1], format_func=lambda value: "Sí" if value == 1 else "No", key=key, help=help_text)
        return
    step = 1 if feature in INTEGER_FEATURES else 0.01
    st.number_input(label, step=step, key=key, help=help_text)


def _bound_text(feature: str) -> str:
    spec = CARD["feature_spec"][feature]
    if spec["type"] == "categorical":
        return ", ".join(VALUE_LABELS.get(item, item) for item in spec["classes"])
    return f"{display_value(feature, spec['min'])} a {display_value(feature, spec['max'])}"


def render_fields(features: list[str]) -> None:
    left, right = st.columns(2)
    for index, feature in enumerate(features):
        with left if index % 2 == 0 else right:
            field(feature)


def system_prompt(case: dict | None, threshold: float) -> str:
    metrics = CARD["metrics"]
    coefficients = sorted(
        zip(CARD["features"], CARD["model"]["coefficients"]),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    coefficient_lines = "\n".join(f"- {LABELS[name]} ({name}): {coef:+.3f}" for name, coef in coefficients[:10])
    leader = CARD["leaderboard"][0]
    case_block = ""
    if case:
        case_block = "\n\nÚltima solicitud evaluada, en JSON:\n" + json.dumps(case, ensure_ascii=False)
    return f"""Eres el analista de esta aplicación de estudio. Respondes en español, con frases cortas y un tono profesional. No eres un banco y no concedes créditos.

La aplicación pide los datos de una solicitud, calcula la cuota y la relación deuda/ingreso, y un modelo de regresión logística estima si quedaría aprobada o no.

Hechos del modelo:
- Nombre: {CARD["model_name"]}.
- Se entrenó con las 20.000 filas de Loan.csv. Se aprueba el {CARD["approval_rate"]:.1%} de esas solicitudes.
- División 70/30 estratificada, random_state 42. Las categorías se codificaron con LabelEncoder, como en el notebook. Los números de una categoría no significan más o menos estudios, ni mejor vivienda: son códigos alfabéticos.
- StandardScaler se ajustó solo con entrenamiento. SMOTE equilibró las dos clases solo en entrenamiento.
- Métricas en prueba con el umbral 0,5: F1 ponderado {metrics["f1_weighted"]:.3f}, ROC-AUC {metrics["roc_auc"]:.3f}, exactitud {metrics["accuracy"]:.3f}. Con otro umbral cambian el F1 y la exactitud; el ROC-AUC no.
- {leader["model"]} tuvo el F1 ponderado más alto ({leader["f1_weighted"]:.3f}). La regresión logística quedó muy cerca y tiene el mejor ROC-AUC, por eso es el modelo de la aplicación: la probabilidad se puede explicar.
- Umbral de decisión elegido ahora: {threshold:.2f}. Si la probabilidad de aprobación es mayor o igual que ese umbral, la clase es aprobada. Lo mueve quien usa la aplicación en la sección de estadísticos. Subirlo reduce el Error Tipo I (aprobar una solicitud que no se aprobó) y aumenta el Error Tipo II (rechazar una que sí se aprobó). Bajarlo hace lo contrario.
- {CARD["probability_note"]}
- No se pide RiskScore. {CARD["excluded_features"]["RiskScore"]}
- ApplicationDate tampoco entra. {CARD["excluded_features"]["ApplicationDate"]}
- Coeficientes en log-odds, sobre la variable ya estandarizada. Son efectos parciales con los demás datos fijos:
{coefficient_lines}
- El puntaje de crédito tiene coeficiente negativo. Con la tasa y el ingreso ya en el modelo, el puntaje no se lee como "más alto, siempre mejor".
- La cuota mensual es la anualidad exacta del monto, la tasa y el plazo. La deuda total sobre ingreso es (deudas mensuales + cuota) / ingreso mensual. Esas dos cifras no se piden: se calculan.

Cuando comentes un resultado:
1. Di la clase y cómo leer la probabilidad de esa clase.
2. Di si queda cerca o lejos del umbral de 0,5 y qué alcance tiene entonces la respuesta.
3. Nombra los datos que empujan hacia aprobar y hacia rechazar, como efectos parciales.
4. Cierra con una limitación concreta: SMOTE, códigos categóricos, valores fuera del archivo o el hecho de que esto no es una decisión bancaria.

No inventes cifras. No indiques cómo falsear una solicitud ni cómo ocultar información a un prestamista. Sí puedes explicar qué movió esta estimación. Si preguntan por la aplicación, explica el formulario, el cálculo de la cuota y cómo conectar Groq. Si no hay una solicitud en el contexto y la pregunta es sobre un resultado, pide que primero pulsen Evaluar solicitud.{case_block}"""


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
        "probabilidad_de_la_clase_predicha": round(result["p_class"], 4),
        "umbral": result["threshold"],
        "cuota_mensual": round(values["MonthlyLoanPayment"], 2),
        "deuda_total_sobre_ingreso": round(values["TotalDebtToIncomeRatio"], 4),
        "datos": [
            {"dato": LABELS[feature], "valor": display_value(feature, values[feature])}
            for feature in CARD["features"]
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


def local_reading(result: dict) -> str:
    threshold = float(result["threshold"])
    distance = abs(result["p_approved"] - threshold)
    if distance < 0.08:
        reach = "queda junto al umbral. Un cambio moderado en el ingreso, la tasa o el monto puede cambiar la clase."
    elif distance < 0.2:
        reach = "se separa del umbral, sin ser un extremo. La clase es la más probable dentro del modelo, con margen moderado."
    else:
        reach = "queda lejos del umbral. Dentro de este modelo, cambios pequeños no alteran la clase."
    probability = _percent(result["p_class"]).replace(" %", "")
    return (
        f"La clase predicha es {result['label']}, con {probability} % de probabilidad asignada a esa clase. "
        f"La probabilidad de aprobación es {_percent(result['p_approved'])} y el umbral elegido es {_percent(threshold)}. "
        f"Esa probabilidad {reach}"
    )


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


def ask_analyst(user_text: str, case: dict | None, temperature: float, threshold: float) -> str:
    api_key = st.session_state.get("groq_key", "")
    model = st.session_state.get("groq_model", "")
    if not api_key or not model:
        raise RuntimeError("Conecta la clave de Groq en el panel lateral.")
    history = list(st.session_state.messages[-10:])
    if not history or history[-1] != {"role": "user", "content": user_text}:
        history.append({"role": "user", "content": user_text})
    messages = [{"role": "system", "content": system_prompt(case, threshold)}, *history]
    return chat(api_key, model, messages, temperature=temperature)


def comment_on_result(values: dict, result: dict, flags: list[dict]) -> None:
    case = case_for_agent(values, result, flags)
    st.session_state.case = case
    prompt = (
        "El usuario acaba de pulsar Evaluar solicitud. Comenta este resultado con las cuatro partes "
        "que tienes indicadas. No repitas el JSON.\n\n"
        + json.dumps(case, ensure_ascii=False)
    )
    try:
        text = ask_analyst(prompt, case, temperature=0.2, threshold=float(result["threshold"]))
    except Exception as error:
        st.session_state.commentary_error = str(error)
        return
    st.session_state.commentary_error = ""
    st.session_state.messages.append({"role": "assistant", "content": text})


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&display=swap');
        html, body, [class*="css"] { font-family: "Source Sans 3", sans-serif; }
        .block-container { max-width: 1180px; padding-top: 1.4rem; }
        h1, h2, h3 { letter-spacing: -0.02em; }
        [data-testid="stDecoration"] { display: none; }
        .hero { margin-bottom: 0.4rem; }
        .eyebrow {
            color: #0e6b62;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            margin: 0 0 0.35rem 0;
        }
        .hero h1 { margin: 0; font-size: 2.15rem; line-height: 1.15; color: #1c2421; }
        .lede { color: #4d5854; font-size: 1.05rem; max-width: 42rem; margin: 0.55rem 0 0.2rem 0; }
        .result {
            border: 1px solid #e4ddd2;
            border-radius: 16px;
            padding: 1.05rem 1.15rem 1rem;
            background: #fffdf9;
            margin-bottom: 0.8rem;
        }
        .result.ok { border-color: #b7d7cd; background: #f3faf7; }
        .result.no { border-color: #e7cfcb; background: #fdf7f6; }
        .result h2 { margin: 0.1rem 0 0.35rem 0; font-size: 1.7rem; }
        .result.ok h2 { color: #0e6b62; }
        .result.no h2 { color: #8d3b32; }
        .bar { height: 10px; border-radius: 99px; background: #ece7df; overflow: hidden; margin: 0.45rem 0; }
        .bar span { display: block; height: 100%; border-radius: 99px; }
        .result.ok .bar span { background: #0e6b62; }
        .result.no .bar span { background: #8d3b32; }
        .quiet { color: #5c6763; font-size: 0.95rem; }
        .calc {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.6rem;
            margin: 0.2rem 0 0.8rem 0;
        }
        .calc div {
            background: #fffdf9;
            border: 1px solid #e4ddd2;
            border-radius: 12px;
            padding: 0.7rem 0.8rem;
        }
        .calc strong { display: block; font-size: 1.05rem; color: #1c2421; }
        .section-label {
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #6d6458;
            margin: 0.8rem 0 0.2rem 0;
        }
        .section-head { margin: 0.2rem 0 0.8rem 0; }
        .section-head h2 { margin: 0; font-size: 1.55rem; color: #1c2421; }
        .section-head p { color: #4d5854; max-width: 46rem; margin: 0.4rem 0 0 0; }
        .matrix { width: 100%; border-collapse: collapse; margin: 0.4rem 0 0.8rem 0; }
        .matrix th, .matrix td {
            border: 1px solid #e4ddd2;
            padding: 0.7rem 0.75rem;
            text-align: center;
            vertical-align: middle;
        }
        .matrix th { background: #f7f4ee; color: #3e4744; font-weight: 600; }
        .matrix td strong { display: block; font-size: 1.25rem; color: #1c2421; }
        .matrix td span { color: #5c6763; font-size: 0.85rem; }
        .matrix td.hit { background: #f3faf7; }
        .matrix td.error { background: #fdf7f6; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown('<p class="eyebrow">Analista Groq</p>', unsafe_allow_html=True)
        st.caption("Cuenta olga.karles@gmail.com. La clave queda en esta sesión del navegador y no se guarda en GitHub.")
        with st.form("conexion"):
            api_key = st.text_input("Clave API", type="password", placeholder="gsk_…")
            connect_clicked = st.form_submit_button("Conectar", use_container_width=True)
        if connect_clicked:
            if api_key.strip():
                connect(api_key.strip())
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
            st.info("Sin conectar, la estimación funciona igual. El comentario del analista espera la clave.")


def _count(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _movement(current: int, baseline: int, name: str) -> str:
    diff = current - baseline
    if diff == 0:
        return f"{name} no cambia"
    direction = "sube" if diff > 0 else "baja"
    return f"{name} {direction} en {_count(abs(diff))}"


def render_statistics() -> float:
    st.markdown(
        """
        <div class="section-head">
          <p class="eyebrow">Sección 1</p>
          <h2>Estadísticos y errores</h2>
          <p>Estas cifras salen de las 6.000 solicitudes de prueba. El ROC-AUC no depende del umbral: mide si el modelo ordena bien las probabilidades. La exactitud, el F1 y la matriz sí cambian con el umbral que elijas.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    roc_auc = CARD["metrics"]["roc_auc"]
    auc_col, note_col = st.columns([0.35, 0.65])
    auc_col.metric("ROC-AUC", f"{roc_auc:.3f}")
    note_col.caption(
        f"Modelo: {CARD['model_name']}. En el umbral 0,5 de la ficha, "
        f"la exactitud es {_percent(BASE_REPORT['accuracy'])} y el F1 ponderado es {BASE_REPORT['f1_weighted']:.3f}."
    )
    threshold = st.slider(
        "Umbral de decisión",
        min_value=0.01,
        max_value=0.99,
        value=0.50,
        step=0.01,
        format="%.2f",
        key="decision_threshold",
        help=(
            "Probabilidad mínima para predecir que la solicitud se aprobaría. "
            "Subirlo reduce el Error Tipo I y aumenta el Error Tipo II."
        ),
    )
    report = evaluate_threshold(TEST_LABELS, TEST_PROBABILITIES, threshold)
    st.caption(
        f"Con el umbral en {_percent(threshold)} se predice aprobada si la probabilidad llega a ese valor. "
        "Subirlo aprueba menos casos: baja el Error Tipo I y sube el Error Tipo II. Bajarlo hace lo contrario."
    )

    accuracy_col, f1_col, f1_pos_col = st.columns(3)
    accuracy_col.metric("Exactitud", _percent(report["accuracy"]))
    f1_col.metric("F1 ponderado", f"{report['f1_weighted']:.3f}")
    f1_pos_col.metric("F1 de aprobadas", f"{report['f1_approved']:.3f}")

    type_i, type_ii = st.columns(2)
    with type_i:
        st.markdown("**Error Tipo I · falso positivo**")
        st.markdown(
            "El modelo aprueba una solicitud que en la prueba no fue aprobada. "
            "Es el error de dar por buena una solicitud que el archivo rechazó."
        )
        count_col, rate_col = st.columns(2)
        count_col.metric("Casos", _count(report["fp"]))
        rate_col.metric("Tasa", _percent(report["type_i_rate"]))
        st.caption(
            f"La tasa es esos casos entre las {_count(report['actual_negative'])} solicitudes realmente no aprobadas."
        )
    with type_ii:
        st.markdown("**Error Tipo II · falso negativo**")
        st.markdown(
            "El modelo rechaza una solicitud que en la prueba sí fue aprobada. "
            "Es el error de dejar fuera una solicitud que el archivo aceptó."
        )
        count_col, rate_col = st.columns(2)
        count_col.metric("Casos", _count(report["fn"]))
        rate_col.metric("Tasa", _percent(report["type_ii_rate"]))
        st.caption(
            f"La tasa es esos casos entre las {_count(report['actual_positive'])} solicitudes realmente aprobadas."
        )

    hits_col, errors_col, error_rate_col = st.columns(3)
    hits_col.metric("Aciertos", _count(report["hits"]))
    errors_col.metric("Errores", _count(report["errors"]))
    error_rate_col.metric("Tasa de error", _percent(report["error_rate"]))
    st.caption(
        f"Aciertos = verdaderos negativos + verdaderos positivos "
        f"({_count(report['tn'])} + {_count(report['tp'])}). "
        f"Errores = Tipo I + Tipo II ({_count(report['fp'])} + {_count(report['fn'])}), "
        f"sobre {_count(report['n'])} solicitudes."
    )
    if abs(threshold - 0.5) >= 0.005:
        st.caption(
            "Frente al umbral 0,5: "
            + _movement(report["fp"], BASE_REPORT["fp"], "el Error Tipo I")
            + " y "
            + _movement(report["fn"], BASE_REPORT["fn"], "el Error Tipo II")
            + "."
        )

    st.markdown('<p class="section-label">Matriz de confusión</p>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <table class="matrix">
          <thead>
            <tr>
              <th></th>
              <th>Predicho: no aprobada</th>
              <th>Predicho: aprobada</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>Real: no aprobada</th>
              <td class="hit"><span>Acierto</span><strong>{_count(report["tn"])}</strong></td>
              <td class="error"><span>Error Tipo I</span><strong>{_count(report["fp"])}</strong></td>
            </tr>
            <tr>
              <th>Real: aprobada</th>
              <td class="error"><span>Error Tipo II</span><strong>{_count(report["fn"])}</strong></td>
              <td class="hit"><span>Acierto</span><strong>{_count(report["tp"])}</strong></td>
            </tr>
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"De las solicitudes que el modelo aprueba, {_percent(report['precision_approved'])} sí estaban aprobadas "
        f"(precisión). De las que sí se aprobaron, reconoce {_percent(report['recall_approved'])} "
        f"(sensibilidad). Entre las no aprobadas acierta el {_percent(report['specificity'])} (especificidad)."
    )
    with st.expander("Comparación del notebook, en el umbral 0,5"):
        st.markdown(CARD["selection_rule"])
        for row in CARD["leaderboard"]:
            mark = " · en uso" if row["model"] == CARD["model_name"] else ""
            st.write(f"{row['model']}{mark}: F1 {row['f1_weighted']:.3f} · AUC {row['roc_auc']:.3f}")
        st.caption(
            "SVC figuraba en la lista del notebook. Con 20.000 filas y probabilidades "
            "no termina en un tiempo razonable, y esa celda no se ejecutó sobre Loan.csv."
        )
    return float(threshold)


def render_result(values: dict, result: dict, flags: list[dict]) -> None:
    kind = "ok" if result["prediction"] == 1 else "no"
    width = max(2, min(100, round(result["p_approved"] * 100)))
    st.markdown(
        f"""
        <div class="result {kind}">
          <p class="eyebrow">Resultado del modelo</p>
          <h2>{result["label"]}</h2>
          <p class="quiet">Probabilidad de aprobación {_percent(result["p_approved"])}. Umbral {_percent(result["threshold"])}.</p>
          <div class="bar"><span style="width:{width}%"></span></div>
          <p class="quiet">Probabilidad de la clase predicha: {_percent(result["p_class"])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(local_reading(result))
    calc_left, calc_right = st.columns(2)
    calc_left.metric("Cuota mensual", _money(values["MonthlyLoanPayment"]))
    calc_right.metric("Deuda total / ingreso", _percent(values["TotalDebtToIncomeRatio"]))
    if flags:
        names = ", ".join(LABELS[item["feature"]].lower() for item in flags)
        st.warning(f"Estos datos quedan fuera del rango del archivo: {names}. La estimación en esa zona es más frágil.")

    positive = [item for item in result["contributions"] if item["contribution"] > 0.05][:4]
    negative = [item for item in reversed(result["contributions"]) if item["contribution"] < -0.05][:4]
    toward, against = st.columns(2)
    with toward:
        st.markdown("**Empuja hacia aprobar**")
        if positive:
            for item in positive:
                st.write(f"{LABELS[item['feature']]}: {display_value(item['feature'], item['value'])}")
        else:
            st.caption("Ningún dato destaca a favor.")
    with against:
        st.markdown("**Empuja hacia no aprobar**")
        if negative:
            for item in negative:
                st.write(f"{LABELS[item['feature']]}: {display_value(item['feature'], item['value'])}")
        else:
            st.caption("Ningún dato destaca en contra.")
    st.caption(
        "Cada línea es el efecto de ese dato con los demás fijos. "
        "No es la importancia del dato por sí solo. Las categorías del notebook son códigos, no una escala."
    )


def render_chat(threshold: float) -> None:
    st.markdown('<p class="section-label">Analista</p>', unsafe_allow_html=True)
    if st.session_state.get("commentary_error"):
        st.warning(st.session_state.commentary_error)
        if st.button("Reintentar el comentario", use_container_width=True):
            application = st.session_state.get("application")
            if application:
                result = predict(CARD, application, threshold=threshold)
                st.session_state.result = result
                comment_on_result(application, result, st.session_state.get("flags") or [])
                st.rerun()
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    if not st.session_state.messages:
        st.caption("Aquí aparecen el comentario del resultado y las preguntas sobre la aplicación o el modelo.")
    prompt = st.chat_input("Pregunta sobre el resultado, la aplicación o el modelo")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        try:
            answer = ask_analyst(
                prompt,
                st.session_state.get("case"),
                temperature=0.3,
                threshold=threshold,
            )
        except Exception as error:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"No pude consultar Groq. {error}"}
            )
        else:
            st.session_state.messages.append({"role": "assistant", "content": answer})
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Evaluación de crédito",
        page_icon=":material/account_balance:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "profile_name" not in st.session_state:
        apply_profile("medio")
        st.session_state.profile_label = "Valores medios"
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

    render_sidebar()
    st.markdown(
        """
        <div class="hero">
          <p class="eyebrow">Estudio de riesgo de crédito</p>
          <h1>Evaluación de crédito</h1>
          <p class="lede">Primero mira cómo se equivoca el modelo y elige el umbral. Después evalúa una solicitud con ese mismo corte.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        threshold = render_statistics()
    st.write("")
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="section-head">
              <p class="eyebrow">Sección 2</p>
              <h2>Formulario de la solicitud</h2>
              <p>La clase usa el umbral de {_percent(threshold)} elegido arriba. La probabilidad no cambia con el umbral; cambia el corte a partir del cual cuenta como aprobada.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        form_column, result_column = st.columns([1.12, 0.88], gap="large")
        with form_column:
            profile_label = st.radio(
                "Punto de partida",
                [label for _, label in PROFILES],
                horizontal=True,
                key="profile_label",
                help="Rellena el formulario con el perfil medio, uno que en el archivo suele aprobarse, o uno que suele rechazarse.",
            )
            if PROFILE_BY_LABEL[profile_label] != st.session_state.get("profile_name"):
                apply_profile(PROFILE_BY_LABEL[profile_label])
                st.rerun()

            with st.form("solicitud"):
                st.markdown('<p class="section-label">Capacidad de pago</p>', unsafe_allow_html=True)
                render_fields(CAPACITY_FIELDS)
                st.markdown('<p class="section-label">Crédito</p>', unsafe_allow_html=True)
                render_fields(CREDIT_FIELDS)
                st.caption(
                    "La cuota se calcula con la fórmula de anualidad del archivo, a partir del monto, la tasa y el plazo. "
                    "La deuda total sobre ingreso suma esa cuota a las deudas actuales y la divide entre el ingreso mensual."
                )
                st.markdown('<p class="section-label">Persona e historial</p>', unsafe_allow_html=True)
                render_fields(PERSON_FIELDS)
                st.markdown('<p class="section-label">Resto de la solicitud</p>', unsafe_allow_html=True)
                render_fields(SECONDARY_FIELDS)
                submitted = st.form_submit_button("Evaluar solicitud", use_container_width=True, type="primary")

            if submitted:
                values = build_application()
                result = predict(CARD, values, threshold=threshold)
                flags = outside_training_range(CARD, values)
                st.session_state["application"] = values
                st.session_state.result = result
                st.session_state.flags = flags
                st.session_state.commentary_error = ""
                if st.session_state.get("groq_key"):
                    comment_on_result(values, result, flags)
                else:
                    st.session_state.case = case_for_agent(values, result, flags)
                    st.session_state.commentary_error = (
                        "La estimación está lista. Conecta la clave de Groq para que el analista comente este resultado."
                    )

        with result_column:
            application = st.session_state.get("application")
            live_result = predict(CARD, application, threshold=threshold) if application else None
            if (
                st.session_state.pop("just_connected", False)
                and st.session_state.get("groq_key")
                and application
                and live_result
            ):
                comment_on_result(application, live_result, st.session_state.get("flags") or [])
                st.session_state.result = live_result
            if live_result:
                render_result(application, live_result, st.session_state.get("flags") or [])
                stored = st.session_state.get("result")
                if stored and abs(float(stored["threshold"]) - threshold) > 1e-9:
                    st.caption(
                        "El comentario del analista se hizo con otro umbral. "
                        "Pulsa Evaluar solicitud para actualizarlo."
                    )
            else:
                st.markdown(
                    """
                    <div class="result">
                      <p class="eyebrow">Resultado</p>
                      <h2>Todavía sin evaluar</h2>
                      <p class="quiet">Ajusta la solicitud y pulsa Evaluar. Verás la clase, la probabilidad y los datos que más movieron la estimación.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            render_chat(threshold)


if __name__ == "__main__":
    main()
