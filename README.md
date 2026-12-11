# Curso_IA_EIA_2

Mi clase de la EIA con el profesor Javier Amaya.

## Evaluación de crédito

Aplicación en Streamlit para estimar si una solicitud de crédito quedaría aprobada y comentar ese resultado con un modelo de la cuenta de Groq.

La aplicación va en GitHub Pages, no en Streamlit Community Cloud:

https://olgakarles-lgtm.github.io/Curso_IA_EIA_2/

Para publicarla, en el repositorio abre Settings, Pages, elige Deploy from a branch, la rama `main` y la carpeta `/docs`, y guarda. El sitio queda activo en uno o dos minutos.

GitHub Pages solo entrega archivos estáticos. La página carga Streamlit en el navegador con [stlite](https://github.com/whitphx/stlite). El modelo se calcula en ese mismo navegador. La clave de Groq se escribe en Analista Groq, se usa solo en la sesión y no queda en el repositorio.

### Qué hace

La interfaz tiene cinco secciones, en el menú lateral y en la lista superior:

- Descripción del problema: la respuesta es aprobada o no aprobada, y se explican las variables.
- Estadísticos y análisis exploratorio: descriptivos, distribución, histogramas, categorías, correlación y una muestra.
- Desempeño del modelo: ROC-AUC, F1, exactitud, matriz y umbral para mover el Error Tipo I y el Tipo II.
- Formulario de evaluación de crédito: pide las diez variables de mayor coeficiente y parte de un perfil del archivo para el resto. La cuota sale de la anualidad del monto, la tasa y el plazo. La clase usa el umbral de la sección de desempeño.
- Analista Groq: la clave se escribe ahí, queda solo en la sesión y no se guarda. Al evaluar, el analista recibe los datos y la predicción.

La clave también puede ir en la variable `GROQ_API_KEY` o en `.streamlit/secrets.toml`.

### Modelo

Regresión logística. Es el modelo que el notebook entrena sobre `Loan.csv` y, entre los clasificadores comparados, el de mejor ROC-AUC (0,990 en la prueba). HistGradientBoosting queda 0,007 por encima en F1 ponderado; la diferencia no compensa perder los coeficientes, que son los que permiten explicar cada solicitud.

No se usa `RiskScore`: por sí solo separa las clases y está construido con la decisión. `ApplicationDate` tampoco entra.

El detalle, la comparación y los coeficientes están en `docs/model_card.json`. Para repetir el entrenamiento:

```bash
pip install -r requirements.txt
python scripts/train_model.py
```

### Correr en local

```bash
pip install -r requirements.txt
streamlit run docs/app.py
```

La clave puede ir en la variable `GROQ_API_KEY` o en `.streamlit/secrets.toml`. Groq no publica un modelo predeterminado por cuenta: la aplicación lista los modelos de chat de la clave y elige el de mayor capacidad disponible. Si defines `GROQ_MODEL` con un id que la clave pueda usar, ese tiene prioridad.
