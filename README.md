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

- Descripción del problema: capítulos desplegables sobre las trece variables del diagrama. Cada capítulo abre con su gráfico y sigue con una historia en horizontal.
- Estadísticos y análisis exploratorio: una lista para ver la distribución de una variable del diagrama a la vez, descriptivos de las doce predictoras y la correlación. La curva ROC no está en esta sección.
- Desempeño del modelo: la curva ROC queda solo aquí, junto con ROC-AUC, F1, exactitud, matriz y umbral para mover el Error Tipo I y el Tipo II. Todo sale del modelo de esas variables.
- Formulario de evaluación de crédito: pide las doce predictoras del diagrama, empieza en cero y muestra la unidad en cada título. Evaluar rechaza valores fuera de un rango realista. La decimotercera variable es la respuesta. La clase usa el umbral de la sección de desempeño.
- Analista Groq: la clave se escribe ahí, queda solo en la sesión y no se guarda. Al evaluar, el analista recibe los datos y la predicción.

La clave también puede ir en la variable `GROQ_API_KEY` o en `.streamlit/secrets.toml`.

### Modelo

Regresión logística entrenada solo con las doce predictoras del diagrama de correlación. `LoanApproved` es la decimotercera variable de ese diagrama y es la respuesta. En la prueba de 6.000 solicitudes el ROC-AUC queda en 0,977.

No se usa `RiskScore`: por sí solo separa las clases y está construido con la decisión. `ApplicationDate` tampoco entra. El resto de columnas del archivo queda fuera porque no está en el diagrama.

El detalle y los coeficientes están en `docs/model_card.json`. Para repetir el entrenamiento de este modelo:

```bash
pip install -r requirements.txt
python scripts/fit_reduced_model.py
```

### Correr en local

```bash
pip install -r requirements.txt
streamlit run docs/app.py
```

La clave puede ir en la variable `GROQ_API_KEY` o en `.streamlit/secrets.toml`. Groq no publica un modelo predeterminado por cuenta: la aplicación lista los modelos de chat de la clave y elige el de mayor capacidad disponible. Si defines `GROQ_MODEL` con un id que la clave pueda usar, ese tiene prioridad.
