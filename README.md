# Curso_IA_EIA_2

Mi clase de la EIA con el profesor Javier Amaya.

## Evaluación de crédito

Aplicación en Streamlit para estimar si una solicitud de crédito quedaría aprobada y comentar ese resultado con un modelo de la cuenta de Groq.

La aplicación va en GitHub Pages, no en Streamlit Community Cloud:

https://olgakarles-lgtm.github.io/Curso_IA_EIA_2/

Para publicarla, en el repositorio abre Settings, Pages, elige Deploy from a branch, la rama `main` y la carpeta `/docs`, y guarda. El sitio queda activo en uno o dos minutos.

GitHub Pages solo entrega archivos estáticos. La página carga Streamlit en el navegador con [stlite](https://github.com/whitphx/stlite). El modelo se calcula en ese mismo navegador. La clave de Groq se escribe en el formulario de evaluación, se usa solo en la sesión y no queda en el repositorio.

### Qué hace

La interfaz tiene cuatro secciones, en el menú de la izquierda:

- Descripción del problema: capítulos desplegables sobre las variables que la persona escribe, las que se calculan y las que se traen de créditos parecidos. Cada capítulo abre con su gráfico y sigue con una historia en horizontal.
- Estadísticos y análisis exploratorio: una lista para ver la distribución de una variable a la vez. Los descriptivos se eligen de otra lista y salen en barras. Estado civil, vivienda, destino del crédito y situación laboral se eligen de una lista y salen en diagramas de barras. También están la correlación y la muestra. La curva ROC no está en esta sección.
- Desempeño del modelo: la curva ROC queda solo aquí. ROC-AUC, exactitud, F1, la clase real y la predicha, los errores Tipo I y II, los aciertos y la precisión se leen en infografías. La barra de aprobadas y no aprobadas usa dos colores y muestra las cantidades. Los nombres de los ejes van en texto oscuro, sin fondo oscuro. El umbral mueve el Error Tipo I y el Tipo II. Es el mismo umbral del formulario.
- Formulario de evaluación de crédito: arriba se elige el umbral para ser seleccionado. Los campos de todas las secciones comparten la misma rejilla y los cajones de ingreso quedan a la misma altura. Debajo del último bloque, una sección desplegable guarda el infográfico de cómo se escribe, qué se calcula, los límites y cómo se guarda. Los números empiezan en 0 y las categorías en blanco. El resultado del modelo queda debajo del formulario, una sola vez y en forma gráfica: probabilidad frente al umbral, cifras calculadas y barras de lo que mueve la clase. Más abajo, el analista Groq recibe solo los datos y la predicción de la solicitud recién evaluada. Cada evaluación borra el comentario anterior. La clave queda solo en la sesión.

La clave también puede ir en la variable `GROQ_API_KEY` o en `.streamlit/secrets.toml`.

### Modelo

Regresión logística con las variables independientes que la persona puede escribir: numéricas y categóricas (estado civil, estudios, situación laboral, vivienda y destino del crédito). `LoanApproved` es la respuesta. En la prueba de 6.000 solicitudes el ROC-AUC queda en 0,970, la exactitud en 90,2 % y el F1 ponderado en 0,905. En el umbral 0,5 la matriz es 4.122 verdaderos negativos, 444 errores de tipo I, 145 errores de tipo II y 1.289 verdaderos positivos.

El ingreso mensual se calcula como ingreso anual / 12. La deuda actual sobre ingreso se calcula como deudas mensuales / ingreso mensual. La tasa y el puntaje se copian de créditos parecidos y no entran al modelo. Tampoco entra la experiencia, porque se mueve casi igual que la edad. No se usa `RiskScore`: por sí solo separa las clases y está construido con la decisión. `ApplicationDate` tampoco entra.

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
