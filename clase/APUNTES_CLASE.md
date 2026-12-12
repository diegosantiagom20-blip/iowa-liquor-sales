# Apuntes del curso: qué vimos en clase y cómo se aplica al proyecto

Material del curso *Aprendizaje de máquina - estadístico* (ITAM, otoño 2026, prof. Braulio Piña Amaros), copiado a `clase/` para tenerlo a la mano al probar algoritmos en el proyecto de Bacardi. Este documento resume la teoría de los notebooks y de las notas, y dice qué parte sirve en cada bloque del proyecto (B pronóstico, C tiendas en riesgo, D caso de negocio).

## 1. Qué se hizo

1. Se tomó el material del zip del repositorio del curso (`AE_ML_ITAM_fall26-main`).
2. Se copió a `clase/`:
   - `README_curso.md`: el README del curso (temario, tareas, evaluación, proyecto final).
   - `codigo/`: los 19 notebooks de clase, sin modificar.
   - `tareas/`: las tareas 1 a 14 en PDF.
   - `notas/`: `proyeto_final.pdf` (lineamientos del proyecto), `GBM_slides.pdf` y `Temario_y_evaluación.pdf`.
3. **No se copió `notas/notas_completas.pdf`** (las notas del curso, ~220 páginas). Pesa 60 MB y el repo no admite archivos de más de 20 MB (`AGENTS.md`, HANDOFF §4.10). Quien lo necesite lo tiene en el zip del curso.
4. Se leyeron los 19 notebooks completos y, de las notas, las secciones que más pesan en el proyecto: Data Leakage (2.10), No Free Lunch (4.5), confiabilidad de predicciones y Conformal Prediction (4.7) y buenas prácticas (4.8: variables temporales, selección e importancia de variables, elasticidades locales).

**Regla del profesor:** no modificar los notebooks originales. Para experimentar, copiar el notebook con otro nombre (por ejemplo `09_validacion_miranda.ipynb`) o trabajar fuera de `clase/`.

## 2. Mapa del material

| Notebook | Tema | Tarea | Dónde sirve en el proyecto |
|---|---|---|---|
| 01 | Flujo de ML: split, ajuste, métricas, residuos, baseline | 1 | Estructura de B y C |
| 02 | Regresión lineal, `statsmodels`, intervalos de confianza y de predicción | 2–3 | B (regresión con calendario), intervalos |
| 03 | Generalización, overfitting, sesgo-varianza, curvas de aprendizaje | 4 | Diagnóstico de todos los modelos |
| 04 | Ridge, escalamiento, `Pipeline` | 4 | C (logística regularizada) |
| 05 | Ingeniería de variables, `ColumnTransformer`, leakage | 5 | C1 (panel tienda-periodo) |
| 06 | KNN para regresión | 6 | Poco uso: no extrapola |
| 07 | Métricas de regresión (MAE, RMSE, MAPE, R²) y selección | 7 | B3 (métricas del pronóstico) |
| 08 | Árboles de regresión, poda, importancia | 6 | C2 (árbol explicable) |
| 09 | Validación cruzada, Grid/Randomized Search | 7 | B3 y C3, **adaptado a tiempo** |
| 10 | Logística, umbral, matriz de confusión, ROC, PR, multiclase | 8 | C2 y C3 (núcleo de C) |
| 11 | SVM y kernels | 9 | Opcional en C |
| 12 | KNN y árboles para clasificación, Gini y entropía | 9 | C2 |
| 13 | PCA | 10 | Opcional: resumir variables de tienda |
| 14 | K-Means, codo, Silhouette | 11 | Opcional: segmentar tiendas |
| 15 | DBSCAN | 12–13 | Opcional: tiendas atípicas |
| 16 | Random Forest y Gradient Boosting | 14 | C2 (RF / HistGradientBoosting) |
| 17 | MLP con Keras | — | No necesario |
| 18 | Intervalos, calibración, Conformal Prediction | — | B4 (intervalos de 2027) y C3 (calibración) |
| 19 | Equidad y sesgos | — | Limitaciones del reporte |

## 3. Lo que aprendí, por tema

### 3.1 El flujo base (notebooks 01–02)
- Siempre el mismo esqueleto: datos → exploración → separar → ajustar → predecir → evaluar → interpretar.
- **Todo modelo se compara contra un baseline.** En regresión, la media de entrenamiento (`DummyRegressor`); en clasificación, la clase más frecuente. Si el modelo no le gana claramente, no sirve.
- Residuo = real − predicho. Positivo: el modelo subestimó. Los residuos deben verse sin estructura alrededor de cero.
- `scikit-learn` sirve para predecir; `statsmodels` añade errores estándar, valores p e intervalos.
- **Intervalo de confianza** (incertidumbre de la media esperada) contra **intervalo de predicción** (incertidumbre de una observación nueva). El de predicción es más ancho, y es el que necesitamos para la venta de 2027.
- Un valor p chico no prueba causalidad ni importancia práctica.

### 3.2 Generalización (notebooks 03–04)
- Ajuste no es generalización. **Underfitting:** error alto en train y en validación. **Overfitting:** train muy bajo y validación mucho peor.
- Sesgo-varianza: los modelos rígidos se equivocan de forma sistemática; los flexibles cambian mucho de muestra a muestra. Además existe ruido irreducible.
- **Ridge** minimiza RSS + α·Σβ². Contrae los coeficientes pero no los hace cero (Lasso sí). Requiere escalar, y el escalador va dentro de un `Pipeline`. Ayuda sobre todo cuando hay colinealidad.
- Los coeficientes de variables estandarizadas no se leen en unidades originales.

### 3.3 Ingeniería de variables (notebook 05, notas 2.8–2.10 y 4.8.1)
- Las transformaciones que *estiman* algo (media, desviación, mínimo, máximo, imputación) se aprenden **solo con entrenamiento**. Las determinísticas (log, cocientes, interacciones fijas) pueden aplicarse en cualquier momento.
- One-Hot con `handle_unknown="ignore"` para categorías nuevas (por ejemplo, una tienda de un canal nuevo).
- Log para variables asimétricas que cambian en proporción (ventas, ingreso). Revisar ceros antes.
- **Variables temporales (notas 4.8.1):** mes, trimestre, días festivos, rezagos y_{t−1}, …, y_{t−k}, y medias móviles. Es exactamente lo que pide B1.
- **Data Leakage (notas 2.10):** existe cuando el modelo usa información que no tendría al momento de predecir. La forma más segura de evitarlo es reproducir en el entrenamiento el mismo flujo de información que habrá en producción. Un desempeño sospechosamente alto es la señal típica.

### 3.4 Modelos no paramétricos (notebooks 06, 08, 12)
- **KNN** promedia (regresión) o vota (clasificación) entre los k vecinos. k chico da alta varianza y k grande, alto sesgo. Necesita escalar y sufre con muchas dimensiones (maldición de la dimensionalidad).
- **Árboles:** predicen constantes por hoja, así que la función es escalonada. Se controlan con `max_depth`, `min_samples_leaf` y `ccp_alpha`. No necesitan escalar. La importancia por impureza no es causal y favorece a variables con muchos cortes.
- **Clave para el proyecto: ni KNN ni los árboles extrapolan.** Fuera del rango visto, repiten el valor de los vecinos o de la hoja extrema. Una serie con tendencia a la baja, como la de Bacardi, no se pronostica bien con ellos en niveles.

### 3.5 Evaluación y selección (notebooks 07 y 09)
- MAE: el error típico, en unidades. RMSE: castiga los errores grandes. MAPE: porcentual, pero **inestable cuando y está cerca de cero**. R² puede ser negativo.
- Métricas distintas pueden ordenar los modelos de forma distinta. La métrica se elige según el costo del error en el negocio.
- Train / validación / test: el test se usa **una sola vez**. Revisarlo varias veces termina ajustando las decisiones a él.
- K-Fold da una media y una desviación entre folds; reportar ambas. Grid Search revisa todas las combinaciones y Randomized Search una muestra.
- El preprocesamiento va dentro del pipeline para que cada fold lo reajuste.
- Para elegir un modelo no basta el menor RMSE: también cuentan la estabilidad, la interpretabilidad, la capacidad de extrapolar y el costo de mantenerlo.

### 3.6 Clasificación (notebooks 10–12)
- La logística modela P(Y=1|X). La clase sale de un **umbral**, y 0.5 no es obligatorio: se elige con los costos de un falso positivo y un falso negativo, y sin usar el test.
- Con desbalance, accuracy engaña. Hay que ver precision, recall, F1 y la **curva Precision-Recall**. ROC-AUC mide la capacidad de ordenar, no aciertos.
- Log Loss evalúa la calidad de las probabilidades. Una probabilidad de 0.9 no está calibrada por sí sola.
- Split estratificado (`stratify=y`) para conservar la proporción de clases.
- Multiclase: Softmax; promedios macro, micro y weighted (weighted lo dominan las clases grandes).
- SVM: margen máximo; C controla la tolerancia a errores y γ (RBF) el alcance de cada punto. Requiere escalar y es costosa con muestras grandes.
- En los árboles de clasificación, las probabilidades salen de proporciones en la hoja: en hojas chicas son extremas e inestables.

### 3.7 No supervisado (notebooks 13–15)
- **PCA:** direcciones ortogonales de máxima varianza. Hay que estandarizar antes, se ajusta solo con train y no usa la variable objetivo, así que las primeras componentes no son necesariamente las más predictivas.
- **K-Means:** minimiza distancias cuadráticas a los centroides. Elegir K con el codo y Silhouette (sin tomarlos como regla automática). Usar `n_init>1`; supone grupos esféricos de densidad parecida.
- **DBSCAN:** clusters por densidad (`eps`, `min_samples`). No necesita K y marca el ruido como atípico, pero es sensible a `eps`.

### 3.8 Ensambles (notebook 16 y `GBM_slides.pdf`)
- **Random Forest:** muchos árboles con bootstrap y subconjuntos de variables, promediados. Reduce varianza y da una estimación OOB. Es un buen modelo base para datos tabulares.
- **Gradient Boosting:** árboles en secuencia, cada uno ajustado al gradiente negativo (los pseudo-residuos) del ensamble anterior. En clasificación trabaja en log-odds y al final aplica la sigmoide. Es más sensible a `learning_rate`, `n_estimators` y la profundidad.
- **Permutation importance:** es agnóstica al modelo, pero se reparte entre variables correlacionadas.

### 3.9 No Free Lunch (notas 4.5)
No existe un algoritmo mejor en todos los problemas. La pregunta correcta es "¿cuál es mejor **para este problema**?", y se contesta con validación. Sirve como argumento en el reporte para justificar por qué se compararon varios modelos.

### 3.10 Confiabilidad de predicciones (notebook 18, notas 4.7)
- Un intervalo está **calibrado** si su cobertura observada se parece a la nominal: un intervalo al 90% debe contener cerca del 90% de los valores futuros.
- **Split Conformal:** se entrena con train y se calculan los scores |y − ŷ| en un conjunto de calibración. Se toma su cuantil q = cuantil de orden ⌈(n+1)(1−α)⌉/n, y el intervalo es ŷ ± q. Funciona con cualquier modelo y no requiere normalidad.
- **Pero exige intercambiabilidad:** que calibración y datos nuevos vengan del mismo mecanismo. Las notas advierten que los cambios temporales rompen ese supuesto.
- En clasificación, Platt scaling calibra las probabilidades.

### 3.11 Interpretación y buenas prácticas (notas 4.8)
- Selección de variables: hay métodos filtro, wrapper y embebidos (Lasso, árboles).
- **Elasticidades locales (4.8.4):** ε_j(x) = (∂f/∂x_j)·(x_j/f(x)). Se estiman con diferencias centrales usando solo `predict`, así que sirven para cualquier modelo. Responden "¿cómo cambia la predicción?" y **no** "¿qué pasaría si interviniéramos?" (eso es causal).
- La importancia de una variable no implica causalidad. Las notas lo repiten varias veces.

### 3.12 Equidad (notebook 19)
- Métricas de equidad: Demographic Parity, Equal Opportunity y Equalized Odds. No siempre pueden cumplirse a la vez.
- Fuentes de sesgo: histórico, de representación, de medición, de **selección**, variables proxy y de despliegue.

## 4. Cómo se traduce al proyecto

### Bloque B: pronóstico 2027
- **La validación aleatoria del curso no aplica tal cual.** Los notebooks usan `train_test_split` y `KFold` con barajado porque los datos son i.i.d. Una serie mensual no lo es: barajar mete el futuro en el entrenamiento (el leakage por "información futura" de las notas 2.10). El origen móvil de HANDOFF B3 es la versión temporal de la validación cruzada del notebook 09 (equivale a `TimeSeriesSplit`).
- **Baseline:** el ingenuo estacional cumple el papel del `DummyRegressor`, y MASE mide directamente cuánto le gana el modelo.
- **Métricas:** MAPE es razonable en la serie agregada (Bacardi vende millones de dólares al año, lejos de cero), pero no por tienda. RMSE y MAE en dólares y litros.
- **Árboles y ensambles no extrapolan:** si se prueban en B, conviene que modelen la serie desestacionalizada o en diferencias, o los residuos de una tendencia, no el nivel. Esto apoya la elección de Holt-Winters y SARIMA como alcance mínimo.
- **Intervalos de 2027:** el `get_prediction().summary_frame()` de `statsmodels` (notebook 02) da intervalos de predicción para la regresión. Para un intervalo conformal, la calibración no puede ser aleatoria. Hay que usar los errores de los orígenes móviles (2023, 2024, 2025) como scores y decir en el reporte que la intercambiabilidad es solo aproximada, porque la serie tiene tendencia. Revisar la cobertura de los años de prueba (calibración, notebook 18).
- **Log o niveles:** el notebook 05 justifica el log cuando los cambios son proporcionales, como en las ventas.

### Bloque C: tiendas en riesgo
- Es una clasificación binaria desbalanceada, el caso típico del notebook 10. Métricas: PR-AUC antes que accuracy; precisión en el top 100 y el top 300 como umbral de negocio, y curva de calibración.
- **Leakage:** el panel tienda-periodo se parece al ejemplo de la cancelación de tarjeta de las notas. Ninguna variable puede venir de *t+1*. La misma tienda aparece en varios periodos, así que el split debe ser por tiempo, nunca aleatorio por fila (el caso del "mismo cliente en train y test" de las notas 2.10).
- `Pipeline` + `ColumnTransformer`: el escalador y el One-Hot (canal, condado) se ajustan solo con los periodos de entrenamiento.
- Logística con L1 para seleccionar variables (Lasso, notas 4.8.2). Árbol con `max_depth` ≤ 4 para dar reglas explicables. RF y HistGradientBoosting para el desempeño. Comparar todos con el mismo split.
- El umbral se elige con los periodos de validación y con la capacidad comercial (cuántas tiendas se pueden visitar), no con 0.5 ni con el test.
- Interpretación: permutation importance y coeficientes estandarizados, siempre con la nota de que no son causales.
- **Opcional:** K-Means o DBSCAN sobre los perfiles de tienda (tamaño, share, mix de formatos, canal) para describir segmentos de riesgo; PCA para resumir el mix de formatos.

### Bloque D: caso de negocio
- Las elasticidades locales (notas 4.8.4) pueden dar la sensibilidad del modelo a una palanca, por ejemplo la elasticidad del riesgo respecto al share de minis. En el caso de negocio deben presentarse como sensibilidad del modelo, no como efecto causal.
- Elegir modelos y métricas según el costo del error en el negocio es justo lo que pide el profesor ("la selección de modelos deberá responder a las características del problema y no únicamente a su complejidad técnica").

### Reporte: limitaciones
- Sesgo de selección: son ventas del estado a tiendas (sell-in), no al consumidor; sin bares ni restaurantes; solo Iowa.
- Sesgo de representación: las tiendas chicas o nuevas tienen poca historia, así que sus probabilidades de riesgo son menos confiables.
- La importancia de variables y las elasticidades no son causales.

## 5. Lista de errores para revisar nuestro código

Junta los "errores frecuentes" que se repiten en los notebooks:

- [ ] ¿Algún escalador, imputador, PCA o selector se ajustó antes de separar los datos?
- [ ] ¿El test (o el último año de prueba) se usó más de una vez para tomar decisiones?
- [ ] ¿Todos los modelos se comparan sobre los mismos cortes?
- [ ] ¿Hay baseline y el modelo le gana?
- [ ] ¿Se reporta la variabilidad entre cortes, no solo el promedio?
- [ ] ¿Algún modelo de árboles o KNN tiene que extrapolar una tendencia?
- [ ] ¿Se usa MAPE donde y puede valer casi cero?
- [ ] ¿El umbral de clasificación se eligió con validación y criterio de negocio?
- [ ] ¿Se revisaron los errores más grandes, no solo la métrica agregada?
- [ ] ¿Las semillas están fijas (`random_state=42`)?
- [ ] ¿Alguna afirmación de importancia o elasticidad se presenta como causal?

## 6. Cómo usar este material para probar algoritmos

- Los notebooks traen funciones listas para copiar: `evaluate_regression` (01), las comparaciones de modelos con `cross_validate` (09), las fronteras de decisión (11–12) y el cálculo del cuantil conformal (18).
- Para probar un algoritmo con los datos del proyecto, se copia el notebook del tema y se sustituyen los datos sintéticos (`make_regression`, `make_classification`, `make_moons`) por las tablas de `data/` (ver "Cómo arrancar" en el `README.md` del repo). Después se cambia el split aleatorio por uno temporal.
- El código definitivo va en `src/b_pronostico/` y `src/c_riesgo/`, según HANDOFF §3; los notebooks son solo para experimentar.
