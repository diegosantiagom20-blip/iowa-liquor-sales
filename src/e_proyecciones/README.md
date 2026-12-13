# Parte 3: proyecciones a 2030 (mercado, tequila, whisky y vodka)

**Alcance acordado con el equipo (13 de diciembre):**
- De la lista de la parte 3 de `PLAN.md` solo se hacen **el mercado, el tequila, el whisky y el vodka**. El ron, sus líneas, sus formatos y las marcas quedan fuera; el código acepta más series si se agregan a `SERIES` en `series.py`.
- No se usan modelos de series de tiempo (ARIMA, ETS, GARCH): se usan **modelos de aprendizaje de máquina con variables temporales**.

## En una frase

**Ningún modelo le gana claramente a repetir el último año**, así que la proyección central es el baseline (repetir los últimos 12 meses), con un intervalo conformal por serie. Los modelos de ML se usan para dos escenarios: "si crece al ritmo de 2012–2026" y "si crece al ritmo desde 2022".

## Cómo se corre

Desde la raíz del repo, en este orden (unos 40 s en total):

```bash
python3 src/e_proyecciones/validacion.py                # validación en litros      -> reports/e_validacion_*.csv
python3 src/e_proyecciones/validacion.py venta_usd      # validación en dólares     -> reports/e_validacion_*_venta_usd.csv
python3 src/e_proyecciones/proyeccion.py                # proyección 2026–2030      -> data/proyecciones_2030.parquet
python3 src/e_proyecciones/proyeccion.py venta_usd      # proyección en dólares (solo CSV)
python3 src/e_proyecciones/graficas.py                  # reporte                   -> reports/e_proyecciones.html
python3 -m pytest tests/test_e_proyecciones.py
```

Opcionales (análisis de sensibilidad, no cambian las salidas oficiales):

```bash
python3 src/e_proyecciones/variantes_pandemia.py        # variantes de la indicadora de pandemia (~45 s)
python3 src/e_proyecciones/comparar_modelos.py          # 14 modelos de regresión del temario (~30 s)
```

## Datos

- `series.py` suma `data/iowa_mensual_marca.parquet` por mes:
  - mercado = todas las familias;
  - tequila = `Tequila/Mezcal`;
  - whisky = `Whisky`;
  - vodka = `Vodka`.
- Son 178 meses (enero de 2012 a octubre de 2026), sin huecos y sin interpolar.
- **Se modela la serie mensual y se suma por año.** Con datos anuales habría 14 puntos por serie; con meses hay 178, y se aprovechan enero–octubre de 2026. El total de 2026 = enero–octubre reales + noviembre–diciembre proyectados.
- **Ojo:** más meses no son más información sobre la tendencia de 5 años. Esa información la dan los años (14) y los cortes de validación (8). Por eso no ayuda pasar a datos semanales (además, `data/` solo trae tablas mensuales).
- Variable principal: litros (`PLAN.md`). Los dólares, como segunda vista.

## Variables temporales

| Variable | Qué captura | En qué modelos |
|---|---|---|
| `t` (meses desde enero de 2012) | tendencia | ridge_tendencia |
| `t_post` = meses desde enero de 2022 (0 antes) | quiebre de tendencia después de la pandemia | ridge_tendencia, escenario reciente |
| indicadoras de mes (enero = referencia) | estacionalidad | ridge_tendencia |
| `pandemia` (marzo de 2020 a diciembre de 2021, como en el bloque B) | el brinco de la pandemia | ridge_tendencia |
| `g12_<serie>`: crecimiento interanual de hace 12 meses de cada una de las 4 series | rezagos propios y cruzados (la idea del VAR) | ridge_var, gbm_var |
| `cambio_pandemia` = pandemia(t) − pandemia(t−12) | la pandemia como cambio de nivel temporal: +1 al entrar, −1 al salir | ridge_var, gbm_var |
| `cambio_dias` = log(días hábiles de t / días hábiles de t−12) | calendario: el estado surte en días hábiles | ridge_var, gbm_var |
| `post` (1 desde enero de 2022) | régimen después de la pandemia | ridge_var, gbm_var, escenario reciente |

Las variables de calendario y de pandemia se conocen a futuro. Los rezagos de 12 meses son reales mientras caen antes del corte y, después, son la proyección del año anterior.

## Modelos

1. **Baseline (`ingenuo`):** repetir los últimos 12 meses observados, mes a mes. En la validación (cortes en diciembre) es "repetir el último año". En la proyección final repite noviembre de 2025 a octubre de 2026, que ya trae la caída de 2026.
2. **`ridge_tendencia`:** una regresión Ridge por serie sobre log(litros) con tendencia, mes, días hábiles y pandemia. Es el modelo que proponía `PLAN.md`.
3. **`ridge_var`: Ridge sobre crecimientos, con la idea de un VAR.**
   - **Qué se predice:** el crecimiento interanual g<sub>i,t</sub> = log y<sub>i,t</sub> − log y<sub>i,t−12</sub> de cada serie.
   - **Con qué:** el crecimiento de hace 12 meses de las cuatro series, más `cambio_pandemia` y `cambio_dias`. Es una ecuación por serie con los mismos regresores, como un VAR(1) en el rezago estacional.
   - **Cómo se estima:** con Ridge en lugar de mínimos cuadrados. El alfa se elige con `GridSearchCV` y `TimeSeriesSplit` solo con los meses de entrenamiento.
   - **Cómo se proyecta:** de forma recursiva, por bloques de 12 meses; el nivel sale de y<sub>t</sub> = y<sub>t−12</sub> · exp(ĝ<sub>t</sub>).
   - **Lo que quedó en realidad:** Ridge eligió alfas de 32 a 100 y dejó los rezagos casi en cero (el más grande mide 0.022 en unidades estandarizadas; `reports/e_coeficientes_var.csv`). Con 14 años, el crecimiento de una categoría no anticipa el de otra ni el propio. **El modelo es "crecer al ritmo promedio del entrenamiento" (el intercepto) más pandemia y calendario.** No hay que venderlo como un VAR que encontró relaciones entre series: la idea del VAR solo dejó la estructura (modelar crecimientos y proyectar de forma recursiva).
4. **`gbm_var`:** las mismas variables con `HistGradientBoostingRegressor` (`max_depth=3`, `learning_rate=0.05`, `max_iter=300`, `min_samples_leaf=20`, `random_state=42`). Es un solo modelo para las 4 series (panel). Modela crecimientos porque los árboles no extrapolan tendencias (notebook 08). LightGBM se probó aparte, en la comparación de abajo.
5. **`ensamble`:** el promedio de `ingenuo` y `ridge_var`, es decir, "crecer a la mitad del ritmo promedio". Se agregó después de ver la validación (se probaron los 15 promedios posibles), así que sus métricas son optimistas. Queda en las tablas de validación y no se usa para proyectar.

### Comparación con todos los modelos de regresión del temario

`comparar_modelos.py` (`reports/e_comparacion_modelos.csv` y `_detalle.csv`) prueba cada modelo de regresión del curso en el mismo marco que `gbm_var`: un panel con las 4 series, el crecimiento interanual como variable objetivo, las mismas variables y la proyección recursiva. Se usa ese marco porque KNN, árboles, SVR y redes no extrapolan niveles.
- **Hiperparámetros:** se eligen con `GridSearchCV` y una validación temporal dentro del entrenamiento de cada corte (`cv_por_meses`: los últimos 3 bloques de 12 meses, partidos por mes, para que las 4 series de un mes queden del mismo lado).
- **KNN en niveles:** se agrega aparte. Los vecinos de un mes futuro son ese mismo mes en los últimos k años, así que con k = 1 es el baseline y con k > 1 es un baseline suavizado.

| Modelo (notebook) | MAPE 1 año | MAPE 3 años | MAPE 5 años | MAPE 1 año, cortes desde 2020 | MAPE 5 años, cortes desde 2020 | ¿Cumple la regla? |
|---|---|---|---|---|---|---|
| **Baseline: repetir el último año** | 4.17 | 9.68 | **13.37** | **3.52** | **11.54** | — |
| KNN en niveles (06) | 4.25 | 9.76 | 13.37 | 3.64 | 11.54 | no |
| Regresión lineal (02) | 3.68 | 8.86 | 13.95 | 4.39 | 14.93 | no |
| PCA + regresión (13) | 3.89 | 9.52 | 14.43 | 4.81 | 16.37 | no |
| Ridge (04) | **3.60** | 8.89 | 14.57 | 4.28 | 15.37 | no |
| Lasso (04) | 3.66 | **8.67** | 15.77 | 4.29 | 16.28 | no |
| Elastic Net (04) | 3.67 | 8.95 | 16.29 | 4.31 | 17.27 | no |
| KNN en crecimientos (06) | 4.04 | 10.52 | 16.59 | 4.90 | 21.32 | no |
| HistGradientBoosting (16) | 4.62 | 11.34 | 17.05 | 5.94 | 22.86 | no |
| LightGBM (16, láminas de GBM) | 4.41 | 10.93 | 17.12 | 5.73 | 21.85 | no |
| Árbol de regresión (08) | 4.99 | 12.31 | 17.14 | 6.43 | 23.13 | no |
| Extra Trees (16) | 4.44 | 10.94 | 17.26 | 5.72 | 21.96 | no |
| SVR con kernel RBF (11) | 4.08 | 10.62 | 17.62 | 5.00 | 21.54 | no |
| Random Forest (16) | 4.65 | 11.39 | 18.41 | 6.07 | 22.88 | no |
| Red neuronal MLP (17) | 7.12 | 18.78 | 31.02 | 8.68 | 66.26 | no |

- **Los lineales son los mejores modelos de ML.** Con todos los cortes le ganan al baseline a 1–3 años, porque de 2012 a 2019 el mercado crecía a un ritmo estable. Desde 2020 pierden en todos los horizontes: aprendieron ese ritmo y el mercado cambió.
- **Los no lineales (árboles, boosting, SVR, KNN y MLP) son peores.** Con 192 a 528 filas de entrenamiento (48 a 132 meses × 4 series, según el corte) aprenden ruido del pasado. La red neuronal se desborda a 5 años porque la recursión acumula su error.
- **KNN en niveles** casi siempre elige k = 1, que es el baseline. Promediar más años no ayuda: con una tendencia, el promedio de varios años se queda más atrás que el último año.
- **Conclusión:** el problema no es la familia de modelos. Ninguna variable que conozcamos anticipa el cambio de tendencia de 2022.

### Escenarios

Son de `ridge_var` y no llevan intervalo: dicen "qué pasa si", no "qué es lo más probable".
- **Ritmo 2012–2026 (`larga`):** se entrena con todo y la pandemia se aísla con su variable.
- **Ritmo desde 2022 (`reciente`):** se agrega la indicadora `post`, y la proyección sigue el crecimiento posterior a enero de 2022.

## Validación

Es temporal y al mismo horizonte que se proyecta. Con un **origen móvil anual**, para cada año de corte T se entrena con los meses hasta diciembre de T y se proyectan los años T+1 a T+5 ya conocidos (hasta 2025). El error es el del total anual.

- **Cortes:** de 2017 a 2024. Hay 8 cortes a 1 año y 4 cortes a 5 años. Para el ritmo reciente solo hay cortes en 2023 y 2024: errores a 1 y 2 años.
- **La unidad es el corte, no el error.** Las 4 series no son independientes: el mercado contiene a las otras tres y sus errores se mueven juntos (correlación de 0.99 entre mercado y whisky). En `reports/e_validacion_vs_baseline.csv` se promedia el error de las 4 series en cada corte y la dispersión se mide entre cortes.
- **Prevención de fuga:**
  - `proyectar()` descarta todo lo posterior al corte antes de ajustar;
  - el escalador y el alfa se ajustan dentro del entrenamiento;
  - `tests/test_e_proyecciones.py` multiplica por 3 los datos posteriores al corte y comprueba que la proyección no cambia, para los 5 modelos.
- **Regla para la proyección central** (`validacion.elegir_central`): un modelo reemplaza al baseline solo si mejora en promedio en **todos** los horizontes, tanto con todos los cortes como con los de 2020 en adelante. Si ninguno cumple, la central es el baseline.

**MAPE del total anual (litros, las 4 series juntas; `reports/e_validacion_resumen.csv`):**

| Años adelante | Baseline | Ridge tendencia | Ridge crecimientos | GBM crecimientos | Promedio baseline + Ridge |
|---|---|---|---|---|---|
| 1 | 4.17 | 5.17 | 4.09 | 4.21 | 3.86 |
| 3 | 9.68 | 11.12 | 9.96 | 12.12 | 8.77 |
| 5 | 13.37 | 17.15 | 16.32 | 16.68 | 11.36 |

**Mejora contra el baseline en puntos de MAPE, promedio ± desviación entre cortes (`reports/e_validacion_vs_baseline.csv`):**
- **Con todos los cortes:** el mejor es el promedio baseline + Ridge, con +0.3 ± 1.6 a 1 año (8 cortes) y +2.0 ± 5.1 a 5 años (4 cortes). La dispersión es mayor que la mejora. Los demás modelos quedan en cero o en negativo.
- **Con cortes de 2020 en adelante:** ningún modelo le gana al baseline en ningún horizonte. La mejor mejora es −0.6 puntos.
- **Por qué:** el mercado crecía hasta 2019 y desde 2022 cae en litros. Una tendencia aprendida del pasado proyecta de más. Repetir el último año también se equivoca (desde 2020, su MAPE va de 3.5% a 1 año a 11.5% a 5 años), pero menos.
- **Ritmo reciente (2 cortes):** el baseline también gana (MAPE de 3.0% y 5.8% a 1 y 2 años, contra 5.2% y 11.1% del Ridge sobre crecimientos).
- **En dólares** pasa lo mismo con la regla: con todos los cortes los modelos le ganan al baseline con holgura (a 5 años, +10.1 ± 11.1 puntos del Ridge sobre crecimientos), porque el precio por litro sigue subiendo. Con cortes de 2020 en adelante ninguno le gana en todos los horizontes, así que la central en dólares también es el baseline.

### Variantes de la indicadora de pandemia

`variantes_pandemia.py` repite la validación cambiando solo cómo entra la pandemia (`reports/e_variantes_pandemia.csv`). MAPE promedio a 1, 3 y 5 años:

| Variante | Promedio baseline + Ridge | Ridge crecimientos | Ridge tendencia | GBM crecimientos |
|---|---|---|---|---|
| **Actual: una indicadora de marzo de 2020 a diciembre de 2021** | **8.00** | **10.12** | **11.15** | 11.00 |
| Sin indicadora | 8.29 | 11.13 | 11.62 | 10.89 |
| Años completos (enero de 2020 a diciembre de 2021) | 8.12 | 10.62 | 11.23 | 11.02 |
| 2020 y 2021 por separado | 8.17 | 10.76 | 11.32 | 10.78 |
| Actual + "resaca" en 2022 | 8.11 | 10.39 | 11.49 | 11.00 |

- La indicadora ayuda: quitarla empeora a los modelos lineales.
- Partirla en dos o agregar 2022 no mejora.
- No resuelve el problema de fondo: la caída desde 2022 es un cambio de tendencia, no un efecto de la pandemia.

## Intervalos conformales (80%), por serie

- **Cómo se calculan:**
  - para cada serie y horizonte h se usan los errores del baseline **en esa serie**, e = |log(real / proyectado)|, uno por corte (n = 8 a 1 año … 4 a 5 años);
  - se toma el cuantil de orden ⌈(n+1)·0.8⌉/n (Split Conformal, notebook 18); con n = 4 o 5 es el error máximo observado;
  - el intervalo es proyectado × [e<sup>−q</sup>, e<sup>q</sup>], y q no baja con h.
- **Horizonte:** h = año − 2025 (2027 es h = 2). En 2026 el intervalo solo se aplica a noviembre y diciembre.
- **Por qué por serie:** el tequila se equivoca mucho más que las otras. Con un ancho común (versión anterior), el intervalo cubría al tequila en 33% a 62% de los cortes, según el horizonte, y a las demás series casi siempre.
- **Ancho a 5 años** (`reports/e_cuantiles_conformales.csv`): ±17% para el mercado, ±17% para el whisky, ±12% para el vodka y ±60% para el tequila.
- **Supuesto:** los errores pasados se parecen a los futuros. Con un cambio de tendencia no es cierto del todo, y con 4 cortes el intervalo es poco preciso, así que es aproximado.

## Resultados (litros)

| Serie | 2025 real (miles de L) | Central 2026–2030 | Intervalo 80% de 2030 | Ritmo 2012–2026, 2030 | Ritmo desde 2022, 2030 |
|---|---|---|---|---|---|
| Mercado | 22,188 | 21,576 (−2.8%) | 18,387 – 25,318 | 22,914 (+3.3%) | 20,343 (−8.3%) |
| Tequila | 1,348 | 1,318 (−2.2%) | 825 – 2,107 | 1,645 (+22.0%) | 1,506 (+11.7%) |
| Whisky | 6,744 | 6,549 (−2.9%) | 5,618 – 7,634 | 6,960 (+3.2%) | 5,933 (−12.0%) |
| Vodka | 7,185 | 7,067 (−1.7%) | 6,290 – 7,940 | 7,803 (+8.6%) | 7,128 (−0.8%) |

- La central es plana a propósito: es el último dato observado, no un pronóstico de que el mercado se detiene. El intervalo dice cuánto se ha movido históricamente.
- **El ritmo 2012–2026 no es creíble como central.** Da +3.3% al mercado cuando lleva −10% desde 2021 y 2026 va −3.3% (enero–octubre contra el mismo periodo de 2025).
- **El ritmo desde 2022** es el más parecido a lo que pasó, pero solo tiene 2 cortes de validación y ahí pierde contra el baseline.
- La parte 2 (efecto de la pandemia) decide cómo leer los escenarios.

## Archivos

| Archivo | Qué trae |
|---|---|
| `data/proyecciones_2030.parquet` | contrato: `serie, anio, escenario (central, larga, reciente), modelo, litros, li_80, ls_80`. Los límites solo vienen en la central |
| `reports/e_proyecciones.html` | reporte con gráficas, tablas numeradas y textos calculados de los datos |
| `reports/e_proyecciones_anual.csv` | historia 2012–2025, la central, los escenarios y, como `modelo_larga` y `modelo_reciente`, todos los modelos |
| `reports/e_validacion_detalle.csv` / `_resumen.csv` / `_vs_baseline.csv` | errores por serie, modelo, corte y horizonte; su resumen, y la mejora contra el baseline por corte |
| `reports/e_cuantiles_conformales.csv` | q por serie y horizonte |
| `reports/e_coeficientes_var.csv` | coeficientes estandarizados del `ridge_var` |
| `reports/e_variantes_pandemia.csv`, `reports/e_comparacion_modelos.csv` (y `_detalle.csv`) | análisis de sensibilidad y comparación de los 14 modelos |
| `*_venta_usd.csv` | lo mismo, en dólares |

## Limitaciones

- Son 8 cortes como máximo (4 a 5 años) y el cambio de tendencia cae en medio de la validación.
- El quiebre de 2022 se fija a mano; no se estima.
- Los intervalos salen de 4 a 8 errores por serie.
- No hay variables externas (población, ingreso, precios).
- Es *sell-in*, solo de Iowa.
