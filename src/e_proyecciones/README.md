# Parte 3: proyecciones a 2029 (mercado, tequila, whisky y vodka)

**Alcance acordado con el equipo (13 de diciembre):**
- Solo se hacen **el mercado, el tequila, el whisky y el vodka**, de la lista de la parte 3 de `PLAN.md`. El ron, sus líneas, sus formatos y las marcas quedan fuera; el código acepta más series si se agregan a `SERIES` en `series.py`.
- No se usan modelos de series de tiempo (ARIMA, ETS, GARCH): se usan **modelos de aprendizaje de máquina con variables temporales**.
- **El horizonte es de 3 años:** el cierre de 2026 y los años 2027, 2028 y 2029. `PLAN.md` proponía 2030. Se recortó porque a 5 años solo había 4 cortes para validar y ningún modelo funcionaba; 3 años bastan para decidir hacia dónde mover a Bacardi.

## En una frase

**Ningún modelo le gana claramente a repetir el último año en litros**, así que la proyección central es el baseline (repetir los últimos 12 meses), con un intervalo conformal por serie. Los modelos de ML se usan para dos escenarios: "si crece al ritmo de 2012–2026" y "si crece al ritmo desde 2022".

## Cómo se corre

Desde la raíz del repo, en este orden (cerca de 1 min en total):

```bash
python3 src/e_proyecciones/validacion.py                # validación en litros       -> reports/e_validacion_*.csv
python3 src/e_proyecciones/validacion.py venta_usd      # validación en dólares      -> reports/e_validacion_*_venta_usd.csv
python3 src/e_proyecciones/proyeccion.py                # proyección 2026–2029       -> data/proyecciones_2029.parquet
python3 src/e_proyecciones/proyeccion.py venta_usd      # proyección en dólares (solo CSV)
python3 src/e_proyecciones/comparar_modelos.py          # los 14 modelos del temario -> reports/e_comparacion_modelos.csv (~30 s)
python3 src/e_proyecciones/graficas.py                  # reporte                    -> reports/e_proyecciones.html
python3 -m pytest tests/test_e_proyecciones.py
```

Opcional (análisis de sensibilidad, no cambia las salidas oficiales):

```bash
python3 src/e_proyecciones/variantes_pandemia.py        # variantes de la indicadora de pandemia (~45 s)
```

## Datos

- `series.py` suma `data/iowa_mensual_marca.parquet` por mes:
  - mercado = todas las familias;
  - tequila = `Tequila/Mezcal`;
  - whisky = `Whisky`;
  - vodka = `Vodka`.
- Son 178 meses (enero de 2012 a octubre de 2026), sin huecos y sin interpolar.
- **Se modela la serie mensual y se suma por año.** Así se aprovechan enero–octubre de 2026: el total de 2026 = enero–octubre reales + noviembre–diciembre proyectados.
- **Ojo:** más meses no son más información sobre la tendencia de varios años. Esa información la dan los años (14) y los cortes de validación (8). Por eso no ayuda pasar a datos semanales (además, `data/` solo trae tablas mensuales).
- Variable principal: litros (`PLAN.md`). Los dólares, como segunda vista.

## Variables temporales

| Variable | Qué captura | En qué modelos |
|---|---|---|
| `t` (meses desde enero de 2012) | tendencia | ridge_tendencia |
| `t_post` = meses desde enero de 2022 (0 antes) | quiebre de tendencia después de la pandemia | ridge_tendencia, escenario reciente |
| indicadoras de mes (enero = referencia) | estacionalidad | ridge_tendencia |
| `pandemia` (marzo de 2020 a diciembre de 2021, como en el bloque B) | el brinco de la pandemia | ridge_tendencia |
| `g12_<serie>`: crecimiento interanual de hace 12 meses de cada una de las 4 series | rezagos propios y cruzados (la idea del VAR) | modelos de crecimiento |
| `cambio_pandemia` = pandemia(t) − pandemia(t−12) | la pandemia como cambio de nivel temporal: +1 al entrar, −1 al salir | modelos de crecimiento |
| `cambio_dias` = log(días hábiles de t / días hábiles de t−12) | calendario: el estado surte en días hábiles | modelos de crecimiento |
| `post` (1 desde enero de 2022) | régimen después de la pandemia | modelos de crecimiento, escenario reciente |

Las variables de calendario y de pandemia se conocen a futuro. Los rezagos de 12 meses son reales mientras caen antes del corte y, después, son la proyección del año anterior.

## Modelos

1. **Baseline (`ingenuo`):** repetir los últimos 12 meses observados, mes a mes.
   - Con el corte de octubre de 2026 repite noviembre de 2025 a octubre de 2026, que ya trae la caída de 2026 (−3.3% en enero–octubre contra el mismo periodo de 2025).
   - En la validación los cortes también son en octubre, así que el baseline es exactamente el mismo procedimiento que se usa en la proyección.
2. **`ridge_tendencia`:** una regresión Ridge por serie sobre log(litros) con tendencia, mes, días hábiles y pandemia. Es el modelo que proponía `PLAN.md`.
3. **`ridge_var`: Ridge sobre crecimientos, con la idea de un VAR.**
   - **Qué se predice:** el crecimiento interanual g<sub>i,t</sub> = log y<sub>i,t</sub> − log y<sub>i,t−12</sub> de cada serie.
   - **Con qué:** el crecimiento de hace 12 meses de las cuatro series, más `cambio_pandemia` y `cambio_dias`. Es una ecuación por serie con los mismos regresores, como un VAR(1) en el rezago estacional.
   - **Cómo se estima:** con Ridge; el alfa se elige con `GridSearchCV` y `TimeSeriesSplit` solo con los meses de entrenamiento.
   - **Cómo se proyecta:** de forma recursiva, por bloques de 12 meses; el nivel sale de y<sub>t</sub> = y<sub>t−12</sub> · exp(ĝ<sub>t</sub>).
   - **Lo que quedó en realidad:** Ridge eligió alfas de 32 a 100 y dejó los rezagos casi en cero (el más grande mide 0.022 en unidades estandarizadas; `reports/e_coeficientes_var.csv`). **El modelo es "crecer al ritmo promedio del entrenamiento" (el intercepto) más pandemia y calendario.** No hay que venderlo como un VAR que encontró relaciones entre series: la idea del VAR solo dejó la estructura.
4. **`gbm_var`:** las mismas variables con `HistGradientBoostingRegressor` (hiperparámetros fijos), un solo modelo para las 4 series (panel). Modela crecimientos porque los árboles no extrapolan tendencias (notebook 08).
5. **`ensamble`:** el promedio de `ingenuo` y `ridge_var`, es decir, "crecer a la mitad del ritmo promedio". Se agregó después de ver la validación (se probaron los 15 promedios posibles), así que sus métricas son optimistas.

### Escenarios

Son de `ridge_var` y no llevan intervalo: dicen "qué pasa si", no "qué es lo más probable".
- **Ritmo 2012–2026 (`larga`):** se entrena con todo y la pandemia se aísla con su variable.
- **Ritmo desde 2022 (`reciente`):** se agrega la indicadora `post`, y la proyección sigue el crecimiento posterior a enero de 2022.

## Validación

**Origen móvil anual en la misma posición que la proyección real.**
- Para cada año de corte T se entrena con los meses hasta **octubre** de T. Se proyectan el cierre de T (horizonte 0: enero–octubre reales + noviembre–diciembre proyectados) y los años T+1 a T+3 ya conocidos (hasta 2025).
- Así, 2026 se valida como horizonte 0 y 2027, 2028 y 2029 como horizontes 1, 2 y 3. El error es el del total anual.
- **Cortes:** octubre de 2017 a octubre de 2024. Hay 8 cortes a 0 y 1 año, 7 a 2 años y 6 a 3 años. Para el ritmo reciente solo hay cortes en 2023 y 2024.
- **La unidad es el corte, no el error.** Las 4 series no son independientes: el mercado contiene a las otras tres y sus errores se mueven juntos (correlación de 0.97 entre mercado y whisky). En `reports/e_validacion_vs_baseline.csv` se promedia el error de las 4 series en cada corte y la dispersión se mide entre cortes.
- **Prevención de fuga:**
  - `proyectar()` descarta todo lo posterior al corte antes de ajustar;
  - el escalador y los hiperparámetros se ajustan dentro del entrenamiento;
  - `tests/test_e_proyecciones.py` multiplica por 3 los datos posteriores al corte y comprueba que la proyección no cambia, para los 5 modelos.
- **Regla para la proyección central** (`validacion.elegir_central`, fijada antes de elegir): un modelo reemplaza al baseline solo si mejora en promedio en **todos** los horizontes de 1 a 3 años, tanto con todos los cortes como con los de 2020 en adelante.

**MAPE del total anual (litros, las 4 series juntas; `reports/e_validacion_resumen.csv`):**

| Años adelante | Baseline | Ridge tendencia | Ridge crecimientos | GBM crecimientos | Promedio baseline + Ridge |
|---|---|---|---|---|---|
| 0 (cierre del año) | 1.04 | 0.70 | 0.87 | 1.05 | 0.88 |
| 1 | 4.52 | 5.33 | 4.28 | 4.60 | 3.98 |
| 2 | 7.38 | 8.33 | 7.90 | 8.89 | 6.75 |
| 3 | 9.84 | 11.05 | 10.46 | 11.02 | 9.13 |

- **Con todos los cortes,** el promedio baseline + Ridge mejora +0.5 ± 1.9 puntos a 1 año (8 cortes) y +0.7 ± 4.6 a 3 años (6 cortes). La dispersión es varias veces la mejora.
- **Con cortes de 2020 en adelante,** ningún modelo le gana al baseline a 1–3 años. La mejor mejora es −0.5 puntos, y el MAPE del baseline en esos cortes es de 4.0%, 5.1% y 6.2% a 1, 2 y 3 años.
- **Por qué:** el mercado crecía hasta 2019 y desde 2022 cae en litros. Una tendencia aprendida del pasado proyecta de más; repetir el último año también se equivoca, pero menos.
- **Ritmo reciente (2 cortes):** el baseline también gana (MAPE de 3.5% y 5.8% a 1 y 2 años, contra 5.8% y 12.1% del Ridge sobre crecimientos).
- **En dólares** (segunda vista) el promedio baseline + Ridge **sí cumple la regla**, porque el precio por litro sigue subiendo. Con todos los cortes mejora de +1.3 a +5.0 puntos y le gana al baseline en 75% a 86% de los cortes. Desde 2020 la mejora es de solo +0.1 a +1.9 puntos. Es la central en dólares, con esa salvedad.

### Comparación con todos los modelos de regresión del temario

`comparar_modelos.py` (`reports/e_comparacion_modelos.csv` y `_detalle.csv`) prueba cada modelo de regresión del curso en el mismo marco que `gbm_var`: un panel con las 4 series, el crecimiento interanual como variable objetivo, las mismas variables y la proyección recursiva. Se usa ese marco porque KNN, árboles, SVR y redes no extrapolan niveles.
- **Hiperparámetros:** se eligen con `GridSearchCV` y una validación temporal dentro del entrenamiento de cada corte (`cv_por_meses`: los últimos 3 bloques de 12 meses, partidos por mes, para que las 4 series de un mes queden del mismo lado).
- **KNN en niveles:** se agrega aparte. Los vecinos de un mes futuro son ese mismo mes en los últimos k años, así que con k = 1 es el baseline y con k > 1 es un baseline suavizado.

| Modelo (notebook) | MAPE 1 año | MAPE 2 años | MAPE 3 años | MAPE 1 año, cortes desde 2020 | MAPE 3 años, cortes desde 2020 | ¿Cumple la regla? |
|---|---|---|---|---|---|---|
| **Baseline: repetir el último año** | 4.52 | 7.38 | 9.84 | **4.00** | **6.24** | — |
| Lasso (04) | 3.91 | 6.86 | **8.93** | 4.89 | 10.52 | no |
| Ridge (04) | 3.85 | 6.82 | 8.97 | 4.94 | 10.39 | no |
| Regresión lineal (02) | **3.84** | **6.70** | 9.00 | 5.00 | 10.00 | no |
| Elastic Net (04) | 3.94 | 6.97 | 9.25 | 4.91 | 10.97 | no |
| PCA + regresión (13) | 3.84 | 7.08 | 9.85 | 5.03 | 11.72 | no |
| KNN en niveles (06) | 4.62 | 7.30 | 9.85 | 4.15 | 6.27 | no |
| KNN en crecimientos (06) | 4.05 | 8.05 | 10.81 | 5.22 | 13.40 | no |
| SVR con kernel RBF (11) | 4.44 | 8.14 | 10.94 | 5.71 | 13.76 | no |
| Extra Trees (16) | 4.38 | 8.13 | 11.11 | 5.82 | 14.50 | no |
| LightGBM (16, láminas de GBM) | 4.54 | 8.50 | 11.14 | 5.94 | 14.15 | no |
| HistGradientBoosting (16) | 4.68 | 8.63 | 11.29 | 6.17 | 14.96 | no |
| Random Forest (16) | 4.98 | 8.59 | 11.39 | 6.61 | 14.76 | no |
| Árbol de regresión (08) | 5.14 | 9.30 | 12.63 | 6.89 | 17.29 | no |
| Red neuronal MLP (17) | 8.16 | 16.33 | 17.34 | 9.55 | 21.95 | no |

- **Los lineales son los mejores modelos de ML.** Con todos los cortes le ganan al baseline en los 3 horizontes (Lasso, a 3 años: +0.9 puntos), porque de 2012 a 2019 el mercado crecía a un ritmo estable. Desde 2020 pierden en todos los horizontes, hasta por unos 4 puntos a 3 años: aprendieron ese ritmo y el mercado cambió.
- **Los no lineales (árboles, boosting, SVR, KNN y MLP) son peores.** Con 192 a 528 filas de entrenamiento (48 a 132 meses × 4 series, según el corte) aprenden ruido del pasado.
- **KNN en niveles** elige k = 1 (el baseline) en 25 de 32 casos (8 cortes × 4 series); en los cortes de 2022–2024 a veces elige de 2 a 5. Queda prácticamente empatado con el baseline. Promediar más años no ayuda: con una tendencia, el promedio de varios años se queda más atrás que el último año.
- **Conclusión:** el problema no es la familia de modelos. Ninguna variable que conozcamos anticipa el cambio de tendencia de 2022.

### Variantes de la indicadora de pandemia

`variantes_pandemia.py` repite la validación cambiando solo cómo entra la pandemia (`reports/e_variantes_pandemia.csv`). MAPE promedio a 1, 2 y 3 años:

| Variante | Promedio baseline + Ridge | Ridge crecimientos | Ridge tendencia | GBM crecimientos |
|---|---|---|---|---|
| **Actual: una indicadora de marzo de 2020 a diciembre de 2021** | **6.62** | **7.55** | **8.24** | **8.17** |
| Sin indicadora | 6.89 | 8.34 | 9.06 | 8.64 |
| Años completos (enero de 2020 a diciembre de 2021) | 6.73 | 7.84 | 8.41 | 8.70 |
| 2020 y 2021 por separado | 6.73 | 8.00 | 8.57 | 8.32 |
| Actual + "resaca" en 2022 | 6.82 | 7.97 | 8.65 | 8.17 |

La indicadora actual es la mejor o empata en los cuatro modelos; quitarla empeora a todos. No resuelve el problema de fondo: la caída desde 2022 es un cambio de tendencia, no un efecto de la pandemia.

## Intervalos conformales (80%), por serie

- **Cómo se calculan:**
  - para cada serie y horizonte se usan los errores del baseline **en esa serie**, e = |log(real / proyectado)|, uno por corte (8 cortes a 0 y 1 año, 7 a 2 años y 6 a 3 años);
  - se toma el cuantil de orden ⌈(n+1)·0.8⌉/n (Split Conformal, notebook 18); con 6 a 8 cortes ese cuantil es el error máximo observado;
  - el intervalo es proyectado × [e<sup>−q</sup>, e<sup>q</sup>], y q no baja con el horizonte.
- **Horizonte:** como los cortes están en octubre, cada año proyectado usa los errores de su propio horizonte (2026: 0, 2027: 1, 2028: 2, 2029: 3).
- **Por qué por serie:** el tequila se equivoca mucho más que las otras (MAPE del baseline a 3 años: 20.7%, contra 4.0% a 7.6% de las demás). Un ancho común lo cubría mal.
- **Ancho** (`reports/e_cuantiles_conformales.csv`):

  | Serie | 2026 | 2027 | 2029 |
  |---|---|---|---|
  | Mercado | ±1.6% | ±8.0% | ±14.4% |
  | Whisky | ±2.1% | ±7.3% | ±14.5% |
  | Vodka | ±1.5% | ±4.6% | ±11.7% |
  | Tequila | ±5.2% | ±21.3% | ±47.0% |

- **Supuesto:** los errores pasados se parecen a los futuros. Con un cambio de tendencia no es cierto del todo, y con 6 a 8 cortes el intervalo es poco preciso, así que es aproximado.

## Resultados (litros)

| Serie | 2025 real (miles de L) | Central 2026–2029 | Intervalo 80% de 2029 | Ritmo 2012–2026, 2029 | Ritmo desde 2022, 2029 |
|---|---|---|---|---|---|
| Mercado | 22,188 | 21,576 (−2.8%) | 18,864 – 24,678 | 22,619 (+1.9%) | 20,668 (−6.9%) |
| Tequila | 1,348 | 1,318 (−2.2%) | 897 – 1,937 | 1,561 (+15.8%) | 1,461 (+8.4%) |
| Whisky | 6,744 | 6,549 (−2.9%) | 5,718 – 7,501 | 6,861 (+1.7%) | 6,069 (−10.0%) |
| Vodka | 7,185 | 7,067 (−1.7%) | 6,328 – 7,891 | 7,642 (+6.4%) | 7,141 (−0.6%) |

- La central es plana a propósito: es el último dato observado (noviembre de 2025 a octubre de 2026), no un pronóstico de que el mercado se detiene. El intervalo dice cuánto se ha movido históricamente cada serie.
- **El ritmo 2012–2026 no es creíble como central:** da +1.9% al mercado cuando lleva −10% desde 2021 y 2026 va −3.3%.
- **El ritmo desde 2022** es el más parecido a lo que pasó, pero solo tiene 2 cortes de validación y ahí pierde contra el baseline.
- La parte 2 (efecto de la pandemia) decide cómo leer los escenarios.

## Archivos

| Archivo | Qué trae |
|---|---|
| `data/proyecciones_2029.parquet` | contrato: `serie, anio (2026–2029), escenario (central, larga, reciente), modelo, litros, li_80, ls_80`. Los límites solo vienen en la central |
| `reports/e_proyecciones.html` | reporte con gráficas, tablas numeradas y textos calculados de los datos |
| `reports/e_proyecciones_anual.csv` | historia 2012–2025, la central, los escenarios y, como `modelo_larga` y `modelo_reciente`, todos los modelos |
| `reports/e_validacion_detalle.csv` / `_resumen.csv` / `_vs_baseline.csv` | errores por serie, modelo, corte y horizonte; su resumen, y la mejora contra el baseline por corte |
| `reports/e_comparacion_modelos.csv` (y `_detalle.csv`) | los 14 modelos de regresión del temario |
| `reports/e_cuantiles_conformales.csv` | q por serie y horizonte |
| `reports/e_coeficientes_var.csv` | coeficientes estandarizados del `ridge_var` |
| `reports/e_variantes_pandemia.csv` | variantes de la indicadora de pandemia |
| `*_venta_usd.csv` | lo mismo, en dólares |

## Limitaciones

- Son 6 a 8 cortes y el cambio de tendencia cae en medio de la validación.
- El quiebre de 2022 se fija a mano; no se estima.
- Los intervalos salen de 6 a 8 errores por serie.
- No hay variables externas (población, ingreso, precios).
- Es *sell-in*, solo de Iowa.
