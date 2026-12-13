# Parte 3: proyecciones a 2029 (mercado, tequila, whisky y vodka)

**Alcance acordado con el equipo (13 de diciembre):**
- Solo se hacen **el mercado, el tequila, el whisky y el vodka**, de la lista de la parte 3 de `PLAN.md`. El ron, sus líneas, sus formatos y las marcas quedan fuera; el código acepta más series si se agregan a `SERIES` en `series.py`.
- No se usan modelos de series de tiempo (ARIMA, ETS, GARCH): se usan **modelos de aprendizaje de máquina con variables temporales**.
- **El horizonte es de 3 años:** el cierre de 2026 y los años 2027, 2028 y 2029. `PLAN.md` proponía 2030. Se recortó porque a 5 años solo había 4 cortes para validar y ningún modelo funcionaba; 3 años bastan para decidir hacia dónde mover a Bacardi.
- **La variable principal es la venta en dólares (`venta_usd`)**, porque es la que cuenta para el caso de negocio. Los litros se corren igual y quedan como vista alternativa (anexo del reporte y archivos `_litros`).

## En una frase

**En dólares, la proyección central es el promedio de repetir el último año y del Ridge sobre crecimientos** ("crecer a la mitad del ritmo histórico"): es el único modelo que le gana al baseline en todos los horizontes con todos los cortes y con los de 2020 en adelante, aunque desde 2020 por poco. Lleva un intervalo conformal por serie. Los escenarios "si crece al ritmo de 2012–2026" y "si crece al ritmo desde 2022" salen del Ridge sobre crecimientos. En litros ningún modelo le gana al baseline, así que ahí la central es repetir el último año.

## Cómo se corre

Desde la raíz del repo, en este orden (cerca de 1 min en total):

Cada script corre las dos variables (primero dólares y luego litros) y escribe sus salidas con sufijo `_venta_usd` y `_litros`. Para correr solo una, se pasa su nombre (`python3 src/e_proyecciones/validacion.py venta_usd`); el parquet del contrato solo se escribe cuando `proyeccion.py` corre las dos.

```bash
python3 src/e_proyecciones/validacion.py         # validación               -> reports/e_validacion_*_<variable>.csv
python3 src/e_proyecciones/proyeccion.py         # proyección 2026–2029     -> data/proyecciones_2029.parquet
python3 src/e_proyecciones/comparar_modelos.py   # 14 modelos del temario   -> reports/e_comparacion_modelos_<variable>.csv (~1 min)
python3 src/e_proyecciones/graficas.py           # reporte                  -> reports/e_proyecciones.html
python3 -m pytest tests/test_e_proyecciones.py
```

Opcional (análisis de sensibilidad, no cambia las salidas oficiales):

```bash
python3 src/e_proyecciones/variantes_pandemia.py  # variantes de la indicadora de pandemia (~45 s por variable)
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
- **Variable principal: dólares corrientes** (`venta_usd`, lo que las tiendas le pagan al estado). `PLAN.md` proponía litros; el equipo cambió a dólares el 13 de diciembre porque el caso de negocio se mide en dinero. Los litros (`litros_calc`) quedan como vista alternativa.
- **Ojo con los dólares:** son corrientes, no reales, y mezclan volumen y precio. De 2019 a 2025 el mercado cambió +21.6% en dólares y −0.5% en litros: el precio promedio por litro pasó de 15.66 a 19.15 dólares (+22.3%), y la inflación general (CPI, `data/cpi_fred.csv`) fue +25.9%. Descontando la inflación, el mercado cambió −3.4%. Que la central crezca en dólares no quiere decir que se vendan más litros.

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
   - Con el corte de octubre de 2026 repite noviembre de 2025 a octubre de 2026, que ya trae la caída de 2026 (enero–octubre contra el mismo periodo de 2025, en dólares: mercado −2.3%, tequila −4.3%, whisky −1.3%, vodka −2.2%; en litros, mercado −3.3%).
   - En la validación los cortes también son en octubre, así que el baseline es exactamente el mismo procedimiento que se usa en la proyección.
2. **`ridge_tendencia`:** una regresión Ridge por serie sobre el log de la variable con tendencia, mes, días hábiles y pandemia. Es el modelo que proponía `PLAN.md`.
3. **`ridge_var`: Ridge sobre crecimientos, con la idea de un VAR.**
   - **Qué se predice:** el crecimiento interanual g<sub>i,t</sub> = log y<sub>i,t</sub> − log y<sub>i,t−12</sub> de cada serie.
   - **Con qué:** el crecimiento de hace 12 meses de las cuatro series, más `cambio_pandemia` y `cambio_dias`. Es una ecuación por serie con los mismos regresores, como un VAR(1) en el rezago estacional.
   - **Cómo se estima:** con Ridge; el alfa se elige con `GridSearchCV` y `TimeSeriesSplit` solo con los meses de entrenamiento.
   - **Cómo se proyecta:** de forma recursiva, por bloques de 12 meses; el nivel sale de y<sub>t</sub> = y<sub>t−12</sub> · exp(ĝ<sub>t</sub>).
   - **Lo que quedó en realidad:** en dólares Ridge eligió alfas de 32 a 100 y dejó los rezagos casi en cero (el más grande mide 0.029 en unidades estandarizadas; `reports/e_coeficientes_var_venta_usd.csv`; en litros, 0.022). **El modelo es "crecer al ritmo promedio del entrenamiento" (el intercepto, en dólares: mercado 3.8%, tequila 9.1%, whisky 4.9% y vodka 3.2% al año, en log) más pandemia y calendario.** No hay que venderlo como un VAR que encontró relaciones entre series: la idea del VAR solo dejó la estructura.
4. **`gbm_var`:** las mismas variables con `HistGradientBoostingRegressor` (hiperparámetros fijos), un solo modelo para las 4 series (panel). Modela crecimientos porque los árboles no extrapolan tendencias (notebook 08).
5. **`ensamble`:** el promedio de `ingenuo` y `ridge_var`, es decir, "crecer a la mitad del ritmo promedio". **Es la central en dólares.** Se agregó después de ver la validación en litros (se probaron los 15 promedios posibles), así que sus métricas son algo optimistas; la regla para elegir la central sí se fijó antes.

### Escenarios

Son de `ridge_var` y no llevan intervalo: dicen "qué pasa si", no "qué es lo más probable".
- **Ritmo 2012–2026 (`larga`):** se entrena con todo y la pandemia se aísla con su variable.
- **Ritmo desde 2022 (`reciente`):** se agrega la indicadora `post`, y la proyección sigue el crecimiento posterior a enero de 2022.

## Validación

**Origen móvil anual en la misma posición que la proyección real.**
- Para cada año de corte T se entrena con los meses hasta **octubre** de T. Se proyectan el cierre de T (horizonte 0: enero–octubre reales + noviembre–diciembre proyectados) y los años T+1 a T+3 ya conocidos (hasta 2025).
- Así, 2026 se valida como horizonte 0 y 2027, 2028 y 2029 como horizontes 1, 2 y 3. El error es el del total anual.
- **Cortes:** octubre de 2017 a octubre de 2024. Hay 8 cortes a 0 y 1 año, 7 a 2 años y 6 a 3 años. Para el ritmo reciente solo hay cortes en 2023 y 2024.
- **La unidad es el corte, no el error.** Las 4 series no son independientes: el mercado contiene a las otras tres y sus errores se mueven juntos (correlación de 0.98 entre mercado y whisky en los errores del modelo central en dólares). En `reports/e_validacion_vs_baseline_<variable>.csv` se promedia el error de las 4 series en cada corte y la dispersión se mide entre cortes.
- **Prevención de fuga:**
  - `proyectar()` descarta todo lo posterior al corte antes de ajustar;
  - el escalador y los hiperparámetros se ajustan dentro del entrenamiento;
  - `tests/test_e_proyecciones.py` multiplica por 3 los datos posteriores al corte y comprueba que la proyección no cambia, para los 5 modelos y las 2 variables.
- **Regla para la proyección central** (`validacion.elegir_central`, fijada antes de elegir): un modelo reemplaza al baseline solo si mejora en promedio en **todos** los horizontes de 1 a 3 años, tanto con todos los cortes como con los de 2020 en adelante.

**MAPE del total anual en dólares, las 4 series juntas** (`reports/e_validacion_resumen_venta_usd.csv`):

| Años adelante | Baseline | Ridge tendencia | Ridge crecimientos | GBM crecimientos | Promedio baseline + Ridge |
|---|---|---|---|---|---|
| 0 (cierre del año) | 1.14 | 1.02 | 0.96 | 0.81 | 0.87 |
| 1 | 7.00 | 6.83 | 5.60 | 5.32 | 5.73 |
| 2 | 12.43 | 10.41 | 10.12 | 9.42 | 9.53 |
| 3 | 17.51 | 12.91 | 12.58 | 12.52 | 12.55 |
| 1, cortes desde 2020 | **5.90** | 8.41 | 6.93 | 6.47 | **5.85** |
| 2, cortes desde 2020 | 8.96 | 11.68 | 11.65 | 10.57 | **8.28** |
| 3, cortes desde 2020 | 11.34 | 13.61 | 13.93 | 13.79 | **9.48** |

- **Con todos los cortes** todos los modelos le ganan al baseline, porque en dólares la venta creció casi todos los años (el precio por litro sube) y repetir el último año se queda corto: su sesgo es −17.4% a 3 años.
- **Con cortes de 2020 en adelante** solo el promedio baseline + Ridge le sigue ganando, y por poco. Mejora contra el baseline (`reports/e_validacion_vs_baseline_venta_usd.csv`, promedio ± desviación entre cortes):

  | Años adelante | Todos los cortes | % de cortes que gana | Cortes desde 2020 | % de cortes que gana |
  |---|---|---|---|---|
  | 1 | +1.3 ± 3.0 (8) | 75% | +0.1 ± 3.3 (5) | 60% |
  | 2 | +2.9 ± 5.0 (7) | 86% | +0.7 ± 5.8 (4) | 75% |
  | 3 | +5.0 ± 5.0 (6) | 83% | +1.9 ± 5.8 (3) | 67% |

- **Por eso es la central en dólares, con salvedad:** cumple la regla, pero desde 2020 la mejora está muy por debajo de su dispersión. Lo que se puede afirmar es que no pierde contra el baseline y que corrige buena parte de su sesgo. Su propio sesgo es −8.9% a 3 años: también tiende a quedarse corto.
- **Ritmo reciente (2 cortes):** el baseline gana con claridad (MAPE de 3.2% y 4.4% a 1 y 2 años, contra 9.5% y 20.1% del Ridge sobre crecimientos). El escenario de ritmo reciente casi no está validado.
- **En litros** (anexo; `reports/e_validacion_resumen_litros.csv`) ningún modelo cumple la regla y la central es el baseline. MAPE a 1, 2 y 3 años: baseline 4.52, 7.38 y 9.84; promedio baseline + Ridge 3.98, 6.75 y 9.13. Con cortes de 2020 en adelante ningún modelo le gana al baseline a 1–3 años (la mejor mejora es −0.5 puntos). El mercado crecía en litros hasta 2019 y desde 2022 cae; en dólares la caída se ve menos porque el precio sigue subiendo.

### Comparación con todos los modelos de regresión del temario

`comparar_modelos.py` (`reports/e_comparacion_modelos_<variable>.csv` y `_detalle_<variable>.csv`) prueba cada modelo de regresión del curso en el mismo marco que `gbm_var`: un panel con las 4 series, el crecimiento interanual como variable objetivo, las mismas variables y la proyección recursiva. Se usa ese marco porque KNN, árboles, SVR y redes no extrapolan niveles.
- **Hiperparámetros:** se eligen con `GridSearchCV` y una validación temporal dentro del entrenamiento de cada corte (`cv_por_meses`: los últimos 3 bloques de 12 meses, partidos por mes, para que las 4 series de un mes queden del mismo lado).
- **KNN en niveles:** se agrega aparte. Los vecinos de un mes futuro son ese mismo mes en los últimos k años, así que con k = 1 es el baseline y con k > 1 es un baseline suavizado.

**En dólares** (MAPE del total anual, %):

| Modelo (notebook) | 1 año | 2 años | 3 años | 1 año, cortes desde 2020 | 3 años, cortes desde 2020 | ¿Cumple la regla? |
|---|---|---|---|---|---|---|
| **Baseline: repetir el último año** | 7.00 | 12.43 | 17.51 | **5.90** | 11.34 | — |
| PCA + regresión (13) | **5.05** | **8.58** | **11.16** | 6.20 | **11.11** | no |
| Elastic Net (04) | 5.68 | 9.72 | 11.35 | 6.85 | 11.75 | no |
| Lasso (04) | 5.78 | 10.01 | 11.49 | 7.04 | 12.04 | no |
| Ridge (04) | 5.34 | 9.51 | 11.64 | 6.59 | 12.25 | no |
| Regresión lineal (02) | 5.78 | 9.90 | 11.71 | 7.25 | 11.98 | no |
| SVR con kernel RBF (11) | 5.46 | 9.53 | 12.55 | 6.71 | 13.46 | no |
| Extra Trees (16) | 5.63 | 9.92 | 12.59 | 6.93 | 14.14 | no |
| KNN en crecimientos (06) | 5.05 | 9.41 | 12.69 | 6.10 | 13.81 | no |
| HistGradientBoosting (16) | 5.76 | 9.87 | 12.87 | 7.11 | 14.18 | no |
| LightGBM (16, láminas de GBM) | 5.48 | 9.78 | 13.05 | 6.84 | 14.44 | no |
| Random Forest (16) | 6.00 | 10.12 | 13.19 | 7.49 | 14.62 | no |
| Árbol de regresión (08) | 6.31 | 11.24 | 14.53 | 7.93 | 17.79 | no |
| KNN en niveles (06) | 7.02 | 12.43 | 17.51 | 5.93 | 11.34 | no |
| Red neuronal MLP (17) | 9.11 | 18.06 | 19.95 | 10.81 | 22.23 | no |

- **Con todos los cortes casi todos le ganan al baseline** (todos menos la MLP y KNN en niveles), porque el baseline no crece y la venta en dólares sí.
- **Desde 2020 ninguno cumple la regla.** El que más se acerca es PCA + regresión: gana a 3 años (11.11 contra 11.34) pero pierde a 1 año (la peor mejora es −0.34 puntos). Los lineales son los mejores; los no lineales (árboles, boosting, SVR, KNN y MLP) aprenden ruido del pasado con 192 a 528 filas de entrenamiento (48 a 132 meses × 4 series, según el corte).
- **Con cortes desde 2020 ninguno le gana al promedio baseline + Ridge** (5.85, 8.28 y 9.48 a 1, 2 y 3 años). Con todos los cortes PCA + regresión sí le gana (5.05, 8.58 y 11.16 contra 5.73, 9.53 y 12.55), pero pierde contra el baseline desde 2020. Promediar con el baseline ayuda más que cambiar de familia de modelos.
- **KNN en niveles** queda prácticamente empatado con el baseline.

**En litros** (anexo): ningún modelo cumple la regla. Los lineales le ganan al baseline con todos los cortes (Lasso a 3 años: 8.93 contra 9.84) y pierden desde 2020 en todos los horizontes (a 3 años, 10.0 a 10.5 contra 6.24 del baseline). LightGBM queda en 11.14 a 3 años y la MLP es la peor. KNN en niveles elige k = 1 en 25 de 32 casos (8 cortes × 4 series).

**Conclusión:** el problema no es la familia de modelos. Ninguna variable que conozcamos anticipa el cambio de tendencia de 2022.

### Variantes de la indicadora de pandemia

`variantes_pandemia.py` repite la validación cambiando solo cómo entra la pandemia (`reports/e_variantes_pandemia_<variable>.csv`). MAPE promedio a 1, 2 y 3 años, todos los cortes:

| Variante | Promedio baseline + Ridge | Ridge crecimientos | Ridge tendencia | GBM crecimientos |
|---|---|---|---|---|
| | **dólares** | | | |
| **Actual: una indicadora de marzo de 2020 a diciembre de 2021** | 9.27 | **9.44** | 10.05 | 9.08 |
| Sin indicadora | **8.97** | 9.60 | 10.41 | 9.39 |
| Años completos (enero de 2020 a diciembre de 2021) | 9.17 | 9.45 | **10.01** | 9.13 |
| 2020 y 2021 por separado | 9.32 | 9.82 | 10.59 | **9.00** |
| Actual + "resaca" en 2022 | 9.33 | 9.68 | 10.43 | 9.05 |
| | **litros** | | | |
| **Actual** | **6.62** | **7.55** | **8.24** | **8.17** |
| Sin indicadora | 6.89 | 8.34 | 9.06 | 8.64 |
| Años completos | 6.73 | 7.84 | 8.41 | 8.70 |
| 2020 y 2021 por separado | 6.73 | 8.00 | 8.57 | 8.32 |
| Actual + "resaca" en 2022 | 6.82 | 7.97 | 8.65 | 8.17 |

- **En litros** la indicadora actual es la mejor o empata en los cuatro modelos; quitarla empeora a todos.
- **En dólares** las diferencias son chicas y no hay una variante que gane en todos. Al promedio baseline + Ridge le va mejor **sin** indicadora (8.97 contra 9.27; con cortes desde 2020, 7.33 contra 7.87). **No se cambió**: elegir la variante después de ver estos 6 a 8 cortes sería ajustar a la validación, y la indicadora actual es la del bloque B. Queda anotado como sensibilidad.
- Ninguna variante resuelve el problema de fondo: la caída desde 2022 es un cambio de tendencia, no un efecto de la pandemia.

## Intervalos conformales (80%), por serie

- **Cómo se calculan:**
  - para cada serie y horizonte se usan los errores del modelo central (en dólares, el promedio baseline + Ridge; en litros, el baseline) **en esa serie**, e = |log(real / proyectado)|, uno por corte (8 cortes a 0 y 1 año, 7 a 2 años y 6 a 3 años);
  - se toma el cuantil de orden ⌈(n+1)·0.8⌉/n (Split Conformal, notebook 18); con 6 a 8 cortes ese cuantil es el error máximo observado;
  - el intervalo es proyectado × [e<sup>−q</sup>, e<sup>q</sup>], y q no baja con el horizonte.
- **Horizonte:** como los cortes están en octubre, cada año proyectado usa los errores de su propio horizonte (2026: 0, 2027: 1, 2028: 2, 2029: 3).
- **Por qué por serie:** el tequila se equivoca mucho más que las otras (en dólares, MAPE del modelo central a 3 años: 26.6%, contra 2.9% a 10.5% de las demás). Un ancho común lo cubría mal.
- **Ancho** (`reports/e_cuantiles_conformales_<variable>.csv`):

  | Serie | 2026 | 2027 | 2029 | 2029 en litros |
  |---|---|---|---|---|
  | Mercado | ±1.4% | ±10.6% | ±20.1% | ±14.4% |
  | Whisky | ±1.3% | ±11.1% | ±20.2% | ±14.5% |
  | Vodka | ±1.9% | ±6.4% | ±10.4% | ±11.7% |
  | Tequila | ±5.8% | ±28.6% | ±58.4% | ±47.0% |

- **Supuesto:** los errores pasados se parecen a los futuros. Con un cambio de tendencia no es cierto del todo, y con 6 a 8 cortes el intervalo es poco preciso, así que es aproximado.

## Resultados en dólares (vista principal)

Millones de dólares corrientes (`reports/e_proyecciones_anual_venta_usd.csv`):

| Serie | 2025 real | Central 2026 | Central 2027 | Central 2028 | Central 2029 | Intervalo 80% de 2029 | Ritmo 2012–2026, 2029 | Ritmo desde 2022, 2029 |
|---|---|---|---|---|---|---|---|---|
| Mercado | 424.8 | 419.0 | 427.0 | 436.1 | 445.0 (+4.8%) | 370.4 – 534.7 | 473.3 (+11.4%) | 431.9 (+1.7%) |
| Tequila | 44.3 | 43.0 | 44.7 | 46.9 | 49.3 (+11.5%) | 31.2 – 78.1 | 56.0 (+26.6%) | 51.7 (+16.8%) |
| Whisky | 162.8 | 162.2 | 166.5 | 171.1 | 175.6 (+7.9%) | 146.1 – 211.2 | 190.2 (+16.8%) | 170.7 (+4.8%) |
| Vodka | 91.2 | 90.0 | 91.6 | 93.4 | 95.0 (+4.1%) | 86.0 – 104.8 | 100.4 (+10.1%) | 91.8 (+0.7%) |

- **2026 cierra abajo de 2025** en las cuatro series (enero–octubre ya va abajo); de 2027 en adelante la central crece a la mitad del ritmo histórico de cada serie.
- **El tequila es la serie que más crece y la menos segura:** su intervalo va de −30% a +76% contra 2025.
- **Los dos escenarios** son "qué pasa si" y no llevan intervalo. El de ritmo 2012–2026 queda arriba de la central en las cuatro series; el de ritmo desde 2022 queda abajo de la central salvo en tequila y casi no está validado.
- **Recordar que son dólares corrientes:** si la inflación siguiera parecida a la de 2019–2025 (+25.9% en seis años; es un supuesto, no se proyectó), un crecimiento de +4.8% del mercado en cuatro años sería una caída en términos reales.

## Resultados en litros (anexo)

| Serie | 2025 real (miles de L) | Central 2026–2029 | Intervalo 80% de 2029 | Ritmo 2012–2026, 2029 | Ritmo desde 2022, 2029 |
|---|---|---|---|---|---|
| Mercado | 22,188 | 21,576 (−2.8%) | 18,864 – 24,678 | 22,619 (+1.9%) | 20,668 (−6.9%) |
| Tequila | 1,348 | 1,318 (−2.2%) | 897 – 1,937 | 1,561 (+15.8%) | 1,461 (+8.4%) |
| Whisky | 6,744 | 6,549 (−2.9%) | 5,718 – 7,501 | 6,861 (+1.7%) | 6,069 (−10.0%) |
| Vodka | 7,185 | 7,067 (−1.7%) | 6,328 – 7,891 | 7,642 (+6.4%) | 7,141 (−0.6%) |

- La central en litros es plana a propósito: es el último dato observado (noviembre de 2025 a octubre de 2026), no un pronóstico de que el mercado se detiene.
- Comparada con la de dólares dice lo mismo que la nota de precios: el volumen no crece; lo que crece en dólares es el precio.
- La parte 2 (efecto de la pandemia) decide cómo leer los escenarios.

## Archivos

| Archivo | Qué trae |
|---|---|
| `data/proyecciones_2029.parquet` | contrato: `serie, anio (2026–2029), variable (venta_usd, litros), escenario (central, larga, reciente), modelo, valor, li_80, ls_80`. Los límites solo vienen en la central. Para la vista principal, filtrar `variable == "venta_usd"` |
| `reports/e_proyecciones.html` | reporte en dólares, con los litros en un anexo; gráficas, tablas numeradas y textos calculados de los datos |
| `reports/e_proyecciones_anual_<variable>.csv` | historia 2012–2025, la central, los escenarios y, como `modelo_larga` y `modelo_reciente`, todos los modelos |
| `reports/e_validacion_detalle_<variable>.csv` / `_resumen_` / `_vs_baseline_` | errores por serie, modelo, corte y horizonte; su resumen, y la mejora contra el baseline por corte |
| `reports/e_comparacion_modelos_<variable>.csv` (y `_detalle_`) | los 14 modelos de regresión del temario |
| `reports/e_cuantiles_conformales_<variable>.csv` | q por serie y horizonte |
| `reports/e_coeficientes_var_<variable>.csv` | coeficientes estandarizados del `ridge_var` |
| `reports/e_variantes_pandemia_<variable>.csv` | variantes de la indicadora de pandemia |

`<variable>` es `venta_usd` o `litros`.

## Limitaciones

- Son 6 a 8 cortes y el cambio de tendencia cae en medio de la validación.
- El quiebre de 2022 se fija a mano; no se estima.
- Los intervalos salen de 6 a 8 errores por serie.
- No hay variables externas (población, ingreso, precios).
- Los dólares son corrientes: no se deflactan ni se separa precio de volumen dentro del modelo.
- Es *sell-in*, solo de Iowa.
