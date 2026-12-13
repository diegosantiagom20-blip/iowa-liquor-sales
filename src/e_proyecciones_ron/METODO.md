# Parte 3 (ron): cómo se hicieron las proyecciones a 2030

## Qué se estima

Los **litros que se venderán cada año de 2026 a 2030** en 13 series del ron de Iowa, con un intervalo para cada año. Los dólares van como segunda vista. 2026 es el año en curso: diez meses reales (enero a octubre) más noviembre y diciembre estimados.

Alcance de esta carpeta, dentro de la Parte 3 de `PLAN.md`:
- el ron y sus cuatro líneas (blanco, especiado, saborizado, oro / añejo);
- los formatos del ron;
- Bacardi, Captain Morgan y Malibu.

El mercado, el tequila, el whisky y el vodka los proyecta otro integrante, con las mismas columnas de salida.

**Decisión del equipo:** solo **variables temporales**. No se usan modelos de series de tiempo (ARIMA, Holt-Winters) ni autorregresivos (rezagos y_{t−1}, VAR): cada mes se predice solo con su calendario.

Para correrlo, desde la raíz del repo:

```
python src/e_proyecciones_ron/series.py       # revisa las series (opcional)
python src/e_proyecciones_ron/validacion.py   # ≈1.5 min, usa todos los núcleos
python src/e_proyecciones_ron/proyeccion.py   # ≈3 min
python src/e_proyecciones_ron/otros_modelos.py  # los demás modelos del curso (varios minutos)
python src/e_proyecciones_ron/graficas.py     # reports/e_ron_proyecciones.html
python src/e_proyecciones_ron/informe.py      # reports/e_ron_informe.html (≈2 min: corre las pruebas)
```

---

## 1. Datos y series

**Fuente:** `data/iowa_mensual_marca.parquet`, filtrado a `familia == "Ron"`. Es *sell-in*: ventas del estado de Iowa a las tiendas.

**13 series mensuales**, de enero de 2012 a octubre de 2026 (178 meses), en litros y en dólares:

| Grupo | Series | Columna |
|---|---|---|
| ron | Ron (todo) | — |
| linea | Ron blanco, especiado, saborizado, oro / añejo | `segmento_ron` |
| formato | Ron mini (≤100 ml), 200–375 ml, 750 ml, 1 L, 1.75 L o más | `formato` |
| marca | Bacardi, Captain Morgan, Malibu | `marca` |

**Mismas definiciones que el EDA** (`src/06_eda_exploracion.py`) y que el bloque B. "Ron Bacardi" es `familia == "Ron"` y `marca == "Bacardi"`, y las líneas y los formatos son las mismas categorías.

**Revisiones:**
- No hay meses faltantes ni en cero. Si los hubiera, `cargar_panel()` falla: no se interpola (trampa 6 de `HANDOFF.md` §4).
- Las cuatro líneas suman exactamente el ron.

**Por qué mensual y no anual:** con años solo hay 14 observaciones completas (2012–2025). Con meses hay 178. El modelo se ajusta con meses y los totales anuales se arman sumando meses, lo que también aprovecha los diez meses reales de 2026.

### Trampa de los minis (difiere del EDA)

El EDA dice que los litros de los minis son comparables entre años y que solo las botellas no lo son. La serie mensual muestra otra cosa: cae de unos 4,000 L al mes (julio de 2019) a unos 400 L (agosto de 2019) y se queda ahí. Es el cambio en cómo se registraban los minis (trampa 3 de `HANDOFF.md` §4), no una caída real, así que **los litros tampoco son comparables** antes y después de agosto de 2019. Por eso:

- la serie de minis lleva una indicadora `registro_minis` (1 desde agosto de 2019);
- en la validación, los minis solo se evalúan con orígenes desde 2020 (el corte no se puede anticipar), y quedan fuera de las métricas agregadas y de la calibración conformal;
- su intervalo es aproximado (columna `intervalo_aproximado`). Son 0.2% de los litros del ron.

## 2. Variables temporales (notas 4.8.1)

Son las mismas para todas las series y se conocen de antemano para cualquier mes futuro, así que no hay fuga de información.

| Variable | Qué es |
|---|---|
| `tendencia` | Años desde enero de 2012 (0, 1/12, 2/12, …). En log, su coeficiente es el % de cambio anual. |
| `mes_2` … `mes_12` | Indicadoras del mes del año (enero es la referencia): la estacionalidad. |
| `dias_habiles` | Lunes a viernes menos los festivos federales entre semana. El estado surte en días hábiles. Se reusa el calendario del bloque B. |
| `festivos` | Número de festivos federales entre semana en el mes. |
| `pandemia` | 1 de marzo de 2020 a diciembre de 2021, 0 en otro caso; en el futuro vale 0. |
| `registro_minis` | 1 desde agosto de 2019; solo en la serie de minis. |

**La variable objetivo es log(litros).**
- La tendencia queda como un % anual constante.
- La proyección nunca es negativa.
- El error es relativo, igual para series grandes y chicas (notebook 05: log para variables que cambian en proporción).

Al volver a litros con `exp`, el resultado es la mediana, no la media. Con errores de ±10%, la diferencia es menor a 1%.

## 3. Modelos

Se comparan cinco modelos con la misma validación, más los demás modelos de regresión del curso (§4.2). Ninguno es mejor en todos los problemas, así que se elige comparando (No Free Lunch, notas 4.5).

### 3.1 Baseline: repetir el último año
Cada mes futuro vale lo mismo que ese mes en los últimos 12 meses observados. Cumple el papel del `DummyRegressor` del notebook 01: todo modelo tiene que ganarle.

### 3.2 Regresión lineal (notebook 02)
Una regresión por serie, por mínimos cuadrados:

```
log(litros_t) = b0 + b1·tendencia_t + Σ_m c_m·[mes_t = m] + d·dias_habiles_t + f·festivos_t + e·pandemia_t + error_t
```

Sirve de referencia para ver qué aportan la regularización y los árboles.

### 3.3 Ridge (notebooks 04, 05 y 09): los dos escenarios del plan
- **El modelo:** la misma ecuación, pero minimizando RSS + α·Σβ², que encoge los coeficientes y estabiliza la estimación cuando las variables se parecen entre sí.
- **Escalamiento:** las variables se estandarizan dentro de un `Pipeline(StandardScaler, Ridge)`. Así la media y la desviación salen solo de los meses de entrenamiento (notebook 05; trampa 7).
- **Elección de α:** `GridSearchCV` sobre 13 valores de 10⁻³ a 10³ con `TimeSeriesSplit(5)`. Es la validación cruzada del notebook 09 adaptada al tiempo: cada pliegue entrena con meses anteriores y valida con los siguientes. Barajar meses metería el futuro en el entrenamiento (data leakage, notas 2.10). Los α elegidos van de 0.001 a 31.6.

**Dos escenarios, con el mismo modelo y distinta ventana de entrenamiento:**

| Escenario | Entrena con | En la proyección final |
|---|---|---|
| `tendencia_larga` | todos los meses desde enero de 2012 | ene 2012 – oct 2026 |
| `tendencia_reciente` | los últimos 60 meses (ventana móvil de 5 años) | nov 2021 – oct 2026: después de la pandemia |

### 3.4 Ridge + Gradient Boosting sobre los residuos (notebook 16)
Los árboles y KNN **no extrapolan** (notebooks 06 y 08): fuera del rango visto repiten el valor de la hoja extrema, así que no pueden proyectar una tendencia a 2030. Tus apuntes (§3.4 y la sección del bloque B) recomiendan usarlos sobre **los residuos de una tendencia**. Así se hizo:

1. La Ridge de tendencia larga da la tendencia y la estacionalidad.
2. Un `HistGradientBoostingRegressor` (`random_state=42`) aprende lo que la Ridge dejó en el residuo, solo con calendario: mes, días hábiles, festivos y pandemia. No ve la tendencia, así que no tiene que extrapolar nada. Sirve para captar interacciones que la Ridge, aditiva, no ve; por ejemplo, que un día hábil de más pese distinto en diciembre.
3. Sus hiperparámetros (profundidad 2–3, tasa de aprendizaje 0.03–0.1, 100–300 árboles) se eligen con `TimeSeriesSplit(5)`.
4. Proyección = Ridge + boosting, en log.

### Qué estimó la Ridge

Con toda la serie (`reports/e_ron_tendencias.csv`), en % por año y controlando mes, días hábiles, festivos y pandemia:

| Serie | Tendencia larga | Tendencia reciente |
|---|---|---|
| Ron | −1.3% | −5.4% |
| Ron blanco | −3.9% | −5.2% |
| Ron especiado | −0.7% | −4.1% |
| Ron saborizado | +0.6% | −6.6% |
| Ron oro / añejo | −2.5% | −4.9% |
| Ron 200–375 ml | +4.3% | −1.4% |
| Ron 750 ml | −3.1% | −7.8% |
| Ron 1 L | −3.4% | −6.6% |
| Ron 1.75 L o más | +0.8% | −2.5% |
| Bacardi | −2.6% | −5.0% |
| Captain Morgan | −1.4% | −5.9% |
| Malibu | +2.8% | −3.5% |

Con la tendencia reciente, todo el ron cae. Con la larga, el saborizado, los formatos chicos, el 1.75 L y Malibu crecen, porque pesan los años de crecimiento de 2012 a 2021.

## 4. Validación: temporal y al mismo horizonte que la proyección

La proyección final parte de **octubre de 2026**. La validación repite esa misma situación en el pasado. Es el split temporal que tus apuntes piden en lugar del `KFold` aleatorio del curso (§4, bloque B):

- **Origen:** octubre del año T, con T = 2016 a 2024. Cada modelo se entrena **solo** con los meses hasta octubre de T, incluida la elección de α y de los hiperparámetros del boosting.
- **Proyección:** de noviembre de T a diciembre de 2025.
- **Totales anuales:**
  - el año T (horizonte 0) son los diez meses reales más los dos proyectados, igual que 2026;
  - los años T+1 a T+4 (horizontes 1 a 4) son los doce meses proyectados. **2030 es el horizonte 4.**
- **Casos:** 9, 9, 8, 7 y 6 orígenes para los horizontes 0 a 4, por 12 series (sin minis).
- **Métricas del total anual** (notebook 07):
  - MAPE (las series están lejos de cero, así que no se vuelve inestable);
  - sesgo (error con signo; positivo = sobreestimó);
  - mejora contra el baseline = 1 − MAPE del modelo / MAPE del baseline.

**MAPE en litros** (`reports/e_ron_validacion_horizonte.csv`):

| Horizonte | Baseline | Lineal | Ridge t. larga | Ridge + boosting | Ridge t. reciente |
|---|---|---|---|---|---|
| 1 año | 6.5% | 6.5% | 6.4% | 6.5% | 6.1% |
| 2 años | 10.2% | 8.2% | 8.1% | 8.1% | 8.7% |
| 3 años | 12.2% | 9.2% | 9.0% | 9.0% | 10.3% |
| 4 años (2030) | 15.0% | 10.4% | 10.4% | 10.4% | 12.0% |

**Lectura:**
- **A 1 año,** los modelos casi empatan con el baseline.
- **A 2–4 años,** los modelos con tendencia larga tienen entre 20% y 31% menos error que el baseline y le ganan en 59% a 68% de los casos.
- **Lineal, Ridge y Ridge + boosting dan casi lo mismo.** Con solo 15 variables y más de 100 meses, la regularización casi no cambia los coeficientes, y en el residuo no queda estructura de calendario que los árboles puedan aprovechar. Siguiendo el criterio de tus apuntes (§3.5: también cuentan la interpretabilidad y la estabilidad), se reporta la **Ridge** como modelo principal: su tendencia se lee directo como % anual. La lineal y la de boosting quedan como comparación.

**La advertencia importante** (`reports/e_ron_validacion_reciente.csv`): al separar por año objetivo, en **2023–2025 todos los modelos sobreestimaron**. A 2–4 años, la tendencia larga sobreestimó 9% y el baseline entre 12% y 14%. La caída del ron se aceleró después de 2021 y ningún modelo entrenado antes la anticipa.

La tendencia reciente salió peor en esos cortes, pero porque sus ventanas de 5 años contenían el auge de 2020–2021. En la proyección final su ventana ya es toda posterior a la pandemia, y la validación no puede juzgar del todo ese escenario. Por eso se reportan los dos escenarios.

### 4.1 La proyección central es el baseline

Mismo criterio que la parte del mercado, el tequila, el whisky y el vodka (`src/e_proyecciones/README.md`, Ramsés): un modelo reemplaza al baseline solo si mejora en todos los horizontes. Aquí ninguno lo hace.
- **La unidad es el corte, no cada serie.** El ron contiene a sus líneas, formatos y marcas, y sus errores se mueven juntos (correlación media de 0.6). En cada corte se promedia el error de las 12 series y se mide la dispersión entre cortes (`reports/e_ron_otros_modelos.csv`).
- **Mejora de la Ridge con tendencia larga contra el baseline, en puntos de MAPE:** a 1 año, 0.0 ± 2.4 (9 cortes); a 4 años, +4.6 ± 4.0 (6 cortes).
- **Esa ventaja viene de los cortes de 2019 a 2021**, cuando el baseline repetía años de la pandemia. Sin ellos, la mejora es −0.7 ± 2.0 a 1 año y +1.4 ± 2.8 a 4 años (3 cortes): la dispersión es mayor que la mejora. La proyección final parte de un año normal, así que esa es la comparación que importa.

Por eso la **central** es repetir los últimos 12 meses (noviembre de 2025 a octubre de 2026), plana a propósito. La **tendencia larga** y la **tendencia reciente** son escenarios: "si el ron regresa a su ritmo de 2012–2026" y "si sigue la caída de después de la pandemia".

### 4.2 Los demás modelos del curso

`modelos_clase.py` y `otros_modelos.py` prueban los demás modelos de regresión del temario con la misma validación, las mismas variables temporales y log(litros). Los hiperparámetros se eligen con `GridSearchCV` y `TimeSeriesSplit(5)`. No cambian la proyección oficial.

| Modelo | Del curso | MAPE a 1 año | MAPE a 4 años |
|---|---|---|---|
| Baseline | 01 | 6.5% | 15.0% |
| Ridge, tendencia larga | 04, 05, 09 | 6.4% | 10.4% |
| Lasso | 04 | 6.7% | 10.7% |
| Ridge con tendencia² (polinomial) | 03, 05 | 6.7% | 15.2% |
| KNN directo | 06 | 9.8% | 15.8% |
| Árbol directo | 08 | 8.1% | 15.4% |
| Random Forest directo | 16 | 7.2% | 15.0% |
| Gradient Boosting directo | 16 | 6.4% | 15.8% |
| Red neuronal (MLP) directa | 17 | 36.1% | 37.0% |
| Ridge + KNN / árbol / Random Forest / MLP en residuos | 06, 08, 16, 17 | 6.5% | 10.3–10.4% |

- **Lineal, Ridge y Lasso dan lo mismo:** con 16 variables y más de 100 meses, la penalización casi no cambia los coeficientes.
- **Los modelos de árboles y KNN directos no extrapolan:** para 2030 repiten lo que vieron al final del entrenamiento y quedan como el baseline o peor.
- **La tendencia² se extrapola de más** a 4 años (sobreajuste, notebook 03).
- **La red neuronal directa es inestable** con 100 a 170 meses. Es `MLPRegressor` de scikit-learn, la misma red densa del notebook 17, porque TensorFlow no está en el entorno del equipo. Solo se probó una arquitectura chica (16 y 8 neuronas) con 3 valores de regularización.
- **Sobre los residuos, todos dan lo mismo que la Ridge sola:** en el residuo no queda patrón de calendario que aprender.

**Rebote de la tendencia larga:** en Malibu y el saborizado, que crecieron hasta 2021 y caen desde entonces, la tendencia larga regresa a la de 2012–2021. Malibu pasa de 257 mil L en 2026 a 295 mil L en 2027. Ese rebote es un supuesto del modelo, no algo que muestren los datos recientes.

## 5. Intervalos conformales (notebook 18, notas 4.7)

Se usa Split Conformal, uno por modelo y horizonte:

1. **Score de no conformidad:** |log(proyectado) − log(real)| del total anual en la validación, es decir, el error relativo.
2. **Factor de cada serie (f):** en cada horizonte, el score medio de la serie entre el score medio de las 12 series; f es el promedio de esas razones en los horizontes 0 a 4 (`reports/e_ron_conformal_series.csv`). Con la tendencia larga, Malibu tiene f ≈ 1.6 y el ron total f ≈ 0.7.
3. **Calibración:** para cada modelo y horizonte se juntan los scores normalizados (score / f) de las 12 series y todos los orígenes (de 72 a 108). No es una partición aleatoria: son errores fuera de muestra de la validación temporal, como pide tu apunte §4.
4. **Cuantil conforme** con la corrección de muestra finita y el mismo código del notebook 18: `np.quantile(scores, ⌈(n+1)(1−α)⌉/n, method="higher")`. Con la interpolación de numpy, este valor es igual o un poco mayor que el ⌈(n+1)(1−α)⌉-ésimo score más chico, así que es ligeramente conservador.
5. **Intervalo:** proyección × exp(±q·f). Se abre con el horizonte (q) y con la volatilidad de la serie (f).
6. **Revisión de calibración:** la cobertura se mide dejando fuera un origen a la vez; f y q se recalculan sin ese origen (`reports/e_ron_conformal.csv` y `reports/e_ron_conformal_series.csv`).

**Por qué un ancho por serie** (idea de la parte de Ramsés, `src/e_proyecciones/README.md`, donde el tequila quedaba mal cubierto con un ancho común): con el mismo ancho para las 12 series, la cobertura global era la nominal, pero no la de cada serie. Al 80%, la cobertura de las 12 series iba de 59% a 100% según la serie y el modelo (central o escenarios); las series volátiles (Malibu, el saborizado, el 750 ml) quedaban muy abajo y el ron total muy arriba. Con el factor va de 69% a 90%, y la global se mantiene cerca de la nominal. Un cuantil propio de cada serie no sirve: con 6 errores a 4 años sería el error máximo.

**Advertencias:**
- La garantía supone intercambiabilidad, que una serie con tendencia no cumple del todo (notas 4.7), así que la cobertura es aproximada.
- El factor de cada serie se estima con pocos errores (6 a 9 orígenes por horizonte) y supone que la volatilidad relativa de cada serie se mantiene.
- Los errores de las series no son independientes (correlación media de 0.6 entre series; el ron contiene a sus líneas, formatos y marcas), así que hay menos información de la que sugieren los 72 a 108 scores.
- Los años recientes se sobreestimaron, así que el riesgo está sobre todo hacia abajo.

## 6. Coherencia

Revisada en `reports/e_ron_coherencia.csv`:
- **Las líneas suman el ron.** La suma de las cuatro líneas proyectadas contra la proyección directa del ron difiere menos de 0.2% en 2030 con la tendencia larga y 3.3% con la reciente.
- **Bacardi de abajo hacia arriba:** litros proyectados de cada línea × la parte de Bacardi en esa línea en los últimos 12 meses (blanco 51.6%, oro / añejo 32.3%, saborizado 17.0%, especiado 0.2%; supuesto: se mantiene). En 2030 difiere de la proyección directa de Bacardi entre −1.7% y +2.3%. Que coincidan dice que la caída de Bacardi se explica por la caída de sus líneas, como encontró el EDA.

## 7. Resultados: 2030 contra 2025, en litros

La central (baseline) es el total de noviembre de 2025 a octubre de 2026, el mismo cada año de 2027 a 2030.

| Serie | Central (IC 80%, miles de L) | Tendencia larga | Tendencia reciente |
|---|---|---|---|
| Ron | −2.5% (1,857–2,540) | −2% | −24% |
| Bacardi | −3.5% (260–388) | −7% | −21% |
| Captain Morgan | +2.0% (771–1,096) | −8% | −26% |
| Malibu | −0.8% (172–358) | +29% | −12% |

La tabla completa, con intervalos, está en `reports/e_ron_proyecciones.html`.

## 8. Salidas

| Archivo | Qué es |
|---|---|
| `data/proyecciones_2030_ron.parquet` | Contrato de la Parte 3, con las columnas de `data/proyecciones_2030.parquet` de Ramsés: `serie, anio, escenario, modelo, litros, li_80, ls_80`, más `grupo, li_95, ls_95`. `escenario` ∈ central (`modelo` = ingenuo, el baseline), larga y reciente (`modelo` = ridge_tendencia). Los tres llevan intervalo. La lineal y la Ridge + boosting quedan solo en `reports/e_ron_proyecciones.csv`. |
| `reports/e_ron_proyecciones.csv` | Lo mismo en litros y dólares, con el real de 2025 y el cambio %. |
| `reports/e_ron_otros_modelos.csv`, `reports/e_ron_otros_modelos_detalle.csv` | Los demás modelos del curso: MAPE y mejora contra el baseline por corte, por modelo y horizonte. |
| `reports/e_ron_validacion_*.csv` | Detalle por origen, resumen por serie, por horizonte y por periodo (antiguo contra reciente). |
| `reports/e_ron_conformal.csv` | Cuantiles conformes (normalizados) y cobertura, con la del ancho común para comparar. |
| `reports/e_ron_conformal_series.csv` | Factor de cada serie y su cobertura, con el ancho por serie y con el común. |
| `reports/e_ron_tendencias.csv` | Tendencia y efectos de calendario de cada Ridge. |
| `reports/e_ron_coherencia.csv` | Las dos revisiones de coherencia. |
| `reports/e_ron_proyecciones.html` | Gráficas y tablas para el reporte. |
| `reports/e_ron_informe.html` | **Informe explicativo**: resultados, todas las pruebas (con el resultado de pytest), investigación con fuentes externas y referencias. |

## 9. Lo que se usó de las notas del curso

| Tema | Dónde |
|---|---|
| Flujo base y baseline (notebook 01) | Baseline "repetir el último año"; todo modelo se compara contra él. |
| Regresión lineal (notebook 02) | Modelo `lineal`. |
| Ridge, escalamiento y `Pipeline` (notebooks 04 y 05) | Modelos `tendencia_larga` y `tendencia_reciente`. |
| Log para variables proporcionales (notebook 05) | Objetivo log(litros). |
| Variables temporales (notas 4.8.1) | Tendencia, mes, días hábiles, festivos, pandemia. Los rezagos de las notas no se usan: el equipo decidió no usar modelos autorregresivos. |
| Data leakage (notas 2.10) | Validación temporal; el escalador y los hiperparámetros se ajustan solo con entrenamiento. |
| Métricas (notebook 07) | MAPE y sesgo del total anual. |
| Validación cruzada y búsqueda de hiperparámetros (notebook 09) | `GridSearchCV` con `TimeSeriesSplit`, no `KFold`. |
| Árboles no extrapolan (notebooks 06 y 08) y Gradient Boosting (notebook 16) | Modelo `ridge_boosting`: el boosting solo modela los residuos. |
| Polinomial y sobreajuste (03), Lasso (04), KNN (06), árboles (08), Random Forest y boosting (16), MLP (17) | Comparación en `otros_modelos.py` (§4.2), directos y sobre los residuos. |
| No Free Lunch (notas 4.5) | Se comparan 16 modelos con la misma validación. |
| Conformal y calibración (notebook 18, notas 4.7) | Intervalos y su revisión de cobertura. |
| La importancia no es causalidad (notas 4.8) | Las tendencias describen; no dicen por qué cae el ron. |

## 10. Limitaciones

- Es *sell-in* (estado → tienda), no venta al consumidor. Solo Iowa.
- Pocos orígenes de validación (6 a 9) y la pandemia cae en medio.
- Las variables son solo de calendario: el modelo no sabe de precios, lanzamientos ni campañas. Proyecta "si sigue la tendencia".
- La tendencia larga supone que la caída desde 2022 es pasajera. La reciente supone que sigue. En la validación de 2023–2025, la realidad quedó por debajo de todos los modelos.
- `exp` del pronóstico en log da la mediana, no la media (diferencia < 1%).
