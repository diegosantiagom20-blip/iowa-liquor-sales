# Parte 3 (ron): cómo se hicieron las proyecciones a 2029

## Qué se estima

Los **litros que se venderán cada año de 2026 a 2029** en 13 series del ron de Iowa: una central con intervalo y dos escenarios, también en dólares. En la salida, como en la parte de Ramsés, los dólares son la variable principal y los litros, la alternativa; el análisis de este documento se hace en litros. 2026 es el año en curso: diez meses reales (enero a octubre) más noviembre y diciembre estimados.

Alcance de esta carpeta, dentro de la Parte 3 de `PLAN.md`:
- el ron y sus cuatro líneas (blanco, especiado, saborizado, oro / añejo);
- los formatos del ron;
- Bacardi, Captain Morgan y Malibu.

El mercado, el tequila, el whisky y el vodka los proyecta Ramsés (`src/e_proyecciones/`). **Esta parte está homologada con la suya** (13 de diciembre): mismo horizonte (cierre de 2026 y 2027–2029), mismos cortes de validación, misma regla para la central, escenario reciente con el mismo quiebre de 2022, escenarios sin intervalo y las mismas columnas de salida. Lo que difiere, y por qué, está en §3.3 (escenarios), §4.1 (la central es distinta porque las series son otras) y §5 (método del intervalo).

Los seis modelos propios usan solo **variables temporales**: no son modelos de series de tiempo (ARIMA, Holt-Winters) ni autorregresivos, y cada mes se predice con su calendario. **Además se prueban los modelos de Ramsés** (§3.5). El criterio de la central es el modelo que mejor predice estas series (decisión de Miranda, 13 de diciembre), y la regla eligió dos de los suyos: `ridge_var` en litros y `ensamble` en dólares. `ridge_var` usa el crecimiento de hace 12 meses.

Para correrlo, desde la raíz del repo:

```
python src/e_proyecciones_ron/series.py       # revisa las series (opcional)
python src/e_proyecciones_ron/validacion.py   # ≈1.5 min, usa todos los núcleos
python src/e_proyecciones_ron/proyeccion.py   # ≈4 min
python src/e_proyecciones_ron/otros_modelos.py  # los demás modelos del curso (≈2 min)
python src/e_proyecciones_ron/modelos_ramses.py # los 5 modelos de Ramsés con el ron (≈30 s)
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

Se comparan seis modelos con la misma validación, más los demás modelos de regresión del curso (§4.2). Ninguno es mejor en todos los problemas, así que se elige comparando (No Free Lunch, notas 4.5).

### 3.1 Baseline: repetir el último año
Cada mes futuro vale lo mismo que ese mes en los últimos 12 meses observados. Cumple el papel del `DummyRegressor` del notebook 01: todo modelo tiene que ganarle.

### 3.2 Regresión lineal (notebook 02)
Una regresión por serie, por mínimos cuadrados:

```
log(litros_t) = b0 + b1·tendencia_t + Σ_m c_m·[mes_t = m] + d·dias_habiles_t + f·festivos_t + e·pandemia_t + error_t
```

Sirve de referencia para ver qué aportan la regularización y los árboles.

### 3.3 Ridge (notebooks 04, 05 y 09): los dos escenarios
- **El modelo:** la misma ecuación, pero minimizando RSS + α·Σβ², que encoge los coeficientes y estabiliza la estimación cuando las variables se parecen entre sí.
- **Escalamiento:** las variables se estandarizan dentro de un `Pipeline(StandardScaler, Ridge)`. Así la media y la desviación salen solo de los meses de entrenamiento (notebook 05; trampa 7).
- **Elección de α:** `GridSearchCV` sobre 13 valores de 10⁻³ a 10³ con `TimeSeriesSplit(5)`. Es la validación cruzada del notebook 09 adaptada al tiempo: cada pliegue entrena con meses anteriores y valida con los siguientes. Barajar meses metería el futuro en el entrenamiento (data leakage, notas 2.10). Los α elegidos van de 0.001 a 31.6.

**Tres versiones, con el mismo modelo:**

| Modelo | Qué cambia | Papel | En la proyección final |
|---|---|---|---|
| `tendencia_larga` | entrena con todos los meses desde enero de 2012 | escenario **larga** | ene 2012 – oct 2026 |
| `tendencia_reciente` | todos los meses desde 2012 más `tendencia_post` = años desde enero de 2022 (0 antes): una segunda pendiente después de la pandemia | escenario **reciente** | la pendiente que sigue es la posterior a 2022 |
| `ventana_reciente` | entrena solo con los últimos 60 meses (ventana móvil de 5 años) | comparación (fue la central hasta que se probaron los modelos de Ramsés) | nov 2021 – oct 2026 |

El escenario reciente usa la **misma definición que Ramsés** (`t_post` en `src/e_proyecciones/modelos_proyeccion.py`, quiebre en enero de 2022). Antes, el escenario reciente de esta parte era la ventana de 5 años; se conserva como modelo porque, a diferencia del quiebre, se puede validar con todos los cortes.

**Diferencia con Ramsés:** sus escenarios usan `ridge_var` (§3.5), sin y con régimen posterior a 2022. Aquí los escenarios siguen siendo la Ridge con tendencia; corrido con su código sobre el ron, su escenario reciente difiere del quiebre de aquí en 6% o menos en 2029 en el ron, Bacardi y el ron blanco.

### 3.4 Ridge + Gradient Boosting sobre los residuos (notebook 16)
Los árboles y KNN **no extrapolan** (notebooks 06 y 08): fuera del rango visto repiten el valor de la hoja extrema, así que no pueden proyectar una tendencia. Tus apuntes (§3.4 y la sección del bloque B) recomiendan usarlos sobre **los residuos de una tendencia**. Así se hizo:

1. La Ridge de tendencia larga da la tendencia y la estacionalidad.
2. Un `HistGradientBoostingRegressor` (`random_state=42`) aprende lo que la Ridge dejó en el residuo, solo con calendario: mes, días hábiles, festivos y pandemia. No ve la tendencia, así que no tiene que extrapolar nada.
3. Sus hiperparámetros (profundidad 2–3, tasa de aprendizaje 0.03–0.1, 100–300 árboles) se eligen con `TimeSeriesSplit(5)`.
4. Proyección = Ridge + boosting, en log.

### 3.5 Los modelos de Ramsés: `ridge_var` (central en litros) y `ensamble` (central en dólares)

`modelos_ramses.py` corre los 5 modelos de `src/e_proyecciones/modelos_proyeccion.py` con su código, sin cambios, sobre las series del ron. Usa los mismos cortes y la misma regla. Los modelos son `ingenuo`, `ridge_tendencia`, `ridge_var`, `gbm_var` y `ensamble`. Salida: `reports/e_ron_modelos_ramses.csv`.

- Su `ingenuo` es idéntico a nuestro baseline: diferencia de 0.0000% en 696 filas.
- Su `ridge_tendencia` y su `gbm_var` no cumplen la regla con el ron.
- Su `ridge_var` y su `ensamble` sí la cumplen. Se integraron a `modelos.py` (`modelo_ramses`), que llama a su `proyectar` con el escenario larga.

**`ridge_var`.** Es una Ridge sobre el crecimiento interanual g_t = log y_t − log y_{t−12} de cada serie.
- **Variables:** los crecimientos de hace 12 meses de las 12 series sin minis (la idea de un VAR en el rezago estacional), el cambio de la indicadora de pandemia y el cambio en días hábiles.
- **Proyección:** año por año, de forma recursiva.
- **Rezagos:** Ridge los deja casi en cero (coeficiente máximo ≈ 0.06, estandarizado). En la práctica la proyección **crece al ritmo interanual promedio del entrenamiento**: en litros, −1.6% al año en el ron, desde 2014.

**`ensamble`.** Es el promedio mes a mes del baseline y el `ridge_var`, o sea, "crecer a la mitad del ritmo promedio". Ramsés lo agregó después de ver su validación. Para el ron no hay ese problema: el modelo ya estaba definido con otras series, así que esta es una prueba fuera de muestra.

**Minis.** Su cambio de registro (agosto de 2019) contaminaría los crecimientos. Por eso quedan fuera del sistema y se proyectan solos, solo con los meses desde agosto de 2019. Hacen falta 48 meses (24 se pierden al calcular g_t y g_{t−12}). Así, con estos dos modelos, los minis se validan con los cortes de 2023 y 2024, y su intervalo es aproximado, como antes.

### Qué estimó la Ridge

Con toda la serie (`reports/e_ron_tendencias.csv`), en % por año y controlando mes, días hábiles, festivos y pandemia:

| Serie | Desde 2012 | Pendiente desde 2022 (quiebre) | Últimos 5 años |
|---|---|---|---|
| Ron | −1.3% | −5.0% | −5.4% |
| Ron blanco | −3.9% | −6.1% | −5.2% |
| Ron especiado | −0.7% | −3.7% | −4.1% |
| Ron saborizado | +0.6% | −6.8% | −6.6% |
| Ron oro / añejo | −2.5% | −6.0% | −4.9% |
| Ron 200–375 ml | +4.3% | −0.6% | −1.4% |
| Ron 750 ml | −3.1% | −9.0% | −7.8% |
| Ron 1 L | −3.4% | −6.7% | −6.6% |
| Ron 1.75 L o más | +0.8% | −2.7% | −2.5% |
| Bacardi | −2.6% | −4.9% | −5.0% |
| Captain Morgan | −1.4% | −6.0% | −5.9% |
| Malibu | +2.8% | −4.5% | −3.5% |

Con el quiebre y con la ventana de 5 años casi todo el ron cae, a un ritmo parecido. Con la tendencia desde 2012, el saborizado, los formatos chicos, el 1.75 L y Malibu crecen, porque pesan los años de crecimiento de 2012 a 2021.

## 4. Validación: en la misma posición que la proyección (igual que Ramsés)

La proyección real parte de **octubre de 2026** y llega a **2029**. La validación repite esa situación en el pasado, con los mismos cortes y horizontes que `src/e_proyecciones/validacion.py`:

- **Corte:** octubre del año T, con T = 2017 a 2024. Cada modelo se entrena **solo** con los meses hasta octubre de T, incluida la elección de α y de los hiperparámetros del boosting.
- **Proyección:** de noviembre de T a diciembre de 2025.
- **Totales anuales:**
  - el año T (horizonte 0) son los diez meses reales más los dos proyectados, igual que 2026;
  - los años T+1 a T+3 (horizontes 1 a 3) son los doce meses proyectados. **2029 es el horizonte 3.**
- **Cortes:** 8 a 0 y 1 año, 7 a 2 años y 6 a 3 años, por 12 series (sin minis). La Ridge con quiebre solo se valida con los cortes de 2023 y 2024, como el escenario reciente de Ramsés: antes casi no hay meses después del quiebre.
- **Métricas del total anual** (notebook 07): MAPE, sesgo (positivo = sobreestimó) y mejora contra el baseline.

**MAPE en litros** (`reports/e_ron_validacion_horizonte.csv`):

| Horizonte | Baseline | Lineal | Ridge desde 2012 | Ridge + boosting | Ridge últimos 5 años | `ridge_var` (central) | `ensamble` |
|---|---|---|---|---|---|---|---|
| 0 (cierre del año) | 1.5% | 1.7% | 1.6% | 1.7% | 1.6% | 1.1% | 1.2% |
| 1 año | 6.8% | 6.8% | 6.7% | 6.7% | 6.3% | 5.7% | 5.9% |
| 2 años | 10.9% | 8.4% | 8.4% | 8.5% | 9.1% | 8.2% | 9.0% |
| 3 años (2029) | 13.1% | 9.5% | 9.3% | 9.4% | 10.8% | 10.0% | 11.0% |

La Ridge con quiebre, con solo 2 cortes, tiene 7.4% a 1 año y 13.8% a 2 años; no es comparable con las demás.

**Lectura:**
- **A 1 año,** los modelos propios casi empatan con el baseline. Los de Ramsés tienen menos error (5.7% y 5.9%).
- **A 2–3 años,** los modelos con tendencia desde 2012 tienen menos error que el baseline.
- **Lineal, Ridge y Ridge + boosting dan casi lo mismo.** Con 15 variables y más de 100 meses, la regularización casi no cambia los coeficientes, y en el residuo no queda estructura de calendario.

**La advertencia importante** (`reports/e_ron_validacion_reciente.csv`): al separar por año objetivo, en **2023–2025 todos los modelos sobreestimaron**. A 3 años, el `ridge_var` sobreestimó 12.1%, la Ridge de 5 años 10.5%, la de 2012 9.0% y el baseline 14.0%. La caída del ron se aceleró después de 2021 y ningún modelo entrenado antes la anticipa.

### 4.1 La regla de la central (la de Ramsés)

Se usa la regla de `validacion.elegir_central` de Ramsés, copiada en `validacion.elegir_central` de esta carpeta, fijada antes de ver los resultados del ron:
- **La unidad es el corte, no cada serie.** El ron contiene a sus líneas, formatos y marcas, y sus errores se mueven juntos. En cada corte se promedia el error de las 12 series y se mide la dispersión entre cortes (`reports/e_ron_validacion_vs_baseline.csv`, mismas columnas que el de Ramsés).
- **Un modelo reemplaza al baseline solo si mejora en promedio en los horizontes 1, 2 y 3, con todos los cortes y con los cortes de 2020 en adelante.** El horizonte 0 no cuenta. Un modelo sin los tres horizontes en los dos periodos (la Ridge con quiebre) no puede reemplazarlo. Si varios cumplen, gana el de mayor mejora promedio.

**Mejora contra el baseline, en puntos de MAPE (promedio ± desviación entre cortes):**

| Cortes | Horizonte | Lineal | Ridge desde 2012 | Ridge + boosting | Ridge últimos 5 años | `ridge_var` | `ensamble` |
|---|---|---|---|---|---|---|---|
| Todos | 1 | −0.0 ± 2.7 | +0.1 ± 2.5 | +0.1 ± 2.5 | +0.5 ± 1.9 | +1.1 ± 1.1 | +0.9 ± 0.7 |
| Todos | 2 | +2.5 ± 3.4 | +2.5 ± 3.2 | +2.4 ± 3.2 | +1.8 ± 2.2 | +2.7 ± 2.4 | +1.9 ± 1.8 |
| Todos | 3 | +3.7 ± 3.7 | +3.8 ± 3.6 | +3.8 ± 3.6 | +2.3 ± 1.2 | +3.2 ± 1.6 | +2.1 ± 1.1 |
| Desde 2020 | 1 | −0.2 ± 3.5 | −0.1 ± 3.2 | −0.2 ± 3.2 | +0.2 ± 2.4 | +0.9 ± 1.1 | +0.7 ± 0.8 |
| Desde 2020 | 2 | +4.1 ± 3.5 | +4.1 ± 3.4 | +4.0 ± 3.5 | +2.0 ± 2.8 | +3.5 ± 2.9 | +2.5 ± 2.2 |
| Desde 2020 | 3 | +5.9 ± 3.2 | +6.1 ± 3.1 | +6.0 ± 3.2 | +2.3 ± 1.4 | +3.7 ± 2.0 | +2.4 ± 1.6 |

**Resultado: en litros la central es el `ridge_var` de Ramsés.** Cumplen la regla el `ridge_var`, el `ensamble` y la Ridge de los últimos 5 años (`ventana_reciente`), y el `ridge_var` tiene la mayor mejora promedio. **Decisión de Miranda (13 de diciembre): la central es el modelo que mejor predice cada serie, no el mismo modelo en todas las partes.** Hay que reportarlo con sus salvedades:
- **Ventaja a 1 año:** con cortes desde 2020 es +0.9 ± 1.1 puntos y gana en 4 de 5 cortes. Es más clara que la de la Ridge de 5 años, que era la central antes (+0.2 ± 2.4; gana en 2 de 5).
- **Ritmo de la proyección:** crece al ritmo promedio desde 2014, más lento que la caída de 2021–2025 (§4, advertencia).
- **Pandemia:** a diferencia del mercado, en el ron los cortes de 2020 y 2021 castigan al baseline, que repite años de la pandemia. Parte de la ventaja a 2–3 años viene de ahí.

**En dólares la central es el `ensamble`.** Es el único que cumple la regla, y por poco: a 1 año, desde 2020, +0.1 ± 1.0 puntos. Es el mismo resultado que en el mercado, el tequila, el whisky y el vodka. En esas series, en litros ningún modelo cumple la regla y la central es el baseline.

### 4.2 Los demás modelos del curso

`modelos_clase.py` y `otros_modelos.py` prueban los demás modelos de regresión del temario con la misma validación, las mismas variables temporales y log(litros). Son los mismos que compara Ramsés (`src/e_proyecciones/comparar_modelos.py`) salvo LightGBM, que no está instalado en esta máquina (HistGradientBoosting y GBM cubren el boosting). Ramsés los corre sobre crecimientos con rezagos; aquí, sin rezagos, sobre niveles. Los hiperparámetros se eligen con `GridSearchCV` y `TimeSeriesSplit(5)`. No cambian la proyección oficial.

| Modelo | Del curso | MAPE a 1 año | MAPE a 3 años | ¿Cumple la regla? |
|---|---|---|---|---|
| Baseline | 01 | 6.8% | 13.1% | — |
| Ridge desde 2012 | 04, 05, 09 | 6.7% | 9.3% | no |
| Ridge últimos 5 años | 04, 05, 09 | 6.3% | 10.8% | sí |
| Lasso / Elastic Net | 04 | 6.9% | 9.6% | no |
| PCA + regresión (PCR) | 13 | 6.5% | 9.3% | sí |
| Ridge con tendencia² (polinomial) | 03, 05 | 6.9% | 11.6% | no |
| SVR con kernel RBF | 11 | 7.1% | 12.7% | no |
| KNN directo | 06 | 10.1% | 14.4% | no |
| Árbol directo | 08 | 8.3% | 14.3% | no |
| Random Forest / Extra Trees directos | 16 | 7.6% / 8.7% | 13.9% / 14.2% | no |
| Gradient Boosting directo | 16 | 6.8% | 14.6% | no |
| Red neuronal (MLP) directa | 17 | 40.2% | 42.1% | no |
| Ridge + KNN / árbol / Random Forest / MLP en residuos | 06, 08, 16, 17 | 6.8% | 9.3–9.4% | no |

- **PCR también cumple la regla** (+0.5 a 1 año desde 2020). No se usa como central: salió de comparar 15 modelos más, y entre tantos alguno gana por suerte. Ramsés tampoco elige la central entre los modelos de comparación.
- **Lineal, Ridge, Lasso y Elastic Net dan lo mismo:** la penalización casi no cambia los coeficientes.
- **Árboles, Random Forest, Extra Trees, boosting, SVR y KNN directos no extrapolan:** lejos de los datos vistos repiten lo del final del entrenamiento o regresan a la media, y quedan como el baseline o peor. Es lo mismo que encontró Ramsés.
- **La tendencia² se extrapola de más** (sobreajuste, notebook 03).
- **La red neuronal directa es inestable** con 100 a 170 meses. Es `MLPRegressor` de scikit-learn, porque TensorFlow no está en el entorno del equipo.
- **Sobre los residuos, todos dan lo mismo que la Ridge sola.**

**Rebote del escenario largo:** en Malibu y el saborizado, que crecieron hasta 2021 y caen desde entonces, la tendencia desde 2012 regresa a la de 2012–2021 (Malibu +25% de 2025 a 2029). Es un supuesto del modelo, no algo que muestren los datos recientes.

## 5. Intervalo conformal de la central (notebook 18, notas 4.7)

Como en Ramsés, solo la central lleva intervalo; los escenarios no. Se usa Split Conformal normalizado:

1. **Score de no conformidad:** |log(proyectado) − log(real)| del total anual en la validación (el `error_log` de Ramsés en valor absoluto).
2. **Factor de cada serie (f):** en cada horizonte, el score medio de la serie entre el score medio de las 12 series; f es el promedio de esas razones (`reports/e_ron_conformal_series.csv`). En la central, Malibu tiene f ≈ 1.5 y el ron total f ≈ 0.7.
3. **Calibración:** para cada horizonte se juntan los scores normalizados (score / f) de las 12 series y todos los cortes (72 a 96).
4. **Cuantil conforme** con la corrección de muestra finita del notebook 18: `np.quantile(scores, ⌈(n+1)(1−α)⌉/n, method="higher")`. **Como en Ramsés, el cuantil no baja con el horizonte** (máximo acumulado).
5. **Intervalo:** proyección × exp(±q·f). Para f = 1, al 80%: ±1.8% en 2026, ±9.3% en 2027, ±14.4% en 2028 y ±19.0% en 2029.
6. **Revisión:** la cobertura se mide dejando fuera un corte a la vez; f y q se recalculan sin ese corte. Al 80% sale entre 76% y 81% según el horizonte, y al 95% entre 95% y 96%.

**Comparación con el método de Ramsés.** Ramsés calcula, para cada serie y horizonte, el cuantil solo con los errores de esa serie (6 a 8). Con tan pocos, el cuantil al 80% es el error máximo y el del 95% no existe (infinito). Se midió su cobertura con las series del ron, dejando un corte fuera:

| Método | Cobertura al 80%, por serie (12 series) |
|---|---|
| Normalizado (oficial) | 72% a 90% |
| Solo los errores de cada serie (Ramsés) | 86% a 93%: más ancho de lo necesario |
| Un ancho común para todas | 59% (Malibu) a 100% |

Los dos métodos parten de la misma idea (un ancho propio por serie, porque el tequila o Malibu se equivocan mucho más). Aquí se pueden juntar las 12 series porque son muchas; con 4 series, Ramsés no tiene esa opción.

**Advertencias:**
- La garantía supone intercambiabilidad, que una serie con tendencia no cumple del todo, así que la cobertura es aproximada.
- El factor de cada serie se estima con pocos errores (6 a 8 cortes por horizonte).
- Los errores de las series no son independientes, así que hay menos información de la que sugieren los 72 a 96 scores.
- Los años recientes se sobreestimaron, así que el riesgo está sobre todo hacia abajo.

## 6. Coherencia

Revisada en `reports/e_ron_coherencia.csv`, en 2029:
- **Las líneas suman el ron.** La suma de las cuatro líneas proyectadas difiere de la proyección directa del ron 0.2% en la central, −0.1% en el escenario largo y 0.1% en el reciente.
- **Bacardi de abajo hacia arriba:** litros proyectados de cada línea × la parte de Bacardi en esa línea en los últimos 12 meses (blanco 51.6%, oro / añejo 32.3%, saborizado 17.0%, especiado 0.2%; supuesto: se mantiene). Difiere de la proyección directa de Bacardi −0.0% en la central, +0.3% en el escenario largo y −6.7% en el reciente. La caída de Bacardi se explica casi toda por la caída de sus líneas, como encontró el EDA.

## 7. Resultados: 2029 contra 2025, en litros

| Serie | Central: `ridge_var` (IC 80%, miles de L) | Escenario larga | Escenario reciente | Baseline, como referencia |
|---|---|---|---|---|
| Ron | −7.1% (1,834–2,338) | −0.8% | −19.0% | −2.5% |
| Ron blanco | −15.3% (340–421) | −11.9% | −22.3% | −5.0% |
| Bacardi | −11.7% (253–333) | −4.9% | −15.7% | −3.5% |
| Captain Morgan | −3.6% (702–1,074) | −6.0% | −26.8% | +2.0% |
| Malibu | +5.8% (203–346) | +25.5% | −13.6% | −0.8% |

En dólares (central: `ensamble`), 2029 contra 2025: el ron −2.6% y Bacardi −6.7%. Con la Ridge de 5 años, que era la central antes, en litros el ron caía 19.2% y Bacardi 16.8%.

La tabla completa, con intervalos, está en `reports/e_ron_proyecciones.html` y `reports/e_ron_informe.html`.

## 8. Salidas

| Archivo | Qué es |
|---|---|
| `data/proyecciones_2029_ron.parquet` | Contrato de la Parte 3, con las 8 columnas de `data/proyecciones_2029.parquet` de Ramsés, en el mismo orden (`serie, anio, variable, escenario, modelo, valor, li_80, ls_80`), más `grupo, li_95, ls_95`. `variable` ∈ `venta_usd` (la principal, primero) y `litros`. Años 2026–2029. `escenario` ∈ central, larga y reciente. La central sale de la regla en cada variable: en dólares `modelo` = `ensamble` y en litros `ridge_var`. Los escenarios usan `modelo` = `ridge_tendencia`. Como en Ramsés, solo la central lleva intervalo. Las dos tablas se pueden juntar. |
| `reports/e_ron_proyecciones.csv` | Todos los modelos, en litros y dólares, con el real de 2025, el cambio %, el intervalo de cada modelo y la columna `es_central`. |
| `reports/e_ron_validacion_vs_baseline.csv` | Mejora contra el baseline con el corte como unidad (columnas de Ramsés más `variable`). |
| `reports/e_ron_otros_modelos.csv`, `reports/e_ron_otros_modelos_detalle.csv` | Los demás modelos del curso: MAPE, mejora contra el baseline y si cumplen la regla. |
| `reports/e_ron_modelos_ramses.csv`, `reports/e_ron_modelos_ramses_detalle.csv` | Los 5 modelos de Ramsés con las series del ron: mejora contra el baseline y si cumplen la regla. |
| `reports/e_ron_validacion_*.csv` | Detalle por corte, resumen por serie, por horizonte y por periodo (antiguo contra reciente). |
| `reports/e_ron_conformal.csv` | Cuantiles conformes por modelo y horizonte y su cobertura con los tres métodos. |
| `reports/e_ron_conformal_series.csv` | Factor de cada serie y su cobertura con los tres métodos. |
| `reports/e_ron_tendencias.csv` | Tendencia y efectos de calendario de cada Ridge. |
| `reports/e_ron_coherencia.csv` | Las dos revisiones de coherencia. |
| `reports/e_ron_proyecciones.html` | Gráficas y tablas para el reporte. |
| `reports/e_ron_informe.html` | **Informe explicativo**: resultados, todas las pruebas (con el resultado de pytest), investigación con fuentes externas y referencias. |

## 9. Lo que se usó de las notas del curso

| Tema | Dónde |
|---|---|
| Flujo base y baseline (notebook 01) | Baseline "repetir el último año"; todo modelo se compara contra él. |
| Regresión lineal (notebook 02) | Modelo `lineal`. |
| Ridge, escalamiento y `Pipeline` (notebooks 04 y 05) | `tendencia_larga`, `tendencia_reciente` y `ventana_reciente`. |
| Log para variables proporcionales (notebook 05) | Objetivo log(litros). |
| Variables temporales (notas 4.8.1) | Tendencia, quiebre de 2022, mes, días hábiles, festivos, pandemia. Los seis modelos propios no usan rezagos; el `ridge_var` de Ramsés usa el crecimiento de hace 12 meses. |
| Data leakage (notas 2.10) | Validación temporal; el escalador y los hiperparámetros se ajustan solo con entrenamiento. |
| Métricas (notebook 07) | MAPE y sesgo del total anual. |
| Validación cruzada y búsqueda de hiperparámetros (notebook 09) | `GridSearchCV` con `TimeSeriesSplit`, no `KFold`. |
| Árboles no extrapolan (notebooks 06 y 08) y Gradient Boosting (notebook 16) | Modelo `ridge_boosting`: el boosting solo modela los residuos. |
| Polinomial (03), Lasso y Elastic Net (04), KNN (06), árboles (08), SVR (11), PCR (13), Random Forest, Extra Trees y boosting (16), MLP (17) | Comparación en `otros_modelos.py` (§4.2), directos y sobre los residuos. |
| No Free Lunch (notas 4.5) | Se comparan 21 modelos propios y los 5 de Ramsés con la misma validación. |
| Conformal y calibración (notebook 18, notas 4.7) | Intervalo de la central y su revisión de cobertura. |
| La importancia no es causalidad (notas 4.8) | Las tendencias describen; no dicen por qué cae el ron. |

## 10. Limitaciones

- Es *sell-in* (estado → tienda), no venta al consumidor. Solo Iowa.
- Pocos cortes de validación (6 a 8; 2 para el quiebre de 2022) y la pandemia cae en medio. El quiebre de 2022 se fija a mano, como en Ramsés.
- La ventaja de la central sobre el baseline a 1 año es chica frente a su dispersión: es la proyección con menos error en la validación, no una certeza. Y crece al ritmo promedio desde 2014, más lento que la caída de 2021–2025.
- Las variables son de calendario y, en el `ridge_var`, el crecimiento de hace 12 meses: el modelo no sabe de precios, lanzamientos ni campañas. Proyecta "si sigue el ritmo".
- El escenario largo supone que la caída desde 2022 es pasajera. En la validación de 2023–2025, la realidad quedó por debajo de todos los modelos.
- `exp` del pronóstico en log da la mediana, no la media (diferencia < 1%).
