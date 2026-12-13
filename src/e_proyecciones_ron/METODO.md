# Parte 3 (ron): cómo se hicieron las proyecciones a 2030

Alcance de esta carpeta, dentro de la Parte 3 de `PLAN.md`:
- el ron y sus cuatro líneas (blanco, especiado, saborizado, oro / añejo);
- los formatos del ron;
- Bacardi, Captain Morgan y Malibu.

El mercado, el tequila, el whisky y el vodka los proyecta otro integrante. Esta carpeta usa las mismas columnas de salida, así que las dos tablas se pueden juntar.

**Decisión del equipo:** no se usan modelos clásicos de series de tiempo (ARIMA, Holt-Winters). Se usan modelos de aprendizaje automático con **variables temporales** y, como modelo multivariado, un **VAR**.

Para correrlo, desde la raíz del repo (unos 40 s en total):

```
python src/e_proyecciones_ron/series.py       # revisa las series (opcional)
python src/e_proyecciones_ron/validacion.py   # ≈20 s, usa todos los núcleos
python src/e_proyecciones_ron/proyeccion.py   # ≈15 s
python src/e_proyecciones_ron/graficas.py     # reports/e_ron_proyecciones.html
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
| marca | Bacardi, Captain Morgan, Malibu | `marca` (igual que en el bloque B) |

**Revisiones:**
- No hay meses faltantes ni en cero. Si los hubiera, `cargar_panel()` falla: no se interpola (trampa 6 de `HANDOFF.md` §4).
- Las cuatro líneas suman exactamente el ron.

**Por qué mensual y no anual:** con años solo hay 14 observaciones completas (2012–2025). Con meses hay 178. El modelo se ajusta con meses y los totales anuales se arman sumando meses. Así también se aprovechan los diez meses reales de 2026.

**Variable principal:** litros. Los dólares, que mezclan volumen y precio, son la segunda vista (están en `reports/e_ron_proyecciones.csv`).

### Trampa de los minis

La serie de minis cae de unos 4,000 L al mes (julio de 2019) a unos 400 L (agosto de 2019) y se queda ahí. Es el cambio en cómo se registraban los minis (antes, como paquetes; trampa 3 de `HANDOFF.md` §4), no una caída real. Por eso:

- la Ridge de minis lleva una indicadora `registro_minis` (1 desde agosto de 2019);
- los minis no entran al VAR: con ellos, el VAR de formatos es inestable y sus proyecciones explotan;
- en la validación, los minis solo se evalúan con orígenes desde 2020 (el corte no se puede anticipar), y quedan fuera de las métricas agregadas y de la calibración conformal;
- su intervalo es aproximado (columna `intervalo_aproximado`). Son 0.2% de los litros del ron.

## 2. Variables temporales

Son las mismas para todas las series y se conocen de antemano para cualquier mes futuro, así que no hay fuga de información.

| Variable | Qué es |
|---|---|
| `tendencia` | Años desde enero de 2012 (0, 1/12, 2/12, …). Su coeficiente en log es el % de cambio anual. |
| `mes_2` … `mes_12` | Indicadoras del mes del año (enero es la referencia): la estacionalidad. |
| `dias_habiles` | Lunes a viernes menos los festivos federales entre semana. El estado surte en días hábiles. Se reusa el calendario del bloque B. |
| `pandemia` | 1 de marzo de 2020 a diciembre de 2021, 0 en otro caso; en el futuro vale 0. |
| `registro_minis` | 1 desde agosto de 2019; solo en la serie de minis. |

## 3. Modelos

Todos modelan **log(litros)**. Así la tendencia es un % anual constante, la proyección nunca es negativa y el error es relativo, igual para series grandes y chicas. Al volver a litros con `exp`, el resultado es la mediana, no la media. Con errores de ±10%, la diferencia es menor a 1%.

### 3.1 Baseline: repetir los últimos 12 meses

Cada mes futuro vale lo mismo que ese mes en los últimos 12 meses observados. Es el baseline del plan ("repetir el último año"). Todo modelo tiene que ganarle.

### 3.2 Ridge con variables temporales (aprendizaje supervisado)

Una regresión por serie (notebooks 02, 04, 05 y 09 del curso):

```
log(litros_t) = b0 + b1·tendencia_t + Σ_m c_m·[mes_t = m] + d·dias_habiles_t + e·pandemia_t + error_t
```

- **Ridge** penaliza el tamaño de los coeficientes (α·‖β‖²). Esto estabiliza la estimación cuando las variables se parecen entre sí, como los días hábiles y los meses.
- **Escalamiento:** las variables se estandarizan dentro de un `Pipeline(StandardScaler, Ridge)`. Así la media y la desviación salen solo de los meses de entrenamiento (notebook 05; trampa 7).
- **Elección de α:** `GridSearchCV` sobre 13 valores de 10⁻³ a 10³, con `TimeSeriesSplit(5)`. Cada pliegue entrena con meses anteriores y valida con los siguientes. Barajar meses metería el futuro en el entrenamiento (notas 2.10). Los α elegidos van de 0.001 a 31.6.
- **Proyección:** se evalúa la ecuación en los meses futuros, con `pandemia = 0`.

**Dos escenarios, con el mismo modelo y distinta ventana de entrenamiento** (los escenarios del plan):

| Escenario | Entrena con | En la proyección final |
|---|---|---|
| `tendencia_larga` | todos los meses desde enero de 2012 (ventana creciente) | ene 2012 – oct 2026 |
| `tendencia_reciente` | los últimos 60 meses (ventana móvil de 5 años) | nov 2021 – oct 2026: la tendencia de después de la pandemia |

**Lo que estimó cada Ridge** con toda la serie (`reports/e_ron_tendencias.csv`; % por año, controlando mes, días hábiles y pandemia):

| Serie | Tendencia larga | Tendencia reciente |
|---|---|---|
| Ron | −1.3% | −4.7% |
| Ron blanco | −3.8% | −5.2% |
| Ron especiado | −0.7% | −3.6% |
| Ron saborizado | +0.6% | −6.6% |
| Ron oro / añejo | −2.5% | −4.9% |
| Ron 200–375 ml | +4.3% | −1.4% |
| Ron 750 ml | −3.1% | −7.8% |
| Ron 1 L | −3.4% | −6.6% |
| Ron 1.75 L o más | +0.7% | −2.0% |
| Bacardi | −2.6% | −5.1% |
| Captain Morgan | −1.4% | −5.3% |
| Malibu | +2.9% | −3.5% |

Con la tendencia reciente, todo el ron cae. Con la larga, el saborizado, los formatos chicos, el 1.75 L y Malibu crecen, porque pesan los años de crecimiento de 2012 a 2021.

**Por qué no árboles, Random Forest ni KNN:** predicen con promedios de lo ya visto, así que no extrapolan una tendencia (notas del curso, `clase/APUNTES_CLASE.md`). En 2030 repetirían el nivel de los últimos años, que es justo lo que ya hace el baseline.

### 3.3 VAR (vector autorregresivo), explicado paso a paso

**Idea.** En lugar de una ecuación por serie, el VAR modela juntas las series de un grupo. Cada serie depende de sus propios meses anteriores y de los meses anteriores de las demás. Sirve para preguntas como "cuando el ron blanco baja, ¿suben el especiado o el saborizado?".

**Grupos** (un VAR por grupo):
- **líneas:** blanco, especiado, saborizado, oro / añejo (4 series);
- **formatos:** 200–375 ml, 750 ml, 1 L, 1.75 L o más (4 series; los minis no, ver §1);
- **marcas:** Bacardi, Captain Morgan, Malibu (3 series).

El ron total en el VAR es la suma de las cuatro líneas proyectadas, así que la coherencia se cumple por construcción.

**Ecuación.** Con `y_t` = el vector de log(litros) de las k series del grupo en el mes t:

```
y_t = c + δ·t + A_1·y_{t−1} + A_2·y_{t−2} + … + A_p·y_{t−p} + B·x_t + u_t
```

- `c` (k×1) es la constante y `δ·t` la tendencia lineal (`trend="ct"` en statsmodels).
- `A_1 … A_p` (k×k cada una) son los coeficientes de los rezagos. El elemento (i, j) de `A_1` dice cuánto se mueve la serie i este mes cuando la serie j se movió el mes pasado.
- `x_t` son las variables exógenas: las 11 indicadoras de mes, los días hábiles y la pandemia. La estacionalidad entra como exógena, no como rezago 12: así p puede ser chico y el número de parámetros no se dispara.
- `u_t` es el error, que puede estar correlacionado entre series del mismo mes.

**Cómo se estimó** (`modelos.py`, funciones `ajustar_var` y `var`):

1. **Datos:** log(litros) de las series del grupo, solo con los meses de entrenamiento.
2. **Exógenas:** las de arriba. Si una es constante en la ventana (por ejemplo, `pandemia` en un origen de 2016), se quita, porque haría singular la matriz.
3. **Número de rezagos p:** se prueba p = 1, 2, 3 y se elige el de menor **AIC** (`VAR.select_order`), solo con entrenamiento. El tope de 3 limita los parámetros. Con 4 series, 3 rezagos y 13 exógenas, cada ecuación tiene 2 + 12 + 13 = 27 parámetros, con unos 175 meses en la proyección final y 58 en el primer origen de validación.
4. **Estimación:** mínimos cuadrados ordinarios, ecuación por ecuación. Como todas las ecuaciones tienen las mismas variables del lado derecho, esto equivale al estimador de máxima verosimilitud bajo errores normales.
5. **Estabilidad:** se revisa que todas las raíces del polinomio característico estén dentro del círculo unitario (`is_stable()`). Si no, la proyección explota con el horizonte. Si el VAR elegido no es estable, se bajan los rezagos hasta que lo sea, y si ni con p = 1 lo es, el código falla con un error. Con toda la serie, los tres VAR quedaron con p = 3 y son estables. La raíz mayor en módulo es 0.90 en líneas, 0.93 en formatos y 0.85 en marcas (`reports/e_ron_var.csv`).
6. **Proyección recursiva:** el mes t+1 usa lo observado y lo ya proyectado hasta t; así se avanza mes a mes hasta diciembre de 2030 (50 meses). Como el VAR es estable, el efecto de los rezagos se apaga con el horizonte. A varios años, la proyección converge a la tendencia lineal más la estacionalidad del grupo, ajustada por cómo se mueven juntas las series.
7. **De vuelta a litros:** `exp` de cada serie, y se suman los meses por año.

**Qué aporta frente a la Ridge:**
- Usa la información de los meses recientes: si el último año quedó por debajo de la tendencia, el VAR arranca de ahí y se acerca a la tendencia poco a poco. La Ridge, en cambio, salta a su línea de tendencia desde el primer mes.
- Usa la relación entre series del mismo grupo.

**Límites:**
- Es lineal.
- Su tendencia es la de toda la ventana (desde 2012), así que comparte el supuesto del escenario de tendencia larga.
- Con 3 rezagos, el efecto de los meses recientes se apaga en pocos meses.

## 4. Validación: temporal y al mismo horizonte que la proyección

La proyección final parte de **octubre de 2026** y llega a 2030. La validación repite esa misma situación en el pasado:

- **Origen:** octubre del año T, con T = 2016 a 2024. Cada modelo se entrena **solo** con los meses hasta octubre de T, incluida la elección de α y de p.
- **Proyección:** de noviembre de T a diciembre de 2025.
- **Totales anuales:**
  - el año T (horizonte 0) son los diez meses reales más los dos proyectados, igual que 2026 en la proyección final;
  - los años T+1 a T+4 (horizontes 1 a 4) son los doce meses proyectados. **2030 es el horizonte 4.**
- **Casos:** 9, 9, 8, 7 y 6 orígenes para los horizontes 0 a 4, por 12 series (sin minis).
- **Métricas del total anual:**
  - error % = proyectado / real − 1;
  - MAPE;
  - sesgo (error con signo);
  - mejora contra el baseline = 1 − MAPE del modelo / MAPE del baseline.

**Resultados en litros** (`reports/e_ron_validacion_horizonte.csv`):

| Horizonte | Baseline | Ridge t. larga | Ridge t. reciente | VAR |
|---|---|---|---|---|
| 1 año | 6.5% | 6.4% | 6.0% | 6.2% |
| 2 años | 10.2% | 7.9% | 8.6% | 7.8% |
| 3 años | 12.2% | 9.0% | 10.3% | 9.0% |
| 4 años (2030) | 15.0% | 10.3% | 12.1% | 10.4% |

**Cómo leer la tabla:**
- A 1 año, los modelos casi empatan con el baseline.
- A 2–4 años, la Ridge con tendencia larga y el VAR tienen entre 22% y 32% menos error que el baseline y le ganan en 63% a 71% de los casos.

**La advertencia importante** (`reports/e_ron_validacion_reciente.csv`): al separar por año objetivo, en **2023–2025 todos los modelos sobreestimaron**. A 2–4 años, la tendencia larga y el VAR sobreestimaron entre 9% y 10%, y el baseline entre 12% y 14%. La caída del ron se aceleró después de 2021 y ningún modelo entrenado antes la anticipa.

La tendencia reciente salió peor en esos cortes, pero porque sus ventanas de 5 años contenían el auge de 2020–2021. En la proyección final su ventana ya es toda posterior a la pandemia, y la validación no puede juzgar del todo ese escenario. Por eso se reportan los tres escenarios. Cuál es el central lo decide la Parte 2 (efecto de la pandemia).

**Rebote de la tendencia larga y del VAR:** en Malibu y el saborizado, que crecieron hasta 2021 y caen desde entonces, ambos modelos regresan a la tendencia de 2012–2021. Malibu, por ejemplo, pasa de 258 mil L en 2026 a 298 mil L en 2027 con la tendencia larga. Ese rebote es un supuesto del modelo, no algo que muestren los datos recientes.

## 5. Intervalos conformales

Se usa Split Conformal (notebook 18), uno por modelo y horizonte:

1. **Score de no conformidad:** |log(proyectado) − log(real)| del total anual en la validación, es decir, el error relativo.
2. **Calibración:** para cada modelo y horizonte se juntan los scores de las 12 series y todos los orígenes (de 72 a 108).
3. **Cuantil conforme** con la corrección de muestra finita, con el mismo código del notebook 18: `np.quantile(scores, ⌈(n+1)(1−α)⌉/n, method="higher")`. Con la interpolación de numpy, este valor es igual o un poco mayor que el ⌈(n+1)(1−α)⌉-ésimo score más chico del libro, así que es ligeramente conservador.
4. **Intervalo:** proyección × exp(±q). Se abre con el horizonte. Para la tendencia larga, el ancho al 80% va de ±2.6% en 2026 a ±19.7% en 2030.
5. **Revisión:** la cobertura se mide dejando fuera un origen a la vez. Sale entre 78% y 82% para el nominal de 80%, y entre 94% y 98% para el de 95% (`reports/e_ron_conformal.csv`).

**Advertencias:**
- La garantía conformal supone intercambiabilidad, que una serie con tendencia no cumple del todo, así que la cobertura es aproximada.
- Los errores de las 12 series se juntan: el intervalo de una serie más volátil (Malibu, saborizado) queda algo angosto y el de una más estable (especiado, Captain Morgan), algo ancho.
- Los años recientes se sobreestimaron, así que el riesgo está sobre todo hacia abajo.

## 6. Coherencia

Revisada en `reports/e_ron_coherencia.csv`:
- **Las líneas suman el ron.** En el VAR coincide por construcción. En la Ridge, la suma de las líneas proyectadas difiere de la proyección directa del ron en menos de 1% en 2030 (0.0% con la tendencia larga y 0.7% con la reciente).
- **Bacardi de abajo hacia arriba:** litros proyectados de cada línea × la parte de Bacardi en esa línea en los últimos 12 meses (blanco 51.6%, oro / añejo 32.3%, saborizado 17.0%, especiado 0.2%; supuesto: se mantiene). En 2030 difiere de la proyección directa de Bacardi entre −1.6% y +0.4%. Que coincidan dice que la caída de Bacardi se explica por la caída de sus líneas, como encontró el EDA.

## 7. Salidas

| Archivo | Qué es |
|---|---|
| `data/proyecciones_2030_ron.parquet` | Contrato de la Parte 3: `serie, grupo, anio, escenario, litros, li_80, ls_80, li_95, ls_95` (2026–2030; `escenario` ∈ baseline, tendencia_larga, tendencia_reciente, var). |
| `reports/e_ron_proyecciones.csv` | Lo mismo en litros y dólares, con el real de 2025 y el cambio %. |
| `reports/e_ron_validacion_*.csv` | Detalle por origen, resumen por serie, por horizonte y por periodo (antiguo contra reciente). |
| `reports/e_ron_conformal.csv` | Cuantiles conformes y cobertura. |
| `reports/e_ron_tendencias.csv`, `reports/e_ron_var.csv` | Tendencia de cada Ridge y resumen de cada VAR. |
| `reports/e_ron_coherencia.csv` | Las dos revisiones de coherencia. |
| `reports/e_ron_proyecciones.html` | Gráficas y tablas para el reporte. |

## 8. Limitaciones

- Es *sell-in* (estado → tienda), no venta al consumidor. Solo Iowa.
- Pocos orígenes de validación (6 a 9) y la pandemia cae en medio.
- Las variables son solo de calendario: el modelo no sabe de precios, lanzamientos ni campañas. Proyecta "si sigue la tendencia".
- La tendencia larga y el VAR suponen que la caída desde 2022 es pasajera. La tendencia reciente supone que sigue. En la validación de 2023–2025, la realidad quedó por debajo de todos los modelos.
- `exp` del pronóstico en log da la mediana, no la media (diferencia < 1%).
