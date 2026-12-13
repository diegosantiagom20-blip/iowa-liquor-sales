# Parte 3: proyecciones a 2030 (mercado, tequila, whisky y vodka)

Alcance acordado con el equipo (13 de diciembre): de la lista de la parte 3 de `PLAN.md` solo se hacen **el mercado, el tequila, el whisky y el vodka**. Tampoco se usan modelos de series de tiempo (ARIMA, ETS, GARCH): se usan **modelos de aprendizaje de máquina con variables temporales**. El ron, sus líneas, sus formatos y las marcas quedan fuera; el código acepta más series si se agregan a `SERIES` en `series.py`.

## Cómo se corre

Desde la raíz del repo, en este orden (unos 20 s en total):

```bash
python3 src/e_proyecciones/validacion.py      # validación a 1–5 años  -> reports/e_validacion_*.csv
python3 src/e_proyecciones/proyeccion.py      # proyección 2026–2030   -> data/proyecciones_2030.parquet
python3 src/e_proyecciones/graficas.py        # reporte                -> reports/e_proyecciones.html
python3 src/e_proyecciones/variantes_pandemia.py  # opcional: variantes de la indicadora de pandemia (~45 s)
python3 -m pytest tests/test_e_proyecciones.py
```

Segunda vista en dólares: `validacion.py venta_usd` y `proyeccion.py venta_usd` escriben los mismos CSV con el sufijo `_venta_usd`. No escriben el parquet ni entran al HTML.

## Datos

- `series.py` suma `data/iowa_mensual_marca.parquet` por mes: mercado = todas las familias; tequila = `Tequila/Mezcal`; whisky = `Whisky`; vodka = `Vodka`. Son 178 meses (enero de 2012 a octubre de 2026), sin huecos y sin interpolar.
- **Se modela la serie mensual y se suma por año.** Con datos anuales solo habría 14 puntos por serie; con meses hay 178, y además se aprovechan enero–octubre de 2026. El total de 2026 = enero–octubre reales + noviembre–diciembre proyectados.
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

1. **Baseline (`ingenuo`):** repetir el último año calendario completo (mes a mes, así que el total anual es el del último año). Es el baseline que pide `PLAN.md`.
2. **`ridge_tendencia`:** una regresión Ridge por serie sobre log(litros) con tendencia, mes, días hábiles y pandemia. Es el modelo que proponía `PLAN.md`.
3. **`ridge_var`: la idea del VAR, estimada con Ridge.** Un VAR explica cada serie con los rezagos de todas las series. Aquí:
   - la variable objetivo es el **crecimiento interanual** g<sub>i,t</sub> = log y<sub>i,t</sub> − log y<sub>i,t−12</sub>, que es estacionario, quita la estacionalidad y permite proyectar sin extrapolar niveles;
   - hay **una ecuación por serie y todas usan los mismos regresores**: el crecimiento de hace 12 meses de las cuatro series (g<sub>mercado,t−12</sub>, g<sub>tequila,t−12</sub>, g<sub>whisky,t−12</sub>, g<sub>vodka,t−12</sub>), más `cambio_pandemia` y `cambio_dias`. Es un VAR(1) en el rezago estacional (12 meses) con variables exógenas;
   - en lugar de mínimos cuadrados equación por equación (lo que haría un VAR clásico) se estima con **Ridge**: con 4 rezagos cruzados y pocos años, la penalización controla la varianza. El alfa se elige con `GridSearchCV` y `TimeSeriesSplit` solo con los meses de entrenamiento;
   - **se proyecta de forma recursiva, por bloques de 12 meses:** para proyectar el año T+1 se usan los crecimientos reales de T; para T+2, los proyectados de T+1, y así hasta 2030. El nivel sale de y<sub>t</sub> = y<sub>t−12</sub> · exp(ĝ<sub>t</sub>).
   - **Qué salió:** la validación interna eligió alfas de 32 a 100, y los coeficientes de los rezagos quedaron casi en cero (el más grande mide 0.022 en unidades estandarizadas; ver `reports/e_coeficientes_var.csv`). Con estos datos, el crecimiento de un año casi no anticipa el del siguiente, ni el propio ni el de otra categoría. El modelo queda en un crecimiento medio (el intercepto) más la pandemia y el calendario. Lo que sí deja la idea del VAR es la estructura: modelar crecimientos y proyectar de forma recursiva.
4. **`gbm_var`:** las mismas variables que `ridge_var` con `HistGradientBoostingRegressor` (`max_depth=3`, `learning_rate=0.05`, `max_iter=300`, `min_samples_leaf=20`, `random_state=42`). Es un solo modelo para las 4 series (panel, con la serie como variable) para tener más filas. Modela crecimientos y no niveles porque los árboles no extrapolan tendencias (notebook 08). Los hiperparámetros se fijaron de antemano, sin buscarlos con los datos.
5. **`ensamble`:** el promedio, mes a mes, de `ingenuo` y `ridge_var`. Es una combinación de pronósticos y equivale a amortiguar a la mitad el cambio que proyecta `ridge_var`. **Se agregó después de ver la validación**, cuando ningún modelo solo le ganaba al baseline a 3–5 años. Se probaron los 15 promedios posibles de los 4 modelos con los mismos cortes y este fue el mejor. Sus métricas son, por eso, optimistas.

### Escenarios

- **Tendencia larga:** se entrena con todo, de 2012 a octubre de 2026, y la pandemia se aísla con su variable.
- **Tendencia reciente:** se agrega el quiebre de enero de 2022 (`t_post` o `post`) y la proyección sigue la tendencia posterior al quiebre.

Qué escenario es el central lo decide la parte 2 (efecto de la pandemia), que todavía no está hecha.

## Validación

Es temporal y al mismo horizonte que se proyecta. Con un **origen móvil anual**, para cada año de corte T se entrena con los meses hasta diciembre de T y se proyectan los años T+1 a T+5 ya conocidos (hasta 2025). El error es el del **total anual**.

- **Tendencia larga:** cortes de 2017 a 2024. Juntando las 4 series hay 32 errores a 1 año, 24 a 3 años y 16 a 5 años.
- **Tendencia reciente:** solo cortes de 2023 y 2024, porque antes no hay meses después del quiebre. Solo hay errores a 1 y 2 años.
- **Prevención de fuga:** `proyectar()` descarta todo lo posterior al corte antes de ajustar. El escalador y el alfa se ajustan dentro del entrenamiento. `tests/test_e_proyecciones.py` multiplica por 3 los datos posteriores al corte y comprueba que la proyección no cambia, para los 5 modelos.
- **Elección del modelo:** el de menor MAPE promedio a 1, 3 y 5 años (tendencia larga, las 4 series juntas). Se elige con los mismos cortes con los que se reporta, así que es algo optimista; no hay un año de prueba aparte porque solo hay 14 años.

**Resultados (litros, MAPE del total anual, las 4 series juntas; `reports/e_validacion_resumen.csv`):**

| Años adelante | Baseline | Ridge tendencia | Ridge VAR | GBM VAR | Ensamble |
|---|---|---|---|---|---|
| 1 | 4.17 | 5.17 | 4.09 | 4.21 | **3.86** |
| 3 | 9.68 | 11.12 | 9.96 | 12.12 | **8.77** |
| 5 | 13.37 | 17.15 | 16.32 | 16.68 | **11.36** |

- Ningún modelo solo le gana al baseline a 3 y 5 años. El ensamble mejora al baseline 7% a 1 año, 9% a 3 años y 15% a 5 años.
- **La ventaja viene de antes de la pandemia.** Con cortes de 2017 a 2019 el ensamble le gana al baseline en 85% a 100% de los casos; con cortes de 2020 a 2022, en 25% a 38%; con cortes de 2023 y 2024, en ninguno. Desde 2020 todos los modelos **sobreestiman**: el ensamble, entre +0.7% y +6.9% en promedio según el corte, y el baseline, entre −2.8% y +4.5%. El mercado dejó de crecer en litros desde 2022, y cualquier tendencia aprendida antes proyecta de más.
- En la tendencia reciente (2 cortes) el baseline es el mejor a 1 y 2 años (MAPE de 3.0% y 5.8%, contra 4.1% y 8.4% del ensamble). Hasta 2023 la caída no se veía todavía, y se aceleró en 2024–2025.
- **En dólares la historia cambia:** todos los modelos de ML le ganan al baseline en todos los horizontes de la tendencia larga (a 5 años, MAPE de 15.5% del `ridge_var` contra 25.6% del baseline), porque el precio por litro sigue subiendo. Ahí el elegido es `ridge_var`.

### Variantes de la indicadora de pandemia

`variantes_pandemia.py` repite la validación de la tendencia larga cambiando solo cómo entra la pandemia (`reports/e_variantes_pandemia.csv`, ~45 s). MAPE promedio a 1, 3 y 5 años:

| Variante | Ensamble | Ridge VAR | Ridge tendencia | GBM VAR |
|---|---|---|---|---|
| **Actual: una indicadora de marzo de 2020 a diciembre de 2021** | **8.00** | **10.12** | **11.15** | 11.00 |
| Sin indicadora | 8.29 | 11.13 | 11.62 | 10.89 |
| Años completos (enero de 2020 a diciembre de 2021) | 8.12 | 10.62 | 11.23 | 11.02 |
| 2020 y 2021 por separado | 8.17 | 10.76 | 11.32 | 10.78 |
| Actual + "resaca" en 2022 | 8.11 | 10.39 | 11.49 | 11.00 |

- La indicadora ayuda: quitarla empeora a los tres modelos lineales.
- La versión actual es la mejor en los tres modelos lineales y en el ensamble; en el GBM las diferencias son chicas y no cambian el orden de los modelos.
- Partir la pandemia en dos o agregar 2022 suma variables que se estiman con muy pocos meses y no mejora.
- Con cortes de 2017 a 2019 el entrenamiento no ve la pandemia y la indicadora no cambia nada. Por eso varias columnas a 5 años son idénticas (esos errores salen de cortes en 2017–2020).
- Se queda la versión actual.

## Intervalos conformales (80%)

Con los errores de validación del modelo elegido, e = |log(real / proyectado)|, se juntan las 4 series y se toma, por horizonte h, el cuantil de orden ⌈(n+1)·0.8⌉/n (Split Conformal, notebook 18). El intervalo es proyectado × [e<sup>−q<sub>h</sub></sup>, e<sup>q<sub>h</sub></sup>], y q<sub>h</sub> no puede bajar con h.

- **Horizonte:** h = año − 2025, porque el último año completo es 2025 (2027 es h = 2). En 2026 el intervalo solo se aplica a noviembre y diciembre.
- **Ancho:** ±6% a 1 año, ±15% a 3 años y ±33% a 5 años (`reports/e_cuantiles_conformales.csv`).
- Solo se da el 80%: con 16 errores a 5 años, un 95% no se puede calcular.
- **Supuesto:** los errores de 2017–2025 son intercambiables con los de 2026–2030. Con tendencia y quiebres no lo son del todo (notas 4.7), así que el intervalo es aproximado.
- El escenario reciente usa los mismos q<sub>h</sub>, porque no tiene errores a 3–5 años.

## Resultados (litros, modelo `ensamble`)

| Serie | 2025 real (miles de L) | 2030 tendencia larga | 2030 tendencia reciente |
|---|---|---|---|
| Mercado | 22,188 | 22,551 (+1.6%) | 21,266 (−4.2%) |
| Tequila | 1,348 | 1,496 (+11.0%) | 1,427 (+5.9%) |
| Whisky | 6,744 | 6,852 (+1.6%) | 6,339 (−6.0%) |
| Vodka | 7,185 | 7,494 (+4.3%) | 7,157 (−0.4%) |

- Intervalo al 80% de 2030: ±33%. A 5 años, la incertidumbre es mayor que la diferencia entre escenarios.
- **2026:** el ensamble da −2.4% para el mercado (tendencia larga), mientras que enero–octubre de 2026 va −3.3% contra el mismo periodo de 2025. Es otra señal de que las proyecciones pecan de optimistas.
- **Lectura sugerida para el reporte (falta que la parte 2 la confirme):** la tendencia reciente es la más consistente con lo que pasó desde 2022; la larga funciona como escenario optimista.

## Archivos

| Archivo | Qué trae |
|---|---|
| `data/proyecciones_2030.parquet` | contrato: `serie, anio, escenario, modelo, litros, li_80, ls_80` (solo el modelo elegido, 2026–2030, los 2 escenarios) |
| `reports/e_proyecciones.html` | reporte con gráficas, tablas numeradas y textos calculados de los datos |
| `reports/e_proyecciones_anual.csv` | historia 2012–2025 y proyecciones de todos los modelos y escenarios |
| `reports/e_validacion_detalle.csv` / `_resumen.csv` | errores por serie, modelo, escenario, corte y horizonte, y su resumen |
| `reports/e_cuantiles_conformales.csv` | q<sub>h</sub> por horizonte |
| `reports/e_coeficientes_var.csv` | coeficientes estandarizados del `ridge_var` |
| `*_venta_usd.csv` | lo mismo, en dólares |

## Limitaciones

- Son pocos orígenes y la pandemia cae en medio de la validación.
- El quiebre de 2022 se fija a mano; no se estima.
- El ensamble se eligió después de ver la validación.
- Los intervalos son aproximados.
- No hay variables externas (población, ingreso, precios de la competencia).
- Es *sell-in*, solo de Iowa.
