# Tareas del equipo

> **Este archivo es la fuente de verdad** del reparto, las fechas, el alcance y las decisiones. Si `PLAN.md` o `HANDOFF.md` dicen otra cosa, manda este archivo.
> **Entrega del reporte y del repo: domingo 13 de diciembre de 2026, 11:59 PM.** (Se recorrió: antes era a las 10:00 AM. Aviso de Diego, 12 de diciembre.)

> **Replanteamiento del 12 de diciembre.** Después de ver el EDA, Diego propone cambiar el rumbo: proyectar a 2030 las partes del mercado, ubicar qué movió las tendencias y de ahí sacar las acciones para Bacardi. El plan nuevo está en [`PLAN.md`](PLAN.md) y sus tareas en "Plan nuevo: partes 3 a 5", más abajo. **Falta que el equipo lo confirme y lo reparta.** La parte 3 está hecha: Ramsés hizo el mercado, el tequila, el whisky y el vodka (ya en `main`); Miranda hizo el ron, sus líneas, sus formatos y las marcas, en dólares y en litros, con el contrato de Ramsés (en `main` desde los PR #5 y #7). La parte 2 (efecto de la pandemia) se quitó porque quedó dentro de la parte 3.

> **Limpieza del 12 de diciembre (Diego).** Se quitó del repo lo que era del plan anterior: el pronóstico mensual de 2027 (bloque B, `src/b_pronostico/`), las tiendas en riesgo (bloque C, `src/c_riesgo/`), los reportes del primer EDA (`historia_bacardi.html`, `vias_litros.html` y los scripts `02`, `03` y `04`) y tres tablas de `data/` que ningún script leía. Todo sigue en el historial de git: el último commit que lo tiene es `0bef2cb`.

Marca `[x]` cuando termines una tarea. Si algo no queda claro, **pregunta al equipo antes de actuar**.

## Requisitos del profesor
Resumen del PDF "Proyecto Final" (ITAM, ago–dic 2026).

**Entregables y fechas**
- **Reporte escrito y repositorio:** domingo 13 de diciembre de 2026, 11:59 PM (el PDF dice 10:00 AM; la hora se recorrió).
- **Presentación ejecutiva:** el día del examen final. Son 15 minutos de exposición y 5 de preguntas, y participan los 4.
- Cada entregable vale 33.3% de la calificación.

**El repo debe tener**
- código organizado y legible;
- un README con descripción e instrucciones de ejecución;
- las dependencias listadas;
- el código de preparación de datos;
- el código de **entrenamiento y evaluación**;
- la documentación de las fuentes;
- semillas fijas;
- resultados del código que coincidan con los del reporte.

**El reporte debe:**
- seguir las 15 secciones sugeridas:
  1. Portada e integrantes
  2. Resumen ejecutivo
  3. Introducción y contexto
  4. Formulación del problema y objetivos
  5. Fuentes de datos
  6. Análisis exploratorio
  7. Preparación e ingeniería de variables
  8. Metodología y modelos
  9. Estrategia de evaluación y validación
  10. Resultados y comparación de modelos
  11. Interpretación y discusión
  12. Conclusiones y recomendaciones
  13. Limitaciones y extensiones
  14. Referencias
  15. Anexos;
- tener un *baseline*, una justificación de la partición de los datos y la prevención de fuga de información;
- incluir referencias bibliográficas;
- numerar las tablas y figuras;
- ser **autocontenido**.

**Lema del profesor:** "entre más minimalista, mejor". Hacemos lo necesario y lo hacemos bien.

## Decisiones tomadas
- **Alcance recortado por la fecha.** B usa el baseline, Holt-Winters y SARIMA. C usa la logística y Random Forest o Gradient Boosting. Los demás modelos del `HANDOFF.md` son opcionales.
- **Validación de B:** origen móvil, probando en 2023, 2024 y 2025.
- **Columnas de los archivos de salida:** las de `HANDOFF.md` §3 (B4 y C4).
- **Ramas:** cada persona trabaja en `rama_<su-nombre>` y entra a `main` por pull request.
- **Frecuencia del pronóstico:** mensual.
- **Variable del titular: dólares** (Miranda, 13 de diciembre). El reporte y la presentación dan las cifras principales en dólares; los litros van como comparación y en el anexo. Es la misma variable principal de la parte 3 (Ramsés y Miranda) y de la parte 5 (Carlos).

## Propuestas del replanteamiento (Diego, 12 de diciembre; falta que el equipo las confirme)
- **La pregunta:** hacia dónde va cada parte del mercado de aquí a 2030, qué movió las tendencias y en qué líneas le conviene estar a Bacardi.
- **Horizonte:** proyecciones anuales a 2030. ~~El pronóstico mensual de 2027 que ya está hecho se conserva como detalle.~~ El pronóstico mensual de 2027 se quitó del repo (12 de diciembre).
- ~~**Variable principal:** litros.~~ En la parte de Ramsés de la parte 3 se decidió usar **dólares** como variable principal y dejar los litros como vista alternativa (Ramsés, 12 de diciembre).
- **Modelo de las proyecciones:** uno del temario del curso (regresión lineal o Ridge) igual para todas las series, contra el baseline de repetir el último año, con intervalos conformales.
- **Validación:** temporal y al mismo horizonte que se proyecta (1, 3 y 5 años adelante).
- ~~**Orden:** el efecto de la pandemia va antes de las proyecciones.~~ La parte 2 se quitó: el efecto de la pandemia entra en los modelos de la parte 3 (ver abajo).

## Pendiente de decidir
- Confirmar el replanteamiento. Las partes 4 y 5 las hizo Carlos; faltan el reporte escrito y la presentación. (La parte 3 ya está repartida: Ramsés y Miranda.)
- ~~La variable del titular: dólares, litros o ambos.~~ Decidido: dólares (ver "Decisiones tomadas").
- ~~Si se usa toda la serie con una variable de pandemia o se corta en 2022.~~ Propuesta de B: toda la serie con la indicadora de pandemia. Cortar en 2022 no es viable: el primer corte de validación tendría solo 12 meses de entrenamiento y los modelos estacionales necesitan varios años. **Falta que el equipo lo confirme.** Lo que hizo Ramsés de la parte 3 ya lo hace así: toda la serie con la indicadora de marzo de 2020 a diciembre de 2021, y probó 4 variantes de la indicadora (`src/e_proyecciones/variantes_pandemia.py`).
- Si hay que declarar el uso de IA. El PDF no lo pide; hay que preguntarle al profesor.

## Reparto (pendiente de que el equipo lo confirme; las partes 4 y 5 del plan nuevo las hizo Carlos)

| Persona | Bloque | Entrega |
|---|---|---|
| **1. Miranda** | Preparar el repo. El **B. Pronóstico 2027** se hizo y se quitó del repo. En la **parte 3**, el resto de las series: el ron, sus líneas, sus formatos y las marcas (hecho, en dólares y litros) | `src/e_proyecciones_ron/`, `data/proyecciones_2029_ron.parquet` |
| **2. Diego** | **Parte 1. EDA** (hecha). El bloque **C. Tiendas en riesgo** se hizo y se quitó del repo | `src/06_eda_exploracion.py`, `reports/eda_exploracion.html` |
| **Carlos** | **Parte 4. Qué movió las tendencias** y **Parte 5. Oportunidad y acciones** (hechas). Sigue con lo que falta (por confirmar con el equipo) | `src/f_tendencias/`, `reports/f_tendencias.html`, `src/d_negocio/`, `reports/d_negocio.html` |
| **Ramsés** | **Parte 3. Proyecciones**, su parte (hecha): mercado, tequila, whisky y vodka a 2029, en dólares, con el efecto de la pandemia dentro de los modelos | `src/e_proyecciones/`, `data/proyecciones_2029.parquet`, `reports/e_proyecciones.html` |
| **3.** _(nombre)_ | **D. Caso de negocio** y la **presentación** | `src/d_negocio/`, las láminas |
| **4.** _(nombre)_ | El **reporte escrito** y la **integración final** (README, revisar que todo corra) | `docs/reporte.pdf` |

**Quién revisa cada PR:**
- 1 revisa a 2, y 2 revisa a 1.
- 3 revisa a 4, y 4 revisa a 3.

**Todas y todos deben entender el proyecto completo:** el profesor puede preguntarle cualquier cosa a cualquiera.

## Calendario

| Cuándo | Qué |
|---|---|
| **Viernes 11** | Persona 1 prepara el repo y abre el PR. Los demás clonan, instalan y empiezan su bloque. |
| **Sábado 12, 2 PM** | B y C entregan resultados: el parquet y sus métricas. |
| **Sábado 12, 2–8 PM** | D usa los números de B y C. El reporte agrega metodología y resultados. |
| **Sábado 12, 10 PM** | **Se congela el código.** Persona 4 corre el repo de cero y revisa que los números coincidan con el reporte. |
| **Domingo 13, 8 AM** | Revisión final entre todos. Se entrega antes de las 11:59 PM. |
| Después | Ensayar la presentación: 15 min de exposición y 5 de preguntas, y hablan los 4. |

> Las horas intermedias de arriba se pusieron para el plan original y con la entrega a las 10:00 AM; ya no aplican.

**Orden propuesto para el plan nuevo** (falta que el equipo lo confirme):

| Cuándo | Qué |
|---|---|
| **Sábado 12, noche** | Parte 3: proyecciones (hecha). Ramsés hizo el mercado, el tequila, el whisky y el vodka a 2029; Miranda hizo el ron, sus líneas, sus formatos y las marcas, en dólares y en litros. |
| **Domingo 13, mañana** | Parte 4: qué movió las tendencias (Malibu, tequila). El reporte avanza con el EDA y la metodología. |
| **Domingo 13, tarde** | Parte 5: oportunidad y acciones. El reporte cierra resultados y conclusiones. Se corre el repo de cero. |
| **Domingo 13, 11:59 PM** | **Entrega.** |

## Persona 1 (Miranda): preparar el repo y el pronóstico (B)
- [x] Juntar a `main` el PR de `rama_miranda` (parte 3 del ron, `HANDOFF.md` y este archivo): entró con los PR #5 y #7.
- [x] Bloque B (pronóstico mensual de 2027): se hizo y se quitó del repo el 12 de diciembre, porque la parte 3 ya da el total anual de 2027 de Bacardi y las dos cifras no coincidían. Está en el historial de git.

## Persona 2 (Diego): Parte 1, el EDA
- [x] Reporte de exploración que sale solo de `data/`: `src/06_eda_exploracion.py` → `reports/eda_exploracion.html`.
- [x] Explorador de series por familia, marca, canal y formato, en dólares, litros y precio por litro.
- [x] El ron por marca y por línea, y la cuenta de dónde salen los litros que perdió Bacardi.
- [x] Tiendas, condados, estacionalidad y qué series se dejan pronosticar.
- [x] Resumen de dos páginas para el equipo con los hallazgos y hacia dónde dirigir la investigación (PDF, enviado por fuera del repo).

## Plan nuevo: partes 3 a 5 (hechas: la 3 por Ramsés y Miranda; la 4 y la 5 por Carlos)
El detalle de cada parte está en [`PLAN.md`](PLAN.md) §3.

**Parte 3. Proyecciones** — **hecha** (las dos partes están en `main`). Se repartió en dos:
- **Ramsés (hecho, 12 de diciembre): mercado, tequila, whisky y vodka** (`src/e_proyecciones/`, metodología en su `README.md`).
- **Miranda (hecho, en `main` desde los PR #5 y #7, en dólares y litros con el contrato de Ramsés): el ron, sus líneas, sus formatos y las marcas** (`src/e_proyecciones_ron/`, método en su `METODO.md`).

Lo que sigue es lo de Ramsés. Se acordó usar modelos de ML con variables temporales, no ARIMA/ETS, y un horizonte de **3 años (cierre de 2026 y 2027–2029)** en lugar de 2030: a 5 años no había cortes suficientes para validar. El código acepta más series si se agregan a `SERIES` en `src/e_proyecciones/series.py`.
- **Variable principal: dólares** (decisión del 12 de diciembre: el caso de negocio se mide en dinero). Los litros se proyectan igual y quedan como vista alternativa (anexo del reporte).
- [x] Series anuales en dólares y en litros: mercado; tequila, whisky y vodka.
- [x] Modelos de ML con variables temporales (Ridge con tendencia, Ridge sobre crecimientos con la idea del VAR, gradient boosting y un promedio) contra el baseline de repetir el último año. **En dólares la central es el promedio baseline + Ridge sobre crecimientos** (único que cumple la regla, por poco desde 2020); en litros ninguno le gana y la central es el baseline. Ambas con intervalo por serie; los modelos dan dos escenarios (ritmo 2012–2026 y ritmo desde 2022).
- [x] Validación temporal a 0–3 años adelante (cortes en octubre, como el dato real), con el error por horizonte y la mejora contra el baseline. Se compararon además los 14 modelos de regresión del temario.
- [x] Intervalos conformales con los errores de validación (80%, por serie).
- [x] Efecto de la pandemia (antes era la parte 2; se quitó porque quedó aquí): todos los modelos llevan la indicadora de marzo de 2020 a diciembre de 2021, se probaron 4 variantes (`variantes_pandemia.py`) y los dos escenarios separan el ritmo de 2012–2026 del ritmo desde 2022.
- [x] `data/proyecciones_2029.parquet` (`serie, anio (2026–2029), variable (venta_usd|litros), escenario (central|larga|reciente), modelo, valor, li_80, ls_80`) y el reporte `reports/e_proyecciones.html` (dólares; litros en anexo).

Lo de Miranda (el ron y sus cuatro líneas, los formatos y Bacardi, Captain Morgan y Malibu):
- [x] Proyecciones a 2026–2029 en `src/e_proyecciones_ron/` → `data/proyecciones_2029_ron.parquet`. Validación con cortes en octubre de 2017 a 2024 y la regla de Ramsés para la central. Candidatos: 6 modelos propios con variables temporales y los 5 de Ramsés (con su código). **Central en litros: el `ridge_var` de Ramsés; en dólares, su `ensamble`.** Son los que mejor predicen el ron según la regla. Escenarios: Ridge desde 2012 y Ridge con quiebre en 2022, sin intervalo. Informe en `reports/e_ron_informe.html`.
- [x] Contrato de Ramsés: `data/proyecciones_2029_ron.parquet` con `variable` (`venta_usd`, la principal, y `litros`) y `valor`. Ron 2029 contra 2025, central: −2.6% en dólares y −7.1% en litros. Bacardi: −6.7% y −11.7%.
- **Decisión de Miranda (12 de diciembre): cada parte usa el modelo que mejor predice sus series, según la regla común; no tiene que ser el mismo modelo.** Por eso el ron y la parte de Ramsés tienen centrales distintas.

**Parte 4. Qué movió las tendencias** — **hecha (Carlos, 13 de diciembre)**: `src/f_tendencias/` → `reports/f_tendencias.html` y `reports/f_*.csv`.
- [x] Malibu y tequila: en qué año cambia la tendencia y por dónde llegó el crecimiento (tiendas, venta por tienda, formatos, canales, marcas, volumen o precio). Año de quiebre con regresión lineal por tramos sobre el log de la serie anual (0 a 2 quiebres, elegidos por BIC; cada quiebre cuenta como 3 parámetros, calibrado con simulación). Bacardi, Captain Morgan y el ron van de comparación.
- [x] Buscar fuera los lanzamientos y campañas, y citarlos como fuente externa (Tabla 4.8 del informe, cada hecho cruzado con lo que se ve en Iowa).
- Resultado principal: Malibu crece 8.2% al año en litros de 2014 a 2021 y lo hace **en las mismas tiendas** (+70% en las 912 tiendas que compraban ron en 2014 y 2021, contra −13% de Bacardi y −0.4% del ron). El tequila acelera en 2019–2021 y sube de precio por mezcla de marcas caras. Las lecciones para la parte 5 están en la sección 6 del informe.

**Parte 5. Oportunidad y acciones para Bacardi** (toma el lugar del bloque D) — **hecha (Carlos, 13 de diciembre)**: `src/d_negocio/` → `reports/d_negocio.html` y `reports/d_*.csv`.
- [x] Dimensionar cada acción con un comparable del dato: especiado (Calypso, la marca que entró a la línea con más éxito desde 2019), saborizado (la participación de Bacardi en 2019), conveniencia y 1.75 L (la participación de Bacardi en el resto del ron).
- [x] Valor de cada acción en litros y dólares de **2029** (no 2030: las proyecciones llegan a 2029), con la efectividad y el margen marcados como supuesto, el recargo del estado de Iowa Code § 123.24 y sensibilidad. No se inventa un costo: se da el **gasto máximo anual** que la acción puede costar y aun así pagarse.
- Resultado principal: con 50% de efectividad (supuesto), cada acción vale de $91 mil a $150 mil de venta en 2029 (1.9% a 3.2% de Bacardi), contra una caída proyectada de $333 mil. Orden en dólares: saborizado, 1.75 L, conveniencia, especiado; no cambia en ningún caso de la sensibilidad. Las acciones se traslapan y no se suman.

## Bloque C: tiendas en riesgo (quitado del repo)
- [x] Se hizo (modelo de clasificación de tiendas en riesgo) y se quitó del repo el 12 de diciembre, porque el plan nuevo ya no lo usa. Está en el historial de git.

## Persona 3: caso de negocio (D) y presentación
> Con el replanteamiento, D1 a D4 se cambian por la **Parte 5** de arriba. La presentación sigue igual.
- [ ] D1. Escenario base. Mientras llega B, usar un supuesto marcado (por ejemplo, −8% anual).
- [ ] D2. Tres palancas con comparables del dataset: ejecución, minis en conveniencia y especiado.
- [ ] D3. Tabla de ROI con los supuestos explícitos.
- [ ] D4. Sensibilidad de ±50%.
- [ ] Presentación de 10–12 láminas que siga el contenido sugerido en el PDF (4.3.1).

## Persona 4: reporte escrito e integración
> **Borrador completo (Miranda, 13 de diciembre):** `reports/reporte_final.html`, generado por `src/reporte/reporte.py` con las 15 secciones, en dólares. Falta que el equipo lo revise y poner los nombres completos en la portada (`INTEGRANTES` en el script).
- [x] **Desde ya:** secciones 1 a 7 del reporte (portada, resumen, introducción, objetivos, datos, EDA y preparación). El material sale del `README.md`, de `data/DICCIONARIO.md` y de `reports/`. Para el EDA (sección 6), la fuente es `reports/eda_exploracion.html` y el resumen de dos páginas de Diego.
- [x] Referencias bibliográficas: la fuente de datos, Hyndman (*Forecasting: Principles and Practice*), ISLR y la documentación de statsmodels y scikit-learn.
- [x] Secciones 8 a 15 cuando lleguen B, C y las partes 3 a 5 (de la 3 ya está lo de Ramsés: `src/e_proyecciones/README.md` y `reports/e_proyecciones.html`).
- [x] Tablas y figuras numeradas, y que el reporte sea autocontenido.
- [ ] README final con instrucciones de ejecución para Windows y Mac. Revisar que el repo corra de cero.
- [x] Revisar que cada número del reporte coincida con lo que produce el código: el script lee cada cifra de `data/` y `reports/`.

## Para todas y todos
- Trabaja en **tu rama** (`rama_<tu-nombre>`), nunca en `main`. Tus cambios entran a `main` con un pull request.
- Haz commits pequeños con mensajes claros.
- No subas archivos de más de 20 MB.
- Antes de programar, lee `AGENTS.md` y las trampas de los datos en `HANDOFF.md` §4.
