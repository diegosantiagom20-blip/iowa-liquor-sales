# Tareas del equipo

> **Entrega del reporte y del repo: domingo 13 de diciembre de 2026, 10:00 AM.**
> La presentación es el día del examen final.
> Regla del profesor: "entre más minimalista, mejor". Hacemos lo necesario y lo hacemos bien.

Marca `[x]` cuando termines una tarea. Si algo no queda claro, **pregunta al equipo antes de actuar**.

## Reparto

| Persona | Bloque | Entrega |
|---|---|---|
| **1. Miranda** | Preparar el repo y el **B. Pronóstico 2027** | `src/b_pronostico/`, `data/pronostico_2027.parquet` |
| **2.** _(nombre)_ | **C. Tiendas en riesgo** | `src/c_riesgo/`, `data/tiendas_riesgo.parquet` |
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
| **Domingo 13, 8 AM** | Revisión final entre todos. Se entrega antes de las 10:00 AM. |
| Después | Ensayar la presentación: 15 min de exposición y 5 de preguntas, y hablan los 4. |

## Persona 1: preparar el repo y el pronóstico (B)
- [ ] Juntar a `main` el PR de `rama_miranda` (requirements, reglas y este archivo).
- [ ] B1. Serie mensual del ron Bacardi, en dólares y litros, con variables de calendario.
- [ ] B2. Modelos: el **baseline ingenuo estacional**, Holt-Winters y SARIMA.
- [ ] B3. Validación temporal con origen móvil (probar en 2023, 2024 y 2025): MAPE, RMSE y MASE.
- [ ] B4. Pronóstico de 2027 con intervalos → `data/pronostico_2027.parquet` y la cifra del titular.
- [ ] Mandar al reporte una tabla de métricas y una gráfica del pronóstico.

## Persona 2: tiendas en riesgo (C)
- [ ] C1. Panel tienda-periodo (periodos de nov a oct) y un test de que no hay fuga de datos del futuro.
- [ ] C2. Modelos: la **logística como baseline** y Random Forest o Gradient Boosting, con `random_state=42`.
- [ ] C3. Validación temporal: AUC, PR-AUC y precisión en el top 100.
- [ ] C4. `data/tiendas_riesgo.parquet` y las variables que más explican el riesgo.
- [ ] Mandar al reporte una tabla de métricas y la importancia de las variables.

## Persona 3: caso de negocio (D) y presentación
- [ ] D1. Escenario base. Mientras llega B, usar un supuesto marcado (por ejemplo, −8% anual).
- [ ] D2. Tres palancas con comparables del dataset: ejecución, minis en conveniencia y especiado.
- [ ] D3. Tabla de ROI con los supuestos explícitos.
- [ ] D4. Sensibilidad de ±50%.
- [ ] Presentación de 10–12 láminas que siga el contenido sugerido en el PDF (4.3.1).

## Persona 4: reporte escrito e integración
- [ ] **Desde ya:** secciones 1 a 7 del reporte (portada, resumen, introducción, objetivos, datos, EDA y preparación). El material sale del `README.md`, de `data/DICCIONARIO.md` y de `reports/`.
- [ ] Referencias bibliográficas: la fuente de datos, Hyndman (*Forecasting: Principles and Practice*), ISLR y la documentación de statsmodels y scikit-learn.
- [ ] Secciones 8 a 15 cuando lleguen B, C y D.
- [ ] Tablas y figuras numeradas, y que el reporte sea autocontenido.
- [ ] README final con instrucciones de ejecución para Windows y Mac. Revisar que el repo corra de cero.
- [ ] Revisar que cada número del reporte coincida con lo que produce el código.

## Para todas y todos
- Trabaja en **tu rama**, nunca en `main`. Tus cambios entran a `main` con un pull request.
- Haz commits pequeños con mensajes claros.
- No subas archivos de más de 20 MB.
- Lee `AGENTS.md` y la sección 4 de `HANDOFF.md` (las trampas de los datos) antes de programar.
