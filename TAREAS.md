# Tareas del equipo

> **Este archivo es la fuente de verdad** del reparto, las fechas, el alcance y las decisiones. Si `PLAN.md` o `HANDOFF.md` dicen otra cosa, manda este archivo.
> **Entrega del reporte y del repo: domingo 13 de diciembre de 2026, 11:59 PM.** (Se recorrió: antes era a las 10:00 AM. Aviso de Diego, 12 de diciembre.)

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

## Pendiente de decidir
- La variable del titular: dólares, litros o ambos.
- ~~Si se usa toda la serie con una variable de pandemia o se corta en 2022.~~ Propuesta de B: toda la serie con la indicadora de pandemia. Cortar en 2022 no es viable: el primer corte de validación tendría solo 12 meses de entrenamiento y los modelos estacionales necesitan varios años. **Falta que el equipo lo confirme.**
- Si hay que declarar el uso de IA. El PDF no lo pide; hay que preguntarle al profesor.

## Reparto (propuesta, pendiente de que el equipo la confirme)

| Persona | Bloque | Entrega |
|---|---|---|
| **1. Miranda** | Preparar el repo y el **B. Pronóstico 2027** | `src/b_pronostico/`, `data/pronostico_2027.parquet` |
| **2. Diego** | **C. Tiendas en riesgo** | `src/c_riesgo/`, `data/tiendas_riesgo.parquet` |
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

> Las horas intermedias (congelar el código el sábado a las 10 PM, revisión el domingo a las 8 AM) se pusieron cuando la entrega era a las 10:00 AM. Con la entrega a las 11:59 PM el equipo puede recorrerlas; **falta que el equipo decida las nuevas**.

## Persona 1: preparar el repo y el pronóstico (B)
- [ ] Juntar a `main` el PR de `rama_miranda` (requirements, reglas y este archivo).
- [x] B1. Serie mensual del ron Bacardi, en dólares y litros, con variables de calendario.
- [x] B2. Modelos: el **baseline ingenuo estacional**, Holt-Winters y SARIMA.
- [x] B3. Validación temporal con origen móvil (probar en 2023, 2024 y 2025): MAPE, RMSE y MASE.
- [x] B4. Pronóstico de 2027 con intervalos → `data/pronostico_2027.parquet` (columnas de `HANDOFF.md` §3) y la cifra del titular.
- [x] Mandar al reporte una tabla de métricas y una gráfica del pronóstico.

## Persona 2: tiendas en riesgo (C)
- [x] C1. Panel tienda-periodo (periodos de nov a oct) y un test de que no hay fuga de datos del futuro.
- [x] C2. Modelos: la **logística como baseline** y Random Forest o Gradient Boosting, con `random_state=42`.
- [x] C3. Validación temporal: AUC, PR-AUC y precisión en el top 100.
- [x] C4. `data/tiendas_riesgo.parquet` (columnas de `HANDOFF.md` §3) y las variables que más explican el riesgo.
- [x] Mandar al reporte una tabla de métricas y la importancia de las variables: `reports/c_riesgo.html` y los `reports/c_*.csv` (resumen en la bitácora de `HANDOFF.md` §8).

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
- Trabaja en **tu rama** (`rama_<tu-nombre>`), nunca en `main`. Tus cambios entran a `main` con un pull request.
- Haz commits pequeños con mensajes claros.
- No subas archivos de más de 20 MB.
- Antes de programar, lee `AGENTS.md` y las trampas de los datos en `HANDOFF.md` §4.
