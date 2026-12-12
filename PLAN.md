# Plan del proyecto

Equipo de 4. Este documento dice **qué** vamos a hacer, **cómo**, y **cómo nos repartimos** el trabajo. Complementa al `README.md` (datos y hallazgos) y al `AGENTS.md` (reglas para agentes de IA).

## 1. La pregunta de negocio

*¿Cuánto va a vender el ron Bacardi en Iowa en 2027, por qué está cayendo, y qué acciones concretas recuperarían venta y cuánto valdrían?*

El trabajo final es un **caso de negocio respaldado por modelos estadísticos**:

1. **Diagnóstico:** qué pasa y por qué (EDA, ya hecho).
2. **Pronóstico:** cuánto se vende en 2027 si no se hace nada (escenario base).
3. **Cuentas en riesgo:** qué tiendas van a caer y por qué.
4. **Recomendación:** qué palancas mover, dónde, y cuánto dinero recuperan.

Punto de partida (del EDA, 2012 → 2025): el ron Bacardi cayó −32% en dólares y −36% en litros mientras el mercado creció 66%. No es precio (en términos reales es 24% más barato) ni distribución (+58% de tiendas): es **rotación** (−57% de venta por tienda). Perdió el especiado (58% del ron) y los sabores frente a Captain Morgan y Malibu, y casi no tiene minis, el formato que crece en tiendas de conveniencia.

## 2. Datos

Iowa Liquor Sales, 2012 a octubre de 2026: ventas del estado a ~2,200 tiendas, 35 millones de registros. Ya limpios y resumidos en:

- `data/iowa_mensual_marca.parquet`: mes × marca × formato × canal (para el pronóstico).
- `data/iowa_mensual_tienda_ron.parquet`: mes × tienda × marca de ron (para el modelo de tiendas).

Limitaciones que van en el reporte: es *sell-in* (estado → tienda), no venta al consumidor; solo Iowa; sin bares ni restaurantes.

## 3. Los 4 bloques

### A. Datos y EDA (base ya construida)

- Descarga, limpieza (duplicados, litros redondeados, minis registrados como paquetes, cambio de categorías en 2016), tablas para modelar y reportes exploratorios.
- Pendiente: reproducir y validar el pipeline; enriquecer con datos por condado (población, ingreso, desempleo vía código FIPS: Censo/BLS) para el bloque C; escribir la sección de datos del reporte; resolver dudas de datos del equipo.

### B. Pronóstico 2027

- **Pregunta:** si nada cambia, ¿cuánto vende el ron Bacardi en 2027?
- **Insumo:** serie mensual del ron Bacardi en dólares y litros (178 meses).
- **Modelos:**
  1. Base ingenuo (mismo mes del año anterior): todo modelo debe ganarle.
  2. Suavizado exponencial (Holt-Winters): tendencia + estacionalidad.
  3. SARIMA.
  4. Regresión con tendencia, mes, días hábiles, festivos y variable de pandemia.
  5. Versión de negocio: pronosticar *tiendas activas* y *venta por tienda* por separado y multiplicarlas.
- **Validación:** temporal, con origen móvil (entrenar hasta 2023 → probar 2024; hasta 2024 → probar 2025). Nunca partición aleatoria.
- **Métricas:** MAPE, RMSE y mejora contra el modelo base.
- **Decisiones:** frecuencia mensual o quincenal; serie completa con variable de COVID o corte post-pandemia.
- **Entrega:** `data/pronostico_2027.parquet` con columnas `mes, modelo, esperado, li, ls` (dólares y litros), más la cifra del titular: "el ron Bacardi caería X% en 2027".

### C. Tiendas en riesgo ("cuentas")

- **Pregunta:** ¿qué tiendas van a reducir fuerte su compra de Bacardi el próximo año y qué las distingue?
- **Unidad:** tienda-año.
- **Variable objetivo (propuesta):** la compra de Bacardi baja más de 20% el año siguiente, o deja de comprar.
- **Variables:** venta y tendencia de 2–3 años, rotación, share de Bacardi en el ron de la tienda, venta de Captain Morgan y Malibu, canal, condado (más datos del condado de A), tamaño de la tienda, mix de formatos.
- **Modelos:** regresión logística (base), Lasso para seleccionar variables, árbol de decisión, Random Forest / Gradient Boosting; opcional clustering para perfiles de tienda.
- **Validación:** temporal (entrenar con años anteriores, probar en el último año completo).
- **Métricas:** AUC y precisión en el top de tiendas marcadas.
- **Entrega:** `data/tiendas_riesgo.parquet` con columnas `tienda, anio, prob_riesgo, venta_en_riesgo, canal, condado`, más qué variables explican el riesgo.

### D. Caso de negocio y recomendación

- **Pregunta:** ¿qué hacer, dónde, y cuánto vale?
- **Insumos:** escenario base de B y tiendas en riesgo de C.
- **Escenarios por palanca**, dimensionados con comparables del propio dataset:
  - Ejecución: recuperar rotación en las tiendas en riesgo de C.
  - Minis y conveniencia: llevar el share de minis de Bacardi al de Captain Morgan en tiendas de conveniencia.
  - Especiado y sabores: que Bacardi Spiced alcance la rotación de Malibu en un grupo de tiendas.
- **ROI** de cada palanca (venta recuperada contra costo), con supuestos marcados, y **análisis de sensibilidad**.
- **Entrega:** recomendación, reporte final y presentación.
- Puede arrancar desde el día uno con el marco de escenarios y números provisionales; cuando B y C entregan, solo se sustituyen.

## 4. Reparto y forma de trabajo

| Integrante | Bloque | Depende de |
|---|---|---|
| 1 | A. Datos y EDA + integración del reporte final | — |
| 2 | B. Pronóstico 2027 | A |
| 3 | C. Tiendas en riesgo | A |
| 4 | D. Caso de negocio y presentación | B y C |

- Cada quien trabaja en **su rama**, con **su cuenta**, en **su carpeta**: `src/a_datos/`, `src/b_pronostico/`, `src/c_riesgo/`, `src/d_negocio/`.
- Cada parte entra a `main` con un **pull request** revisado por otro integrante.
- Los formatos de entrega de B y C (sección 3) son el contrato entre bloques: si alguien los cambia, avisa.
- Los datos pesados no se suben (ver `.gitignore`); cada quien los genera con `src/00` y `src/01` o los recibe por Drive.

## 5. Entregable final

1. **Reporte:** resumen ejecutivo → contexto y datos → diagnóstico → pronóstico 2027 → tiendas en riesgo → escenarios y ROI → recomendación → limitaciones.
2. **Presentación:** la misma historia en 10–12 láminas.
3. **Repo reproducible:** cualquiera corre todo desde cero siguiendo el README.

## 6. Por definir en equipo

- Fecha de entrega y calendario por semana.
- Quién toma cada bloque.
- Requisitos del profesor: técnicas obligatorias, formato del reporte, declaración del uso de IA.
