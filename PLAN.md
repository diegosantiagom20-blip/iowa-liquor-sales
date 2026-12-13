# Plan del proyecto

Equipo de 4. Este documento dice **qué** vamos a hacer y **cómo**. Complementa al `README.md` (datos y hallazgos) y al `AGENTS.md` (reglas para agentes de IA).

> **El reparto, las fechas, el alcance y las decisiones vigentes están en [`TAREAS.md`](TAREAS.md).** Si algo de este documento lo contradice, manda `TAREAS.md`.

> **Replanteamiento del 12 de diciembre de 2026.** El plan original (4 bloques: datos, pronóstico 2027, tiendas en riesgo y caso de negocio) se armó antes de ver el EDA completo. Este documento es el plan nuevo, propuesto por Diego después del EDA. **Falta que el equipo lo confirme y lo reparta.** El plan anterior está en el historial de git.

## 1. La pregunta

*¿Hacia dónde va cada parte del mercado de destilados de Iowa de aquí a 2030, qué movió las tendencias, y en qué líneas le conviene estar a Bacardi?*

Antes la pregunta era cuánto vende el ron Bacardi en 2027 y qué tiendas recuperar. Cambió porque el plan original suponía que Bacardi caía por ejecución en tienda ("rotación"), y el EDA muestra que la caída se explica casi toda por la categoría y por la línea de ron en la que vive la marca.

**Punto de partida** (del EDA, `reports/eda_exploracion.html`; 2012 → 2025, años completos):

- **El mercado crece en dólares, ya no en litros:** +66% en dólares y +18% en litros desde 2012; desde 2021, −1% en dólares y −10% en litros. El tequila sí crece en volumen (+94% en litros).
- **El ron va en sentido contrario:** −19% en litros; tocó su máximo en 2021 y lleva −21% desde entonces.
- **Bacardi cae más que el ron:** −36% en litros (515 → 329 mil L); pasó de 20% a 15% de los dólares del ron.
- **Es volumen, no precio:** el precio por litro de Bacardi subió 6% y el del resto del ron 17%.
- **La línea de ron explica casi todo.** El ron blanco perdió 42% de sus litros y Bacardi es 69% blanco. El especiado es 58% del ron y Bacardi tiene 0.3% de esa línea. En saborizado las demás marcas crecieron 15% y Bacardi cayó 47%.
- **La cuenta de los 186 mil litros que perdió Bacardi:** 52% porque cayó todo el ron, 36% porque sus líneas cayeron más que el resto y 12% por participación perdida dentro de sus líneas. Desde 2019 esa última parte es positiva (+13 mil L). Es una cuenta contable: dice dónde está la caída, no por qué.
- **Tiendas:** más tiendas compran (1,196 → 1,885), pero la tienda mediana compra $646 al año contra $2,054 en 2012. La caída está en las tiendas que siguen comprando, no en las que se van.

## 2. Datos

Iowa Liquor Sales, 2012 a octubre de 2026: ventas del estado a ~2,200 tiendas, 35 millones de registros. Ya limpios y resumidos en:

- `data/iowa_mensual_marca.parquet`: mes × familia × línea de ron × marca × formato × canal.
- `data/iowa_mensual_tienda_ron.parquet`: mes × tienda × marca de ron.

Las partes 2 a 5 salen de estas dos tablas; no hace falta el dato completo.

Limitaciones que van en el reporte: es *sell-in* (estado → tienda), no venta al consumidor; solo Iowa; sin bares ni restaurantes; los dólares son corrientes; 2026 llega solo a octubre; no hay datos de promociones ni de mercadotecnia.

## 3. Las cinco partes

### Parte 1. EDA (Diego) — hecha

- **Qué es:** el diagnóstico. `src/06_eda_exploracion.py` → `reports/eda_exploracion.html`.
- **Qué deja:** el punto de partida de la sección 1 y la lista de series que vale la pena proyectar.

### Parte 2. Efecto de la pandemia

Va antes de las proyecciones porque decide qué tendencia se proyecta: si la caída de 2021 a 2025 es la tendencia nueva, el ron casi desaparece en 2030; si es la resaca de la pandemia, baja despacio.

- **Pregunta:** ¿cuánto de 2020–2025 se sale de la tendencia que había hasta 2019?
- **Cómo:** entrenar con datos hasta 2019, proyectar 2020–2025 y comparar con lo real. Se hace para el mercado, el ron y sus líneas, y el tequila.
- **Entrega:** por serie, lo real contra lo proyectado, con su intervalo, y una frase: en 2025 está arriba, abajo o dentro de la tendencia previa.

### Parte 3. Proyecciones a 2030

- **Series** (lista fija, en litros; los dólares, como segunda vista):
  - el mercado;
  - tequila, whisky y vodka;
  - el ron y sus cuatro líneas (blanco, especiado, saborizado, oro / añejo);
  - los formatos del ron;
  - Bacardi, Captain Morgan y Malibu.
- **Horizonte:** anual de 2026 a 2030. El detalle mensual de 2027 del ron Bacardi ya existe (`data/pronostico_2027.parquet`).
- **Modelo:** el mismo para todas las series y del temario del curso: regresión (lineal o Ridge) sobre el logaritmo de los litros, con tendencia e indicadora de pandemia. **Baseline:** repetir el último año.
- **Escenarios:** tendencia larga (desde 2012) y tendencia reciente (después de la pandemia). La parte 2 dice cuál es el escenario central.
- **Validación:** temporal y al mismo horizonte que se proyecta. Se entrena hasta un año y se prueba 1, 3 y 5 años adelante (por ejemplo, entrenar hasta 2020 y probar en 2025). Se reporta el error por horizonte y la mejora contra el baseline. Son pocos orígenes y la pandemia cae en medio: se dice tal cual.
- **Intervalos:** conformales, con los errores de validación de cada horizonte; se abren cada año.
- **Coherencia:** las líneas suman al ron. Bacardi se proyecta también como litros de cada línea × su parte en la línea, y se compara con su proyección directa.
- **Entrega:** `data/proyecciones_2030.parquet` (serie, año, escenario, litros, límite inferior, límite superior) y la tabla de errores de validación por serie y horizonte.

### Parte 4. Qué movió las tendencias

- **Casos:** Malibu (creció de 2014 a 2021), el tequila y, si da tiempo, Captain Morgan.
- **Cómo:** ubicar el año en que cambia la tendencia y por dónde llegó el crecimiento: más tiendas o más venta por tienda, qué formatos, qué canales, qué marcas, y si fue volumen o precio por litro.
- **Límite:** los datos dicen cuándo y por dónde cambió algo, no por qué. Los lanzamientos y campañas se buscan fuera y se citan como fuente externa.
- **Entrega:** por caso, una gráfica y un párrafo con números.

### Parte 5. Oportunidad y acciones para Bacardi

- **Pregunta:** ¿en qué líneas, canales y formatos le conviene estar a Bacardi en 2030 y cuánto vale?
- **Insumos:** las proyecciones de la parte 3, los casos de la parte 4 y las tiendas en riesgo (`data/tiendas_riesgo.parquet`).
- **Acciones a dimensionar,** cada una con un comparable del propio dato:
  - empujar el especiado, donde está más de la mitad del ron;
  - recuperar el saborizado, donde la línea aguanta y Bacardi perdió casi la mitad de sus litros;
  - conveniencia / gasolinera, el único canal donde el ron crece;
  - la botella de 1.75 L, el formato que aguanta.
- **Lo que no se puede probar con estos datos** (más mercadotecnia, mejorar sabores, una estrategia nueva): se dice cuánto vale la meta en litros y dólares de 2030, y el costo y la efectividad se marcan como **supuesto**, con análisis de sensibilidad.
- **Dónde ejecutar:** el modelo de tiendas en riesgo dice en qué tiendas.
- **Entrega:** la tabla de acciones con su valor, sus supuestos y su sensibilidad; la recomendación; el reporte y la presentación.

### Lo que ya estaba hecho y cómo se usa

- **Pronóstico 2027 del ron Bacardi** (`src/b_pronostico/`, Miranda): es el detalle mensual de 2027. Su validación de origen móvil y su regresión son la base del código de las partes 2 y 3.
- **Tiendas en riesgo** (`src/c_riesgo/`): entra en la parte 5 para decir dónde ejecutar.

## 4. Forma de trabajo

El reparto vigente está en `TAREAS.md`. Dependencias: la parte 3 depende de la 2; la 5 depende de la 3 y la 4.

- Cada quien trabaja en **su rama** (`rama_<nombre>`), con **su cuenta**, en **su carpeta**. Carpetas propuestas para lo nuevo: `src/e_proyecciones/` (partes 2 y 3), `src/f_tendencias/` (parte 4) y `src/d_negocio/` (parte 5).
- Cada parte entra a `main` con un **pull request** revisado por otro integrante.
- Los archivos de salida son el contrato entre partes: si alguien cambia una columna, avisa.
- Se respetan las trampas de datos de `HANDOFF.md` §4.

## 5. Entregable final

1. **Reporte:** sigue las 15 secciones que pide el profesor (ver `TAREAS.md`, "Requisitos del profesor").
2. **Presentación:** la misma historia en 10–12 láminas.
3. **Repo reproducible:** cualquiera corre todo desde cero siguiendo el README.

## 6. Por definir en equipo

Está en `TAREAS.md`, en las secciones "Decisiones tomadas" y "Pendiente de decidir".
