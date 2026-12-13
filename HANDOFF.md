# Handoff: lo que falta del proyecto y cómo hacerlo con agentes

> **El reparto, las fechas, el alcance y las decisiones vigentes están en [`TAREAS.md`](TAREAS.md).** Si algo de este documento lo contradice, manda `TAREAS.md`.

> **Limpieza del 12 de diciembre (Diego).** Se quitó del repo lo que era del plan anterior: el pronóstico mensual de 2027 (bloque B, `src/b_pronostico/`), las tiendas en riesgo (bloque C, `src/c_riesgo/`), los reportes del primer EDA (`historia_bacardi.html`, `vias_litros.html` y los scripts `02`, `03` y `04`) y tres tablas de `data/` que ningún script leía. Todo sigue en el historial de git: el último commit que lo tiene es `0bef2cb`. Las entradas viejas de la bitácora (§8) y los ejemplos de §5 todavía los nombran: son historia, no instrucciones.

Para quien toma el proyecto. Léelo completo antes de escribir código. Complementa a `README.md` (datos y hallazgos), `PLAN.md` (el plan vigente, replanteado el 12 de diciembre) y `AGENTS.md` (reglas para cualquier IA).

---

## 1. Contexto en 2 minutos

**Pregunta de negocio:** ¿cuánto va a vender el ron Bacardi en Iowa en 2027, por qué está cayendo, y qué acciones recuperarían venta y cuánto valdrían?

**Datos:** Iowa Liquor Sales (público). Iowa es el único mayorista de destilados de su estado y publica cada venta a cada tienda. Cobertura: enero de 2012 a octubre de 2026, unos 35 millones de registros y unas 2,200 tiendas activas.

Limitaciones que van en el reporte:
- Es *sell-in* (ventas del estado a la tienda), no venta al consumidor.
- Solo cubre Iowa.
- No incluye bares ni restaurantes.

**Lo que ya encontramos (2012 → 2025):**

| | 2012 | 2025 |
|---|---|---|
| Mercado de destilados | $255.2M | $424.8M (+66%) |
| Ron Bacardi, dólares | $7.38M | $4.98M (−32%) |
| Ron Bacardi, litros | 515 mil | 329 mil (−36%) |
| Tiendas que compran ron Bacardi | 1,196 | 1,885 (+58%) |
| Venta por tienda | ~$6,170 | ~$2,640 (−57%) |
| Share de Bacardi dentro del ron | 20% | 15% |

**Diagnóstico:** no es precio, ni distribución, ni volumen de la categoría por sí sola.
- **Precio:** los mismos productos de Bacardi subieron 6% contra 40% de inflación, así que en términos reales es 24% más barato.
- **Distribución:** está en más tiendas que nunca.
- **Es rotación:** cada tienda le vende mucho menos.
- **Se quedó solo con el ron blanco:** el especiado es el 58% de los litros de ron y Bacardi tiene el 0.3% de ese segmento. Malibu (sabores) subió de 8% a 12.5% del ron.
- **Formatos:** los minis son el 21% de las botellas del mercado y solo el 4.7% de las de Bacardi.
- **Canal:** en tiendas de conveniencia (que crecieron 162% en litros), Bacardi bajó de 17% a 11% del ron.

**Estado:** los bloques A (datos y EDA), B (pronóstico) y C (tiendas en riesgo) están hechos. B y C se quitaron del repo el 12 de diciembre. Del plan nuevo (`PLAN.md`) están hechas y en `main` las partes 1 (EDA, Diego), 3 (proyecciones a 2029, Ramsés y Miranda), 4 (qué movió las tendencias, Carlos) y 5 (oportunidad y acciones, Carlos, que toma el lugar del bloque D). Faltan el reporte escrito, la presentación y la integración final.

---

## 2. Antes de empezar

1. **Clonar** el repo o el bundle en una carpeta **fuera de iCloud/OneDrive**. Las carpetas sincronizadas mandan archivos a la nube y los scripts se cuelgan al escribir.
2. **Instalar dependencias:** `pip install -r requirements.txt`. Ya incluye `statsmodels`, `scikit-learn` y `pytest` para modelar.
   - LightGBM sí se puede usar; ya está en `requirements.txt`. (Antes este punto decía que no se usara en Mac: fue un error, corregido el 12 de diciembre).
3. **Dato completo**, solo si vas a tocar el bloque A o regenerar los reportes: correr `python3 src/00_descargar.py` (unos 30 min y 9 GB) y luego `python3 src/01_convertir_parquet.py`. **B, C y D no lo necesitan:** usan las tablas de `data/`.
4. **Abrir Claude Code en la carpeta con Opus 5.5:** en la app, seleccionar el modelo Opus 5.5; en terminal, `claude --model claude-opus-5-5`. `CLAUDE.md` carga `AGENTS.md` solo.
5. **Crear los agentes de la sección 5** (dos archivos en `.claude/agents/`).

### Pruebas de cordura
Si estos números no salen, algo está mal en tu copia. No sigas hasta arreglarlo.

```python
import pandas as pd
m = pd.read_parquet("data/iowa_mensual_marca.parquet")
m["mes"] = pd.to_datetime(m["mes"])
b = m[(m.familia == "Ron") & (m.marca == "Bacardi")]
assert round(b[b.mes.dt.year == 2025].venta_usd.sum() / 1e6, 2) == 4.98
assert round(b[b.mes.dt.year == 2025].litros.sum() / 1e3) == 329
assert round(m[m.mes.dt.year == 2025].venta_usd.sum() / 1e6, 1) == 424.8
assert b.mes.nunique() == 178            # ene 2012 – oct 2026
```

---

## 3. Lo que falta (outline)

> **Ojo:** este outline es del plan original. Los bloques B y C ya están hechos. El bloque D y lo que sigue se replantearon el 12 de diciembre: ver `PLAN.md` §3 (partes 3 a 5; la 2 quedó dentro de la 3) y sus tareas en `TAREAS.md`. Las trampas de §4 siguen valiendo igual.

Cada tarea dice qué se lee, qué se produce y cuándo está terminada. Las rutas de salida son el **contrato entre bloques**: no las cambies sin avisar al equipo.

### Bloque A: cierre de datos (opcional, mejora a C)
- [ ] **A1. Datos por condado.** Población, ingreso mediano (Censo ACS 5 años) y desempleo anual (BLS LAUS) para los 99 condados de Iowa, unidos por código FIPS.
  - Lee: `county_fips_code` del dato completo, o `condado` de `data/iowa_mensual_tienda_ron.parquet`.
  - Produce: `data/condados_iowa.parquet` con columnas `condado, fips, anio, poblacion, ingreso_mediano, desempleo`.
  - Terminado cuando: hay 99 condados por año y ningún nulo en `fips`.
- [ ] **A2. Sección de datos del reporte:** fuente, limpieza y limitaciones. Ya están documentadas en `README.md` y `data/DICCIONARIO.md`.

### Bloques B y C (quitados del repo)

El pronóstico mensual de 2027 (B) y las tiendas en riesgo (C) se hicieron y se quitaron el 12 de diciembre. La parte 3 ya da el total anual de 2027 de Bacardi, y el plan nuevo no usa el modelo por tienda. El código, sus contratos y sus reportes están en el historial de git (último commit que los tiene: `0bef2cb`).

### Bloque D: caso de negocio → `src/d_negocio/`
> **Reemplazado por la parte 5 (hecha, Carlos, 13 de diciembre).** Ver la bitácora (§8). La lista de abajo es la del plan anterior.

- [ ] **D1. Escenario base:** sale de las proyecciones de la parte 3 (`data/proyecciones_2029_ron.parquet`).
- [ ] **D2. Palancas,** cada una dimensionada con un comparable del propio dataset:
  - **Ejecución:** recuperar una fracción de la caída por tienda (el modelo de tiendas en riesgo ya no está en el repo).
  - **Minis y conveniencia:** llevar el % de botellas mini de Bacardi en conveniencia al de Captain Morgan (hoy 4.7% contra 7.8%).
  - **Especiado y sabores:** que Bacardi Spiced alcance en N tiendas la venta por tienda de Malibu.
- [ ] **D3. ROI:** tabla de supuestos explícita (costo por tienda, % de recuperación), venta recuperada y ROI por palanca.
- [ ] **D4. Sensibilidad:** cómo cambia la recomendación si los supuestos varían ±50% (gráfica de tornado).
- [ ] **D5. Recomendación** en una página, más la presentación (10–12 láminas).
- [ ] Terminado cuando: cada número del caso apunta a un archivo de `data/` o a un supuesto listado.

### Integración final
- [ ] Reporte final con las 15 secciones que pide el profesor (ver `TAREAS.md`, "Requisitos del profesor").
- [ ] El repo corre de cero siguiendo el README.

---

## 4. Trampas que el código debe respetar

Esta es la lista completa. README y AGENTS apuntan aquí.

0. **Ya resueltas por la limpieza** (no rehacerlas):
   - los exports de 2021 y 2025 traen ~15–18% de filas duplicadas, que `01` ya quita;
   - 2026 está incompleto (llega al 30 de octubre), así que no se compara como año completo.
1. Usar `litros_calc` o `litros`, **nunca** `sales_liters` (viene redondeado).
2. El precio es dólares ÷ litros. Las columnas de precio por botella están vacías casi todo el periodo.
3. **Minis:** hasta 2019 se registraban como paquetes. Los litros son comparables entre años; las botellas mini, solo desde 2020.
4. **Categorías:** cambiaron de esquema en 2016. No filtrar por `category_name` crudo: usar `familia` y `segmento_ron`.
5. **Patrón** aparece con otro proveedor antes de 2020.
6. **Nada de interpolar** huecos de la serie. Interpolar fabrica autocorrelación: en una prueba previa, un ARIMA "encontró" un AR(1) que la interpolación había creado. Si falta un mes, se deja como faltante y se maneja explícitamente.
7. **Validación siempre temporal.** Cualquier estandarización, selección de variables o elección de hiperparámetros se ajusta **solo con entrenamiento**.
8. `tiendas_activas` de la tabla por marca no se suma entre celdas: una tienda aparece en varias.
9. Sin rutas absolutas: rutas relativas a la raíz del repo (`Path(__file__).resolve().parents[n]`).
10. Nada de archivos de más de 20 MB al repo.

---

## 5. Cómo trabajar con agentes (Opus 5.5 orquesta y revisa)

**Esquema:** la sesión principal de Claude Code corre en **Opus 5.5**. Planea, reparte las tareas a **agentes programadores** (Sonnet 5.5), y **revisa cada entrega antes de aceptarla**. Opus no escribe el grueso del código: decide, revisa, corre y verifica.

### 5.1 Crear los dos agentes

`.claude/agents/programador.md`:

```markdown
---
name: programador
description: Implementa una tarea acotada del HANDOFF.md (un script o módulo de src/) y la corre sobre los datos reales.
model: sonnet
---
Eres programador del proyecto de Iowa Liquor Sales. Antes de escribir, lee AGENTS.md, PLAN.md y la sección del HANDOFF.md de tu tarea.

Reglas:
- Implementa SOLO la tarea asignada, en la ruta indicada. No toques src/00–05 ni archivos de otro bloque.
- Respeta todas las trampas de la sección 4 del HANDOFF.md.
- Código en español (nombres y comentarios), con el estilo de src/06_eda_exploracion.py: funciones cortas, sin clases innecesarias, rutas relativas.
- Corre tu script de principio a fin sobre los datos reales antes de terminar.
- Escribe pruebas mínimas en tests/ (pytest) para lo verificable: formas, columnas del contrato, ausencia de fuga temporal.

Al terminar, responde con: archivos creados o modificados, comando exacto para correrlo, números clave que obtuviste (copiados de la salida, no estimados), y cualquier decisión o duda que el revisor deba conocer.
```

`.claude/agents/revisor.md`:

```markdown
---
name: revisor
description: Revisión independiente, con contexto limpio, de una entrega de código del proyecto antes de juntarla.
model: opus
---
Eres revisor estadístico y de código. Recibes una tarea del HANDOFF.md y los archivos que la implementan. No los corrijas: reporta.

Revisa, en este orden:
1. Fuga de información: ¿algo se ajusta con datos de prueba o del futuro? (escalado, selección de variables, hiperparámetros, variables construidas con t+1).
2. Validación: ¿es temporal y con los cortes del HANDOFF? ¿Se compara contra el base ingenuo?
3. Datos: ¿respeta las trampas de la sección 4 (litros, minis, categorías, interpolación, tiendas_activas)?
4. Contrato: ¿el archivo de salida tiene exactamente las columnas pactadas?
5. Correcto y reproducible: ¿corre de cero? ¿semillas fijas? ¿rutas relativas?
6. Que los números reportados coincidan con lo que produce el código.

Devuelve una lista priorizada: bloqueantes, importantes, menores. Cada punto con archivo:línea y por qué importa.
```

### 5.2 El ciclo por tarea

1. **Opus planea:** toma una tarea del outline (por ejemplo, B1) y la convierte en un encargo con ruta, entradas, salidas y criterio de terminado.
2. **Opus lanza al `programador`** en un *worktree* aislado. B y C son independientes, así que sus tareas pueden correr **en paralelo**, un agente por bloque.
   - **Si un agente tarda demasiado** (más de ~15 minutos en una tarea, o más de lo que debería tardar su script; los de B deben correr en menos de 2 minutos), Opus revisa qué está haciendo:
     - mira los cambios en su *worktree* (`git status`, `git diff`);
     - revisa si hay un script corriendo y la salida que va dejando;
     - y, si hace falta, le pregunta su avance con un mensaje.

     Si está atorado (en un ciclo, esperando algo, o resolviendo algo fuera de su tarea), lo detiene, avisa al usuario de lo que encontró y vuelve a encargar la tarea más acotada.
3. **Opus verifica por su cuenta:** corre el script él mismo, compara los números contra lo que dijo el agente y contra las pruebas de cordura de la sección 2. Nunca acepta un número que no haya visto salir del código.
4. **Revisión independiente:** en tareas de modelado (B2–B4, C1–C4) Opus lanza además al `revisor` con contexto limpio, y cruza ese reporte con su propia revisión.
5. **Correcciones:** los bloqueantes regresan al `programador` con instrucciones concretas. Se repite hasta que no queden bloqueantes.
6. **Cierre:** commit en la rama de la persona (`rama_<nombre>`) con un mensaje que diga qué hace y qué números produce.

### 5.3 Prompt para arrancar la sesión de Opus

Pégalo tal cual en Claude Code (con Opus 5.5 seleccionado):

> Lee AGENTS.md, PLAN.md y HANDOFF.md. Vas a orquestar el bloque [B / C / D] siguiendo la sección 5 del HANDOFF: tú planeas y revisas; el código lo escriben agentes `programador`, y en tareas de modelado pide además una revisión al agente `revisor`. Primero corre las pruebas de cordura de la sección 2 y dime si pasan. Luego muéstrame el plan de tareas del bloque, con el orden y lo que puede ir en paralelo, y espera mi visto bueno antes de lanzar agentes. Si un agente tarda demasiado, revisa qué está haciendo y avísame. Si algo es incierto o confuso, pregúntame antes de actuar. No hagas push a GitHub sin que te lo pida.

### 5.4 Plantilla de encargo para un programador

> Tarea **B2** del HANDOFF.md. Implementa `src/b_pronostico/modelos.py` con los modelos del alcance de `TAREAS.md`, usando la serie de `src/b_pronostico/serie.py`. Entradas: `data/iowa_mensual_marca.parquet`. No escribas archivos en `data/` (eso es B4). Terminado cuando: cada modelo ajusta sobre ene 2012 – dic 2022 y pronostica 2023 sin errores, y `pytest tests/test_b_modelos.py` pasa. Respeta la sección 4. Responde con el formato de cierre de tu definición.

---

## 6. Ramas y entrega

- Una rama por persona: `rama_<nombre>` (por ejemplo, `rama_miranda`). Cada integrante hace commit con **su** cuenta.
- Cada bloque entra a `main` por pull request revisado por otro integrante.
- Los archivos de `data/` que produce la parte 3 son el contrato: `proyecciones_2029` y `proyecciones_2029_ron`. Si cambia una columna, se avisa antes del merge.

## 7. Pendiente de decidir en equipo

Movido a [`TAREAS.md`](TAREAS.md), en las secciones "Decisiones tomadas" y "Pendiente de decidir".

---

## 8. Bitácora de avance (se actualiza en cada sesión)

Para retomar si se corta una sesión. Lo más reciente va arriba.

### 2026-12-13 (Miranda): el reporte enfatiza los modelos probados y por qué se descartaron

**Hecho:** pedido de Miranda. `src/reporte/reporte.py` ahora tiene 25 tablas (antes 22):
- **§9.3, Tabla 7:** las medidas para evaluar y descartar modelos, con su umbral. Las 5 primeras son la regla (`elegir_central`) en orden; MAPE, sesgo, cobertura y BIC describen o eligen método.
- **§10.1, Tabla 8 (embudo):** por predicción (mercado y ron, en dólares y en litros), cuántos modelos se probaron (candidatos + comparación), cuántos le ganan al baseline con todos los cortes, cuántos además desde 2020 y cuál es la central.
- **§10.2–10.4, Tablas 9, 10, 12 y 13:** cada modelo probado en cada predicción con MAPE h1/h3, sesgo, mejora promedio y peor mejora contra el baseline, casos que gana (de 6), dónde pierde y la decisión. Se calculan del detalle de la validación (`e_validacion_detalle_*`, `e_comparacion_modelos_detalle_*`, `e_ron_*_detalle`) con el corte como unidad; el script **verifica** que las mejoras coinciden con los CSV oficiales y que la regla elige las mismas centrales.
- **§10.6, Tabla 16:** los 3 métodos de intervalo probados y su cobertura. **§10.7:** la Tabla 17 suma BIC y alternativas; la Tabla 18 es la calibración de la penalización.
- Se quitaron las tablas que quedaron repetidas (MAPE del mercado y del ron, temario en el mercado, validación en litros y temario en el ron). Los anexos cambiaron de letra: el Anexo C (temario en el ron) pasó al cuerpo; **el uso de IA ahora es el Anexo G**.

**Falta:** que el equipo revise el reporte; sacar el PDF desde el navegador.

### 2026-12-13 (Miranda): el reporte escrito, completo

**Hecho:** `src/reporte/reporte.py` → `reports/reporte_final.html` (unos 10 s). Lee `data/` y las tablas de las partes 3 a 5 (`reports/e_*`, `f_*`, `d_*`) y escribe cada cifra desde ahí; no entrena nada.
- **15 secciones** de los lineamientos (portada a anexos), **10 figuras** (SVG con matplotlib, paleta de referencia de la skill de visualización) y **22 tablas**, numeradas, con título y nota de fuente.
- **Titular en dólares**; los litros en el Anexo A.
- Enfoque de la clase: formulación como regresión supervisada, baseline, validación de origen móvil, regla de selección fijada antes, prevención de fuga, comparación con los 14 modelos del temario, predicción conformal y su cobertura, sesgo-varianza.
- Revisado en capturas del navegador (Edge sin ventana): etiquetas, tablas y saltos.
- Anexo D: el MAPE promedio de las variantes de pandemia es el promedio de los MAPE por horizonte, igual que Ramsés (9.27 y 6.62).

**Pendiente**
- ~~Nombres completos en la portada~~ hechos (constante `INTEGRANTES`, por apellido).
- Que el equipo lo revise; para el PDF, imprimir desde el navegador.
- ~~Decidir si se declara el uso de IA~~: sí, en el Anexo G del reporte (decisión de Miranda).

### 2026-12-13 (Miranda): el titular va en dólares

**Decisión de Miranda:** la variable del titular del reporte y de la presentación es **dólares**. Los litros van como comparación y en el anexo. Coincide con la variable principal de las partes 3 y 5, así que no cambia ningún código ni número. Anotado en `TAREAS.md` ("Decisiones tomadas"; se tacha en "Pendiente de decidir").

### 2026-12-13 (Miranda): revisión de `main` y `rama_miranda` al día

**Hecho**
- `rama_miranda` se adelantó a `origin/rama_miranda` (merges de los PR #5 a #8) y se le juntó `origin/main` (limpieza de Diego, partes 4 y 5 de Carlos). Sin conflictos; los archivos quedaron iguales a `main`.
- **Revisión de `main`** (en una copia aparte):
  - Pasan las 77 pruebas.
  - Se volvió a correr el ron (`validacion.py`, `proyeccion.py`, `otros_modelos.py`, `modelos_ramses.py`). `data/proyecciones_2029_ron.parquet` y sus `reports/e_ron_*.csv` salen idénticos byte por byte: el cambio del calendario a `calendario_base.py` no movió nada. Central en dólares: `ensamble`.
  - Partes 4 y 5 (`f_tendencias`, `d_negocio`): se reproducen. Solo cambian decimales a partir del 13.º y la versión de plotly incrustada en los HTML; ninguna cifra de los informes cambia.
- **Corregido:**
  - Los scripts de `src/e_proyecciones_ron/` fallaban en la consola de Windows al imprimir "≤" (`UnicodeEncodeError`). Ahora imprimen en UTF-8 (`sys.stdout.reconfigure`). Comprobado: `series.py` y `proyeccion.py` corren sin `PYTHONIOENCODING` y las salidas no cambian.
  - `TAREAS.md`, `PLAN.md` y la línea de estado de este archivo decían que lo del ron faltaba juntarlo a `main` y que las partes 4 y 5 estaban sin repartir o sin hacer.

**Pendiente:** el reporte escrito (15 secciones) y la presentación; las personas 3 y 4 siguen sin nombre en `TAREAS.md`. ~~Push de `rama_miranda`~~ hecho con autorización de Miranda. Falta abrir el PR a `main` desde GitHub.

### 2026-12-13 (Carlos): parte 5, oportunidad y acciones para Bacardi

**Hecho:** `src/d_negocio/` con `acciones.py` (cálculo, unos 2 s) e `informe.py`. Salidas: `reports/d_negocio.html` y `reports/d_acciones.csv`, `d_sensibilidad.csv`, `d_contexto.csv`, `d_supuestos.csv`. Lee `data/iowa_mensual_marca.parquet`, `data/proyecciones_2029_ron.parquet` y, para la evidencia del informe, `reports/f_*.csv` de la parte 4.

**Método**
- **Meta** de cada acción: una participación de Bacardi en el segmento que ya se vio en el dato.
  - Especiado: la marca que entró a la línea con más éxito (menos de 0.5% en 2019, la mayor en 2025, sin Bacardi ni Members Mark / Kirkland). Sale Calypso.
  - Saborizado: la participación de Bacardi en 2019.
  - Conveniencia y 1.75 L: la participación de Bacardi en el resto de los canales o formatos.
- **Valor de la meta en 2029** = (meta − participación de 2025) × tamaño del segmento en 2029 (parte 3, central). La conveniencia no está proyectada: ron proyectado × la parte del canal en 2025 (supuesto).
- **Economía:** valor esperado = valor × efectividad (supuesto, 50%). Lo que le llega a Bacardi = venta del estado / 1.5 (Iowa Code § 123.24: recargo de hasta 50% en promedio). Gasto máximo anual = eso × margen (supuesto, 50%). No hay costo inventado.
- **Sensibilidad:** un factor a la vez: efectividad, margen y brecha ±50%; el segmento a li_80, ls_80 y al escenario reciente.

**Resultados**
- Bacardi: $4.98 M (2025) → $4.65 M en 2029 (−6.7%; en litros −11.7%).
- Valor esperado en 2029, en dólares: saborizado $150 mil (meta 21.6% vs 17.0% en litros), 1.75 L $112 mil, conveniencia $100 mil, especiado $91 mil. Gasto máximo: de $30 mil a $50 mil al año.
- El orden en dólares no cambia en ningún caso de la sensibilidad. En litros, el especiado sube al segundo lugar porque Calypso es barata.
- Recomendación: recuperar el saborizado (en 750 ml y 1.75 L), cerrar la brecha en 1.75 L, conveniencia como participación y no apostar al especiado.

**Para el reporte:** las acciones se traslapan (no se suman); las metas son comparables, no pruebas de que funcionen. Se usa 2029 y no 2030 porque las proyecciones llegan a 2029.

**Pruebas:** `tests/test_d_negocio.py`, 11 pruebas (participaciones entre 0 y 1 y que suman 1, brecha y valor de la meta, tamaños iguales a la parte 3, conveniencia, comparable sin Bacardi ni marcas propias, economía, sensibilidad en la dirección esperada). En el repo pasan las 77.

**Pendiente:** reporte escrito (15 secciones) y presentación.

### 2026-12-13 (Carlos): parte 4, qué movió las tendencias

**Hecho:** `src/f_tendencias/` con `tendencias.py` (cálculo, unos 10 s) e `informe.py`. Salidas: `reports/f_tendencias.html` y `reports/f_*.csv`. Solo lee `data/`.

**Método**
- **Año de quiebre:** regresión lineal por tramos, continua, sobre el log de la serie anual de 2012 a 2025.
  - Admite 0, 1 o 2 quiebres, con al menos 3 años por tramo, y se elige por BIC.
  - Cada quiebre cuenta como 3 parámetros. Con 2, la simulación de `calibrar()` da quiebres falsos en 28% de las rectas con ruido de 2–3%; con 3, en 10%. Acierta los dos quiebres, a ±1 año, en 96–100% de los casos. Ver `reports/f_calibracion.csv`.
- **Por dónde llegó el crecimiento:** factores que se multiplican, cuyos logaritmos suman exacto.
  - Venta = litros × precio.
  - Precio = precio dentro de la marca o formato × mezcla.
  - Litros = tiendas que compran ron × cobertura × litros por tienda.
  - Además, el cambio en litros se parte entre tiendas continuas, nuevas y las que salen, y se reparte por formato, canal y marca.
- **Fuentes externas:** 11 hechos citados, cada uno cruzado con el dato (Tabla 4.8). Consultadas el 13 de diciembre.

**Resultados**
- **Malibu:** cambia de tendencia en 2014.
  - De 2014 a 2021 crece 8.2% al año en litros; desde 2021 cae 5.4% al año.
  - En las 912 tiendas que compraban ron en 2014 y en 2021 creció 69.9%, contra Bacardi −13.4%, Captain Morgan −2.4% y el ron −0.4%. Le ganó litros a otras marcas en las mismas tiendas.
  - El crecimiento vino del 750 ml (44%) y del 1.75 L (42%), con el precio real a la baja (−7%).
- **Tiendas nuevas:** son unas 4 veces más chicas (598 L de ron contra 2,423 L en 2021). Por eso la venta por tienda baja en todas las marcas.
- **Bacardi:** de 2012 a 2025, en las tiendas que siguen, cae 41.8%; Malibu sube 11.2%.
  - Alerta: su cobertura bajó de 95% a 85% de las tiendas de ron entre 2021 y 2025.
- **Tequila:** crece 4.6% al año hasta 2019, acelera a 18.9% en 2019–2021 y baja a 2.2% después.
  - De 2012 a 2025: dólares +226%, litros +94% y precio por litro +69% (la mezcla +41%, el precio dentro de cada marca +20%; el precio real +20%).
  - De 2021 a 2025 crecen Don Julio y Teremana y caen Juárez y Patrón. Patrón es de Bacardi: en el dato aparece con su proveedor desde 2020.
- **Bacardí Spiced:** se relanzó en 2020, pero su especiado en Iowa bajó de 6.7 mil L (2020) a 3.3 mil L (2025).

**Para el reporte:** son cuentas contables, no causales. Los quiebres de 2021 coinciden con la pandemia. El tequila no tiene la cuenta por tiendas porque la tabla por tienda solo trae ron.

**Pruebas:** `tests/test_f_tendencias.py`, 15 pruebas (quiebre conocido, recta sin quiebre, calibración, identidades de las descomposiciones y cuadre entre la tabla por tienda y la tabla por marca). En el repo pasan las 66 (después de que `main` quitó los bloques B y C).

**Pendiente:** parte 5, que usa la sección 6 del informe como insumo.

### 2026-12-12 (noche, Diego): limpieza del repo, fuera lo del plan anterior

- **Se quitó:** `src/b_pronostico/`, `src/c_riesgo/`, sus pruebas, `data/pronostico_2027.parquet`, `data/tiendas_riesgo.parquet`, los `reports/b_*` y `reports/c_*`; `src/02_eda_html.py`, `src/03_historia_bacardi.py`, `src/04_vias_litros.py`, `reports/historia_bacardi.html`, `reports/vias_litros.html`; y `data/mensual_total.parquet`, `data/mensual_categoria.parquet` y `data/mensual_bacardi_ron.parquet`. `clase/` no se tocó.
- **Por qué:** eran del plan anterior al replanteamiento. El bloque B daba $4.61M para Bacardi en 2027 y la parte 3 da $4.77M; `mensual_bacardi_ron.parquet` definía Bacardi por proveedor y no por marca ($5.16M contra $4.98M en 2025) y nadie lo leía.
- **Dos piezas que lo vigente sí usaba se movieron sin cambios:**
  - el calendario de días hábiles, festivos y pandemia, de `src/b_pronostico/serie.py` a `src/e_proyecciones_ron/calendario_base.py` (lo carga `series.py` del ron). Comprobado: da lo mismo para los 216 meses de 2012 a 2029;
  - la lista curada de marcas, de `src/03_historia_bacardi.py` a `src/marcas_curadas.py` (la importa `05_exportar_dataset.py`). Comprobado: son las mismas 100 marcas. **Aviso por la regla de no tocar `05`:** solo cambió de dónde lee la lista, no la limpieza; `05` no se pudo correr aquí porque necesita el dato completo.
- **Regenerado:** `reports/eda_exploracion.html` (sin los enlaces a los dos reportes viejos) y `reports/e_ron_informe.html` (ya no nombra el bloque B y lista las pruebas que quedan).
- **Pruebas:** pasan las 51 que quedan (`tests/test_e_proyecciones.py` y `tests/test_e_proyecciones_ron.py`).
- **Para recuperar algo:** `git show 0bef2cb:<ruta>` o `git checkout 0bef2cb -- <ruta>`.

### 2026-12-12 (noche, Miranda, 9): fechas corregidas, documentos al día y rama lista para el PR

- **Fechas:** las entradas que decían 2026-12-13 se escribieron el sábado 12 en la noche. El 13 salió de la hora UTC: los commits de las 19:00 a las 22:30 de hora local ya eran el día 13 en UTC. Se corrigieron en esta bitácora, en `TAREAS.md`, en `METODO.md`, en `informe.py` y en `modelos.py`, y se regeneró `reports/e_ron_informe.html` (solo cambia esa fecha y los identificadores de las gráficas). La entrega sí es el domingo 13 y no se tocó.
  - Las entradas de Miranda se renumeraron: "(noche, Miranda, 4)" a "(noche, Miranda, 8)".
  - `src/e_proyecciones/README.md` todavía dice "13 de diciembre", pero es de Ramsés y no se tocó.
- **`TAREAS.md`:** la parte 3 ya no está "a medias": está hecha, y lo de Miranda falta juntarlo a `main`. Se actualizó lo que lleva el PR de `rama_miranda`.
- **`PLAN.md`:**
  - la parte 2 aparece como quitada, porque quedó dentro de la 3;
  - la parte 3 se reescribió con lo que se hizo: 2029, dólares, la regla de la central por parte, los cortes en octubre y los dos archivos de salida;
  - se quitó la dependencia de la 3 en la 2.
- **`README.md`:** lista los informes del ron.
- **`AGENTS.md`:** dice "2029" en lugar de "2030".
- **`HANDOFF.md`:** se actualizaron el estado (§1), la nota de §3 y los contratos (§6).
- **Nombres, como los marcaron Diego y Ramsés:**
  - `TAREAS.md`: "Persona 1 (Miranda)" y el bloque B "(hecho)" en el reparto;
  - `PLAN.md`: "Parte 3 … (Ramsés y Miranda) — hecha".
- **Sigue diciendo 2030:** la parte 5 de `PLAN.md` y de `TAREAS.md` ("valor de cada acción en 2030"), aunque las proyecciones llegan a 2029. Lo tiene que decidir el equipo.
- **Pruebas: pasan 67 de 67.**

**Pendiente**
- ~~Push de `rama_miranda`~~ hecho con autorización de Miranda. Falta abrir el PR a `main` desde GitHub, porque en esta máquina no está `gh`.
- Avisar a Ramsés y a Diego (ver las entradas de abajo).
- `test_sin_fuga_temporal` del bloque B sigue sin poder fallar.

### 2026-12-12 (noche, Miranda, 8): la central del ron pasa a los modelos de Ramsés

**Decisión de Miranda: se adoptan `ridge_var` como central en litros y `ensamble` como central en dólares**, porque son los que mejor predicen el ron según la regla.

- **`modelos.py`:** `ridge_var` y `ensamble` están en `MODELOS` (función `modelo_ramses`). Llaman al `proyectar` de Ramsés sin cambiar su código, con el escenario larga.
  - El sistema son las 12 series sin minis.
  - Los minis se proyectan solos, con los meses desde agosto de 2019, y necesitan 48 meses. Con estos modelos se validan solo con los cortes de 2023 y 2024. `validacion.py` salta las filas de minis sin proyección.
- **La regla los elige sola:** en litros `ridge_var` (cumplen también el `ensamble` y la Ridge de 5 años) y en dólares el `ensamble` (es el único que cumple).
- **Escenarios:** siguen siendo la Ridge con tendencia, desde 2012 y con quiebre en 2022.
- **Los 5 modelos de Ramsés** (`modelos_ramses.py`): su `ridge_tendencia` y su `gbm_var` no cumplen la regla con el ron.
- **2029 contra 2025, central:**

  | Serie | Litros (`ridge_var`) | Dólares (`ensamble`) |
  |---|---|---|
  | Ron | −7.1% (IC 80%: 1,834 a 2,338 mil L) | −2.6% |
  | Bacardi | −11.7% (253 a 333 mil L) | −6.7% (4.0 a 5.3 millones) |
  | Ron blanco | −15.3% | |

  Escenarios del ron en litros: larga −0.8%, reciente −19.0%.
- **MAPE a 1 y 3 años en litros:** `ridge_var` 5.7% y 10.0%, contra 6.8% y 13.1% del baseline.
- **Cobertura del intervalo al 80%:** 76% a 81% según el horizonte; por serie, 72% a 90%.
- **Ojo para el reporte:**
  - `ridge_var` deja los rezagos casi en cero y crece al ritmo interanual promedio desde 2014 (−1.6% al año en el ron). Es más lento que la caída de 2021–2025: si esa caída sigue, la central se queda corta, y el escenario reciente (−19%) es el riesgo.
  - A 3 años, en 2023–2025, `ridge_var` sobreestimó 12.1%.
- **Actualizado:** `graficas.py`, `informe.py` (resumen, modelos, validación, investigación y limitaciones), `METODO.md` (§3.5 nueva y tablas) y `TAREAS.md`.
- **Pruebas: pasan 67 de 67.** Nueva: `test_modelos_de_ramses`. La de fuga ya cubre los dos modelos.

**Pendiente**
- PR de `rama_miranda` a `main` (Miranda pidió esperar).
- Avisar a Ramsés:
  - su `ridge_var` y su `ensamble` son la central del ron;
  - en el ron, en litros, `ridge_var` sí cumple su regla.

### 2026-12-12 (noche, Miranda, 7): los modelos de Ramsés, probados con el ron

`src/e_proyecciones_ron/modelos_ramses.py` corre el `ingenuo`, el `ridge_var` y el `ensamble` de Ramsés con su propio código (`proyectar`, escenario larga). Usa las 12 series del ron sin minis como sistema, los mismos cortes y la misma regla. Salidas: `reports/e_ron_modelos_ramses*.csv`. Tarda unos 25 segundos. **No cambia la salida oficial.**

**Comprobación:** su `ingenuo` es idéntico a nuestro baseline (diferencia de 0.0000% en 696 filas).

**Con los modelos de Ramsés como candidatos, la regla cambia la central en las dos variables.**

| Variable | Central actual | Central con la regla | Mejora del ganador sobre el baseline (desde 2020, h = 1/2/3) | Mejora de la central actual |
|---|---|---|---|---|
| Litros | `ventana_reciente` | `ridge_var` | +0.9 / +3.5 / +3.7 puntos (gana en 80%/100%/100% de los cortes) | +0.2 / +2.0 / +2.3 (gana en 40%/75%/100%) |
| Dólares | baseline | `ensamble` | +0.1 / +1.2 / +1.0 (gana en 60%/75%/67%) | — |

En dólares el `ensamble` cumple la regla por poco, igual que en la parte de Ramsés.

**2029 contra 2025 si se adoptan:**

| Variable | Ron | Bacardi |
|---|---|---|
| Litros, `ridge_var` | −7.1% (hoy −19.2%) | −11.7% (hoy −16.8%) |
| Dólares, `ensamble` | −2.6% (hoy −1.8%) | −6.7% (hoy −3.1%) |

**Lectura:**
- El `ridge_var` deja los rezagos casi en cero (coeficiente máximo de 0.06, estandarizado). En la práctica es "crecer al ritmo interanual promedio desde 2014": −1.6% al año en litros del ron, más pandemia y calendario. Ramsés vio lo mismo.
- Cambiar la central suavizaría mucho la caída en litros.
- Para el ron, sus modelos son una prueba fuera de muestra: se definieron con otras series.

**Pendiente**
- ~~Decidir si se adoptan como central~~: se adoptaron (entrada de arriba).

### 2026-12-12 (noche, Miranda, 6): el ron, en dólares y con el contrato de Ramsés

**Decisión de Miranda: el ron usa el contrato nuevo de Ramsés, con los dólares como variable principal.**
- `data/proyecciones_2029_ron.parquet` tiene ahora las 8 columnas de `data/proyecciones_2029.parquet` en su orden: `serie, anio, variable, escenario, modelo, valor, li_80, ls_80`. Les siguen `grupo, li_95, ls_95`. Son 312 filas: 2 variables × 13 series × 3 escenarios × 4 años. `venta_usd` va primero.
- La regla de la central se aplica por variable, sin cambios:
  - en dólares, ningún modelo del ron cumple y la central es `ingenuo`;
  - en litros sigue `ridge_ventana_5a`.

  Los escenarios siguen con `ridge_tendencia`. No se adoptaron el `ensamble` ni el `ridge_var` de Ramsés.
- **2029 contra 2025 en dólares, central:**
  - ron −1.8%: 33.3 millones (IC 80%: 29.2 a 37.9);
  - Bacardi −3.1%: 4.8 millones (4.1 a 5.7).

  Escenarios del ron: larga +4.5%, reciente −15.4%. Los números en litros no cambiaron (ron −19.2%, Bacardi −16.8%).
- **Ojo para el reporte:** la central en dólares casi no cae porque es el baseline, mientras que la de litros cae 19%. Los dólares mezclan volumen y precio.
- La tabla de 2029 en dólares se agregó a `reports/e_ron_proyecciones.html` y a la tabla 4.2 de `reports/e_ron_informe.html`. El resto del informe sigue analizando en litros.
- **Resumen del informe** (`5ebd464`): suma un indicador en dólares, explica por qué dólares y litros difieren y anota el criterio de la central.
  - Por qué difieren: con el mismo modelo las dos variables dan casi lo mismo. Con el baseline el ron da −1.8% en dólares y −2.5% en litros; con la Ridge de 5 años, −16.8% y −19.2%. La brecha viene de qué modelo ganó en cada variable. El precio por litro del ron subió solo 7.7% de 2019 a 2025.
  - Criterio de la central: el modelo que mejor predice cada parte, no el mismo modelo.
- `test_contrato_proyecciones` revisa las dos variables y la central de cada una.
- `informe.py` falla al imprimir "≈" en una consola cp1252 de Windows. Se corre con `PYTHONIOENCODING=utf-8`.

**Pendiente**
- PR de `rama_miranda` a `main`.
- ~~Igualar la central en dólares al `ensamble` de Ramsés~~. **Decisión de Miranda: no tienen que usar el mismo modelo, sino el que mejor predice cada serie** (lo que ya hace la regla). Opcional: probar el `ensamble` y el `ridge_var` de Ramsés con las series del ron, porque hoy no están entre los candidatos.
- Avisar a Ramsés y a Diego (ver las entradas anteriores).

### 2026-12-12 (noche, Miranda, 5): se junta `main` con el PR #4 de Ramsés

Se juntó `origin/main` (`e02c34c`) en `rama_miranda`. Solo hubo conflicto en `HANDOFF.md` y `TAREAS.md`; se conservaron los dos lados. El código no choca (`src/e_proyecciones/` contra `src/e_proyecciones_ron/`).

Después de la revisión del ron (hasta `ec27787`), Ramsés cambió su parte:
- **Variable principal: dólares**; los litros, como anexo.
- **Contrato nuevo** de `data/proyecciones_2029.parquet`: `serie, anio, variable (venta_usd|litros), escenario, modelo, valor, li_80, ls_80`.
- Central en dólares: `ensamble` (baseline + Ridge sobre crecimientos); en litros: `ingenuo`. Escenarios con `ridge_var`.

**`data/proyecciones_2029_ron.parquet` ya no sigue ese contrato:** solo trae litros, con columna `litros` y sin `variable`. Su central en litros es `ridge_ventana_5a`, y sus escenarios, `ridge_tendencia`.

**Pendiente**
- ~~Decidir si el ron también va en dólares~~ hecho (entrada de arriba).
- ~~Push de `rama_miranda`~~ hecho con autorización de Miranda. Falta el PR a `main`.
- Los pendientes de la entrada anterior siguen abiertos.

### 2026-12-12 (noche, Miranda, 4): Parte 3 del ron homologada con la de Ramsés

Se revisó `origin/rama_ramses` (hasta `ec27787`) y se igualó la parte del ron a la suya.
- **Horizonte 2026–2029** (antes 2030) y **validación igual a la suya:** cortes en octubre de 2017 a 2024, horizontes 0 a 3.
- **Salida:** `data/proyecciones_2029_ron.parquet` (se borró `proyecciones_2030_ron.parquet`). Las 7 columnas de Ramsés en su orden, más `grupo, li_95, ls_95`. Como en su tabla, solo la central lleva intervalo.
- **Regla de la central:** la suya (`elegir_central`), con el corte como unidad y todos los cortes y desde 2020. Nueva salida: `reports/e_ron_validacion_vs_baseline.csv`.
- **Escenario reciente:** ahora es el quiebre de pendiente en enero de 2022 (`tendencia_post`, el `t_post` de Ramsés). La ventana de 5 años queda como modelo `ventana_reciente`.
- **Decisión de Miranda: aplicar la regla tal cual.** En litros la cumple la Ridge con los últimos 5 años, que pasa a ser la central (`modelo` = `ridge_ventana_5a`). Su ventaja a 1 año es mínima: +0.2 ± 2.4 puntos de MAPE desde 2020, gana en 2 de 5 cortes. En dólares, la central sigue siendo el baseline.
- **2029 contra 2025, central:**
  - ron −19.2% (IC 80%: 1,600 a 2,028 mil L);
  - Bacardi −16.8% (235 a 319 mil L);
  - ron blanco −18.4%.
  
  Con el baseline serían −2.5% y −3.5%. Escenarios para el ron: larga −0.8%, reciente −19.0%.
- **Intervalo:** se probó el método de Ramsés (cuantil con solo los 6 a 8 errores de cada serie) con las series del ron. Cobertura al 80% por serie:
  - el de Ramsés: 86% a 93%; al 95% no existe;
  - el normalizado: 72% a 86%.
  
  Se queda el normalizado, pero se adoptó su regla de que el ancho no baje con el horizonte.
- **Modelos del curso:** se agregaron Elastic Net, PCR, SVR y Extra Trees. LightGBM no está instalado en esta máquina. PCR también cumple la regla; no se usa como central (comparación de 15 modelos más).
- **Cruce con el código de Ramsés:**
  - nuestro baseline es idéntico a su `ingenuo`;
  - nuestras Ridges difieren de las suyas 0–3%, salvo Malibu con tendencia larga (18% en 2029, por la elección de α);
  - su `ridge_var` difiere de nuestro quiebre 6% o menos en el ron, Bacardi y el ron blanco. No se adoptó porque usa rezagos.
- **Pruebas: pasan 47 de 47** en el repo. Nuevas: validación como la de Ramsés, quiebre de 2022, regla de la central, cuantil monótono, cuantil de Ramsés y el contrato nuevo. La de fuga ya cubre los 6 modelos.

**Pendiente**
- ~~Push de `rama_miranda`~~ hecho con autorización de Miranda (GitHub en `958bf1b`). Falta el PR a `main`.
- Avisar a Ramsés:
  - la central del ron no es el baseline: su regla la elige;
  - su método de intervalo, con 6 a 8 errores por serie, da intervalos al 80% con cobertura de 86% a 93% en el ron.
- Al juntar con `rama_ramses` habrá conflicto en `TAREAS.md` (Parte 3) y en `HANDOFF.md`.
- Avisar a Diego de lo de los minis en el EDA.
- `test_sin_fuga_temporal` del bloque B sigue sin poder fallar.

### 2026-12-12 (noche, Miranda, 3): Parte 3 del ron, central, intervalos por serie y modelos del curso

Cambios tras revisar `rama_ramses` (mercado, tequila, whisky y vodka):
- **Tabla de salida con las columnas de Ramsés.** `data/proyecciones_2030_ron.parquet` ahora tiene `serie, anio, escenario, modelo, litros, li_80, ls_80` más `grupo, li_95, ls_95`. `escenario` ∈ central (`modelo` = ingenuo), larga y reciente (`modelo` = ridge_tendencia); los tres con intervalo. La lineal y la Ridge + boosting quedan solo en `reports/e_ron_proyecciones.csv`.
- **Decisión de Miranda: la central es el baseline**, igual que en la parte de Ramsés. Con el corte como unidad, la Ridge (tendencia larga) mejora al baseline 0.0 ± 2.4 puntos de MAPE a 1 año y +4.6 ± 4.0 a 4 años. Sin los cortes de 2019 a 2021 (baseline con años de pandemia), queda en −0.7 ± 2.0 y +1.4 ± 2.8. Bacardi 2030, central: −3.5% contra 2025 (IC 80%: 260 a 388 mil L).
- **Intervalos con ancho por serie** (conformal normalizado): intervalo = proyección · exp(±q·f), con f = error medio de la serie / error medio de las 12. Cobertura por serie al 80%: antes 59% a 100%, ahora 69% a 90%; Malibu f ≈ 1.6. Salida nueva: `reports/e_ron_conformal_series.csv`.
- **Modelos del curso** (`modelos_clase.py`, `otros_modelos.py` → `reports/e_ron_otros_modelos*.csv`): polinomial, Lasso, KNN, árbol, Random Forest, Gradient Boosting y MLP, directos y sobre los residuos de la Ridge. Ninguno mejora a la Ridge:
  - los directos de árboles y KNN no extrapolan (15% a 16% a 4 años, como el baseline);
  - la MLP directa es inestable (36% a 1 año); es `MLPRegressor` porque TensorFlow no está instalado;
  - sobre los residuos, todos dan lo mismo que la Ridge.
- Informe (`reports/e_ron_informe.html`) y `METODO.md` actualizados. Pruebas nuevas: intervalo por serie, contrato nuevo y fuga para los 11 modelos del curso (alteran el panel completo, así que sí pueden fallar). **Pasan 38 de 38** en el repo.
- `proyeccion.py` tarda ≈3 min en esta máquina (no ≈20 s como decía antes); `otros_modelos.py`, varios minutos.

**Pendiente**
- ~~Push de `rama_miranda`~~ hecho con autorización de Miranda (GitHub en `02500aa`). Falta el PR a `main` y avisar a Ramsés que la tabla del ron ya usa sus columnas.
- Avisar a Diego de lo de los minis en el EDA.
- `test_sin_fuga_temporal` del bloque B sigue sin poder fallar.

### 2026-12-12 (noche, Miranda, 2): informe de la Parte 3 del ron, con investigación

**Hecho**
- `src/e_proyecciones_ron/informe.py` → **`reports/e_ron_informe.html`**: informe explicativo para el equipo y el reporte final. Trae:
  - resumen;
  - qué se estima;
  - modelos;
  - resultados con gráficas de las 13 series;
  - todas las pruebas (datos, validación por horizonte, años antiguos contra recientes, error por serie, cobertura conformal, coherencia);
  - lo que se descartó (VAR, árboles solos, KFold);
  - limitaciones y referencias.
- Al generarse corre `pytest` y muestra el resultado de cada prueba: hoy pasan 26 de 26 (≈2 min).
- **Investigación con fuentes externas** (sección 4.4). Las cifras de Iowa salen de `data/`; las externas se verificaron leyendo las páginas:
  - según Impact Databank (vía Vinetur, sept. 2026), el ron en EE. UU. cayó **20.9%** de 2021 a 2025, y en Iowa cayó **21.0%**: misma caída, no es algo local;
  - la industria atribuye la caída sobre todo al ron blanco en venta para llevar; en Iowa el blanco cayó 26.5% y Bacardi 24.7%;
  - NielsenIQ (mar. 2026): en bares, el ron bajó a 8.8% de las ventas de destilados;
  - DISCUS (feb. 2026): en 2025 los destilados cayeron 2.2% en ingresos y los RTD con destilado crecieron 16.4%.
- **Conclusión de la investigación:** la evidencia externa favorece el escenario de **tendencia reciente** como central. La decisión sigue siendo de la Parte 2.
- No se citan The Spirits Business ni BevNET: sus páginas negaron el acceso y no se pudieron verificar.

**Pendiente**
- ~~Push a `rama_miranda`~~ hecho con autorización de Miranda (GitHub en `b6f9fb4`). Falta el PR a `main`.
- Avisar a Diego de lo de los minis en el EDA.

### 2026-12-12 (noche, Miranda): Parte 3 del ron, proyecciones a 2030

**Qué se estima:** los litros por año de 2026 a 2030 (dólares como segunda vista), con intervalo, de 13 series: el ron, sus 4 líneas, sus 5 formatos y Bacardi, Captain Morgan y Malibu. El mercado, el tequila, el whisky y el vodka los hace el compañero.

**Hecho**
- Se unió `origin/main` (bloque C, EDA nuevo, plan replanteado) a `rama_miranda`; conflictos de `HANDOFF.md` y `README.md` resueltos conservando las dos partes.
- `src/e_proyecciones_ron/`: `series.py` → `validacion.py` (≈1.5 min) → `proyeccion.py` (≈20 s) → `graficas.py`. El método completo, con lo que se usó de las notas del curso, está en `METODO.md`.
- **Decisión de Miranda: solo variables temporales**, sin series de tiempo ni modelos autorregresivos (se probó un VAR y se quitó). Variables: tendencia, mes, días hábiles, festivos y pandemia. Modelos sobre log(litros), con datos mensuales sumados a años:
  - baseline (repetir el último año);
  - regresión lineal;
  - Ridge con `tendencia_larga` (desde 2012);
  - Ridge con `tendencia_reciente` (últimos 60 meses);
  - Ridge + Gradient Boosting sobre los residuos.
- Validación con origen en octubre de 2016 a 2024, horizontes de 0 a 4 años (2030 = h4). MAPE del total anual a 4 años:
  - baseline: 15.0%;
  - lineal, Ridge con tendencia larga y Ridge + boosting: 10.4%;
  - tendencia reciente: 12.0%.
  
  A 1 año casi empatan. La regularización y el boosting no mejoran a la lineal; se reporta la Ridge por interpretable.
- **Advertencia:** en 2023–2025 todos los modelos sobreestimaron (9% a 14% a 2–4 años). La tendencia larga proyecta un rebote en Malibu y el saborizado. El escenario central lo decide la Parte 2.
- 2030 contra 2025, en litros (tendencia larga / reciente):
  - Ron: −2% / −24%;
  - Bacardi: −7% / −21%;
  - Captain Morgan: −8% / −26%;
  - Malibu: +29% / −12%.
- Intervalos conformales por modelo y horizonte. Cobertura dejando un origen fuera: 78–82% (nominal 80%) y 94–98% (nominal 95%).
- Coherencia: las líneas suman el ron (<0.2% con tendencia larga, 3.3% con reciente); Bacardi de abajo hacia arriba (línea × su parte) difiere de su proyección directa entre −1.7% y +2.3%.
- **Minis:** su registro cambia en **agosto de 2019**, y los litros tampoco son comparables (el EDA dice que sí lo son: avisar a Diego). Llevan una indicadora y su intervalo es aproximado.
- Salidas: `data/proyecciones_2030_ron.parquet` (serie, grupo, anio, escenario, litros, li_80, ls_80, li_95, ls_95), `reports/e_ron_*.csv` y `reports/e_ron_proyecciones.html`.
- `tests/test_e_proyecciones_ron.py`: 10 pruebas (incluye una de fuga que sí altera los datos que reciben los modelos). En total pasan las 26 del repo.

**Pendiente**
- Que el compañero use las mismas columnas para el mercado, el tequila, el whisky y el vodka, para juntar las dos tablas.
- La Parte 2 decide el escenario central.
- Avisar a Diego de lo de los minis en el EDA.
- `test_sin_fuga_temporal` del bloque B sigue sin poder fallar (ver la revisión del 12 de diciembre); falta corregirla.
- ~~Push de `rama_miranda`~~ hecho con autorización de Miranda (GitHub en `2d6fef6`). Falta el PR a `main`.

### 2026-12-12 (noche): parte 3, proyecciones a 2029 del mercado, tequila, whisky y vodka (Ramsés)

- **Alcance acordado:** esta es solo una parte de la parte 3: esas 4 series. El ron, sus líneas, sus formatos y las marcas los va a hacer Miranda (pendiente). Se usan modelos de ML con variables temporales (no ARIMA, ETS ni GARCH). **El horizonte es de 3 años** (cierre de 2026 y 2027–2029), no 2030: a 5 años solo había 4 cortes para validar. Código en `src/e_proyecciones/`; metodología y números en su `README.md`.
- **Variable principal: dólares corrientes (`venta_usd`)**, porque el caso de negocio se mide en dinero. Los litros se corren igual y van como anexo. Ojo: los dólares mezclan volumen y precio (de 2019 a 2025 el mercado subió +21.6% en dólares y bajó −0.5% en litros; descontando el CPI, −3.4%).
- **Validación:** cortes en **octubre** de 2017 a 2024, igual que el dato real (que termina en octubre de 2026). Así 2026 se valida como horizonte 0 y 2027–2029 como horizontes 1–3. La unidad es el corte, porque las 4 series no son independientes (correlación de errores mercado–whisky: 0.97 a 0.98).
- **Dólares: central = promedio de baseline y Ridge sobre crecimientos** (`ensamble`), el único que cumple la regla de `validacion.elegir_central`. Mejora contra el baseline a 1, 2 y 3 años: +1.3, +2.9 y +5.0 puntos con todos los cortes; +0.1, +0.7 y +1.9 desde 2020 (chica frente a su dispersión). En 2029 (millones de dólares, contra 2025): mercado 445.0 (+4.8%, 80%: 370–535), tequila 49.3 (+11.5%, 31–78), whisky 175.6 (+7.9%, 146–211), vodka 95.0 (+4.1%, 86–105).
- **Litros (anexo): ningún modelo le gana al baseline** desde 2020, así que la central es repetir los últimos 12 meses (2029 contra 2025: mercado −2.8%, tequila −2.2%, whisky −2.9%, vodka −1.7%).
- **Modelos del temario** (`comparar_modelos.py`, en las dos variables): regresión lineal, Ridge, Lasso, Elastic Net, PCR, KNN en crecimientos y en niveles, árbol, Random Forest, Extra Trees, HistGradientBoosting, LightGBM, SVR y MLP. Ninguno cumple la regla en ninguna variable; en dólares PCR es el que más se acerca.
- **Escenarios sin intervalo** (Ridge sobre crecimientos, que en la práctica es "crecer al ritmo promedio"). En dólares, ritmo 2012–2026 / ritmo desde 2022, 2029 contra 2025: mercado +11.4% / +1.7%; tequila +26.6% / +16.8%; whisky +16.8% / +4.8%; vodka +10.1% / +0.7%.
- **El VAR no encontró relaciones entre series:** Ridge dejó los rezagos casi en cero. No venderlo como tal en el reporte.
- **Indicadora de pandemia** (`variantes_pandemia.py`): en litros la actual (mar 2020 – dic 2021) es la mejor o empata; en dólares al `ensamble` le va algo mejor sin indicadora. No se cambió (sería ajustar a la validación); queda como sensibilidad.
- **Contrato** `data/proyecciones_2029.parquet`: `serie, anio (2026–2029), variable (venta_usd|litros), escenario (central|larga|reciente), modelo, valor, li_80, ls_80`. Los límites solo vienen en la central. **Cambió el 12 de diciembre en la noche:** antes la columna era `litros` y no había `variable`; ahora hay que filtrar `variable == "venta_usd"` para la vista principal. Los CSV de `reports/` llevan sufijo `_venta_usd` o `_litros`.
- **Pruebas:** `tests/test_e_proyecciones.py` (17 casos: la serie y la ausencia de fuga temporal en los 5 modelos, para cada variable, más el ensamble, el baseline y el contrato). Con B y C pasan las 32.
- **La parte 2 (efecto de la pandemia) se quitó de `TAREAS.md`:** quedó dentro de esta parte (indicadora de pandemia, sus variantes y los dos escenarios).

### 2026-12-12 (noche): replanteamiento del plan después del EDA (Diego)

- **Qué cambió:** `PLAN.md` se reescribió y `TAREAS.md` tiene una sección nueva, "Plan nuevo: partes 2 a 5". Es propuesta de Diego; **falta que el equipo la confirme y la reparta**. No se escribió código nuevo.
- **Por qué:** el plan original suponía que Bacardi caía por ejecución en tienda. El EDA muestra que 88% de los litros perdidos se explican por la caída del ron y de sus líneas (sobre todo el blanco) y 12% por participación dentro de la línea.
- **El plan nuevo:** Parte 1, EDA (Diego, hecha). Parte 2, efecto de la pandemia. Parte 3, proyecciones anuales a 2030 de unas 12 series en litros, con un modelo del temario, baseline y validación a 1, 3 y 5 años. Parte 4, qué movió las tendencias (Malibu, tequila). Parte 5, oportunidad y acciones para Bacardi, que toma el lugar del bloque D.
- **Lo ya hecho se conserva:** el pronóstico mensual de 2027 (B) es el detalle de 2027 y la base del código de las partes 2 y 3; las tiendas en riesgo (C) entran en la parte 5.
- **Reparto:** en `TAREAS.md` Diego queda con la Parte 1 (EDA). El bloque C sigue marcado como hecho.
- **Para el equipo:** hay un resumen del EDA en PDF de dos páginas que Diego manda por fuera del repo.

### 2026-12-12 (noche): ajustes al EDA (Diego)

**Cambio de fecha:** la entrega del reporte y del repo pasó a **domingo 13 de diciembre, 11:59 PM** (antes 10:00 AM; aviso de Diego). `TAREAS.md` ya lo refleja; las horas intermedias del calendario quedan por decidir.

**Qué cambió en `src/02_eda_html.py`** (no toca la limpieza ni las tablas de `data/`):
- Gráfica nueva: litros vendidos por año y categoría, debajo de la de dólares.
- Sección de proveedores corregida. El estado reescribió los nombres de proveedor en 2016 (y algunos después): la gráfica anterior partía a un mismo proveedor en dos y hacía parecer que Sazerac, Pernod Ricard o Brown-Forman "nacían" en 2016. Ahora se juntan por el inicio del nombre (lista `PROVEEDORES`), Bacardi siempre aparece y hay una segunda gráfica de participación de mercado. El texto de la sección se calcula con los datos.
- Sección de ron Bacardi: se añadieron volumen en litros y precio por litro (con el precio de todo el ron de referencia). Son seis paneles.
- Arreglos de formato: los títulos ya no se enciman con las leyendas y las gráficas en dos columnas ya no se salen de su tarjeta.

**Reporte nuevo: `reports/eda_exploracion.html`** (`src/06_eda_exploracion.py`). Sale solo de `data/iowa_mensual_marca.parquet` y `data/iowa_mensual_tienda_ron.parquet`, así que se regenera en cualquier máquina. Trae un explorador interactivo (serie, comparación, desglose por canal / formato / marca, dólares, litros o precio por litro), el ron por marca y por línea, el ranking de marcas, una tabla de qué tan pronosticable es cada serie (contra repetir el año anterior, validado en 2023–2025), Bacardi dentro del ron por canal × formato, el cambio anual partido en tiendas que siguen, nuevas y perdidas, condados y estacionalidad. Todos los textos se calculan de los datos. Se hizo porque Diego quiere ver los datos antes de decidir si se cambia la pregunta del proyecto.

**Hallazgo de la exploración (sección «Dentro del ron» del reporte nuevo):** el ron blanco es la línea que más cae (−42% en litros, 2012 → 2025) y Bacardi es 69% blanco, pero dentro del blanco Bacardi gana participación (43% → 51%). De los −186 mil L de Bacardi, 52% es que cayó todo el ron, 36% es que sus líneas cayeron más y 12% es participación perdida dentro de sus líneas (casi toda en saborizado, donde pasó de 31% a 17% mientras Malibu crecía). Desde 2019 ya no pierde participación dentro de sus líneas. Es una descomposición contable, no causal.

**Trampa nueva para §4:** `vendor_name` cambia de nombre en 2016 igual que las categorías. No agrupar por el nombre crudo para comparar proveedores entre años. El filtro `ILIKE '%BACARDI%'` sí abarca los dos nombres de Bacardi.

**Ojo con la definición:** la sección "Ron Bacardi" del EDA es todo el ron del proveedor Bacardi (marca Bacardi más Castillo y Havana Club); B y C usan solo la marca Bacardi, por eso sus totales son un poco menores.

**EDA viejo retirado:** `reports/eda_iowa.html` se quitó del repo por decisión de Diego (12 de diciembre, noche). El EDA del proyecto es `reports/eda_exploracion.html`. El script `src/02_eda_html.py` se conserva porque genera las tablas `data/mensual_*.parquet`; si alguien lo corre vuelve a escribir ese HTML, que ya no se sube. Lo que traía solo el EDA viejo (diccionario de variables con nulos, calidad de datos, top de productos, concentración de tiendas) queda en el historial de git y, en lo esencial, en `data/DICCIONARIO.md`. En `reports/historia_bacardi.html` el enlace al EDA viejo se cambió por el del nuevo, con el mismo cambio en `src/03_historia_bacardi.py` (única edición directa a un HTML, porque ese reporte no se puede regenerar sin el dato completo).

### 2026-12-12: bloque C terminado (Diego)

**Hecho**
- `src/c_riesgo/`: `panel.py` (C1), `modelos.py` (C2), `validacion.py` (C3), `riesgo.py` (C4) y `graficas.py`. Se corren en ese orden desde la raíz del repo. `validacion.py` tarda ~35 s y `riesgo.py` ~15 s. No correrlos al mismo tiempo: usan todos los núcleos.
- Panel: una fila por tienda y periodo nov–oct (el periodo se nombra por el año en que termina), de 2015 a 2026: 20,422 filas y 3,142 tiendas. Universo: tiendas con compra de Bacardi mayor a $0 en el periodo. El objetivo (cae más de 20% o deja de comprar en t+1) pasó de 36% de las tiendas en 2015 a 46% en 2025.
- Modelos: logística (baseline), Random Forest y `HistGradientBoostingClassifier`, con `random_state=42` y el preprocesamiento dentro de un `Pipeline`. Los hiperparámetros se eligen con el último periodo del entrenamiento como validación.
- Validación: para probar en T se entrena con los periodos anteriores a T. Se probó en 2023, 2024 y 2025.
- **Gana Gradient Boosting:** PR-AUC promedio 0.669 y AUC 0.688, contra 0.620 y 0.659 de la logística (al azar, el PR-AUC sería la prevalencia, 0.472). Le gana a la logística en los 3 cortes. Con Random Forest es un empate (PR-AUC 0.664).
- De las 100 tiendas con mayor probabilidad, 86% cayó de verdad; de las 300, 74%.
- **Lista final (nov 2025 – oct 2026): 1,946 tiendas y $4.83M de compra de Bacardi.** Venta en riesgo (probabilidad × venta): $1.51M (31%). **Pérdida esperada: $0.68M a $0.72M** (ver la primera advertencia).
- Lo que más explica el riesgo (importancia por permutación): los meses sin compra al cierre del periodo, el share de Bacardi en el ron de la tienda, el cambio del ron total de la tienda y la parte de la venta que cayó en mayo–octubre. Por canal, la conveniencia tiene el mayor % de venta en riesgo (48%), pero el mayor monto está en supermercados ($554K).
- Salidas: `data/tiendas_riesgo.parquet` (contrato C4), `reports/c_riesgo.html` y los `reports/c_*.csv` (validación, calibración, importancia, coeficientes, canal, top de tiendas, perfil y resumen de la lista).
- `tests/test_c_riesgo.py`: 8 pruebas. La principal reconstruye todo el flujo como si el dato terminara en octubre de 2025 y comprueba que la predicción de 2025 no cambia. Pasan.
- Revisión independiente (agente con contexto limpio): sin bloqueantes y sin fuga de información. Sus 4 observaciones importantes ya están atendidas y son las advertencias de abajo.

**Advertencias para el reporte y para D**
- **`venta_en_riesgo` no son dólares perdidos.** Es la venta de las tiendas que probablemente caen. En la validación fue 28% a 30% de la venta del periodo, pero los dólares que de verdad se perdieron en las tiendas que cayeron fueron 13.4% a 13.5%: una tienda que cae rara vez pierde toda su venta. Para el caso de negocio hay que usar la pérdida esperada ($0.68M a $0.72M), que es la venta en riesgo por la razón "dólares perdidos / venta en riesgo" de los 3 cortes (0.45 a 0.48). Supuesto: esa razón se mantiene. Si D aplica "recuperar una fracción" sobre los $1.51M, infla la palanca al doble.
- **El orden por `venta_en_riesgo` es casi el orden por tamaño.** De las 100 tiendas con más venta en riesgo, 78 están entre las 100 más grandes. En la validación ese top 100 tuvo 27% de los dólares perdidos, contra 24% de las 100 más grandes sin modelo, y solo 32% de esas tiendas cayó. El modelo sirve para ordenar por probabilidad; para encontrar dólares ayuda poco.
- **Las tiendas de mayor probabilidad son chicas** y casi todas ya habían dejado de comprar en los últimos meses del periodo.
- El modelo **subestima cuántas tiendas caen**: en la validación predijo 40% y cayó 47%. Aprende de años en que caían menos tiendas. Es la misma señal que en B: la caída se ha acelerado.
- Los coeficientes de la logística no se leen uno por uno: la venta y los litros de Bacardi son casi la misma variable (correlación de 0.99 en logaritmos) y sus coeficientes se compensan. Para "qué variables explican el riesgo" se usa la importancia por permutación. Ninguna de las dos es un efecto causal.
- La tabla por tienda no trae formato. El mix de formatos se resume con el precio por litro relativo, que no pesa en el modelo.
- El modelo se eligió con los mismos 3 cortes con los que se reportan las métricas, así que son algo optimistas.

**Entorno**
- `requirements.txt` ahora pide `statsmodels>=0.14,<0.15`. Con statsmodels 0.15.0 (lo que instala hoy `pip install -r requirements.txt` en un entorno nuevo), `src/b_pronostico/modelos.py` falla en `simulate(random_state=...)` y 2 pruebas de B no pasan. Con 0.14.6 pasan las 15 pruebas (B y C).
- **Los números de B cambian un poco según el entorno.** Al correr `validacion.py` y `pronostico.py` de B en un entorno nuevo (statsmodels 0.14.6, numpy 2.5.5, pandas 3.1.2), el modelo elegido es el mismo (SARIMA en log) y el MASE casi no se mueve (0.5716 contra 0.5719 en dólares), pero el titular sale **−7.25% en dólares y −8.15% en litros**, contra −7.39% y −8.16% de los archivos publicados. Antes de congelar hay que regenerar B en el entorno final y usar esos números en el reporte, o fijar las versiones exactas con las que se generaron (`pip freeze` de Miranda).
- Los números de C salen idénticos en dos entornos con scikit-learn 1.10.0 (pandas 3.0.5 y 3.1.2). Con otra versión de scikit-learn pueden variar un poco.

**Pendiente**
- La rama `rama_miranda` tiene un commit que no está en `main` (`24a0081`: Ridge con rezagos y conformal). Falta su pull request.
- D puede sustituir su supuesto por `data/pronostico_2027.parquet` y `data/tiendas_riesgo.parquet`.

### 2026-12-12 (2): bloque B con técnicas del curso

**Hecho**
- `modelos.py`: nuevo modelo `ridge_rezagos`. Usa calendario + rezago de 1 mes + rezago de 12 + media móvil de 12, dentro de un `Pipeline` (`StandardScaler` + `Ridge`). `alpha` se elige con `GridSearchCV` y `TimeSeriesSplit` (notebooks 04, 05 y 09; notas 4.8.1). Pronostica de forma recursiva. **Quedó segundo** en las dos variables (MASE 0.64 en dólares y 0.55 en litros): le gana a Holt-Winters, a la regresión y al ingenuo, pero no a SARIMA. El titular no cambia.
- La regresión ahora incluye `festivos`, como en la lista de modelos.
- `validacion.py` agrega MAE y R² (notebooks 01 y 07) y guarda las predicciones mes a mes en `reports/b_validacion_predicciones.csv`.
- `conformal.py` (nuevo): Split Conformal Prediction (notebook 18). Se calibra con los errores relativos fuera de muestra de 2023–2025. La cobertura, medida dejando un año fuera, sale cerca de la nominal: 80.6% en dólares y 83.3% en litros con el de 80%, y 97.2% en las dos con el de 95%. Salidas: `reports/b_conformal_cobertura.csv` y `reports/b_intervalos_conformales.csv` (no cambian el contrato de `pronostico_2027.parquet`).
- `reports/b_pronostico.html` agrega el análisis de residuos (2 de cada 3 meses el modelo sobreestimó) y las tablas conformales.
- Orden para correr: `serie.py` → `validacion.py` → `pronostico.py` → `conformal.py` → `graficas.py`. `pytest`: 8 pruebas, pasan.

### 2026-12-12: bloque B terminado (rama `rama_miranda`)

**Hecho**
- `src/b_pronostico/`: `serie.py` (B1), `modelos.py` (B2), `validacion.py` (B3), `pronostico.py` (B4) y `graficas.py`. Se corren en ese orden desde la raíz del repo. `validacion.py` tarda ~1 min y `pronostico.py` ~20 s.
- Octubre de 2026 está completo: $450.8K, contra $417.0K de octubre de 2025 ($21.5K contra $19.0K por día hábil).
- Modelos: ingenuo estacional, Holt-Winters (ETS amortiguado), SARIMA (órdenes por AIC solo con entrenamiento; exógenas: días hábiles y pandemia) y regresión OLS (tendencia, mes, días hábiles, pandemia). Cada uno en log y en niveles.
- **Validación 2023–2025 (MASE promedio): gana SARIMA en log**, con 0.57 en dólares y 0.47 en litros, contra 0.78 y 0.68 del ingenuo. Le gana al ingenuo en los 3 años, en las dos variables. Órdenes con toda la serie: (0,1,2)(1,1,1,12).
- **Titular: 2027 contra 2025, −7.4% en dólares** (IC 80%: −11.9% a −2.4%; IC 95%: −14.2% a −0.1%) y **−8.2% en litros** (IC 80%: −12.3% a −3.6%). 2027: $4.61M y 302 mil litros.
- Salidas: `data/pronostico_2027.parquet` (contrato B4, columnas `li_80, ls_80, li_95, ls_95`), `reports/b_pronostico_anual.csv`, `reports/b_validacion_resumen.csv`, `reports/b_validacion_detalle.csv` y `reports/b_pronostico.html`.
- `tests/test_b_pronostico.py`: 7 pruebas (serie, calendario, sin fuga temporal en los 4 modelos, contrato). Pasan.

**Advertencias para el reporte**
- En la validación, todos los modelos **sobreestimaron** el total anual (SARIMA en log: +4.0% en dólares y +3.8% en litros en promedio). La caída se ha acelerado, así que el −7.4% puede quedarse corto.
- El intervalo al 80% del total anual contuvo el valor real en 2 de 3 años en dólares y en 1 de 3 en litros: es más angosto de lo que debería. Los intervalos mensuales sí cubren bien: en dólares, 89% con el de 80% y 97% con el de 95%; en litros, 92% y 100%.

**Pendiente**
- Que el equipo confirme: toda la serie con indicadora de pandemia (ver `TAREAS.md`).
- Abrir el PR de `rama_miranda` a `main` (la rama ya está en GitHub, al día con la copia local).

### 2026-12-11 (tarde): material del curso en `clase/`

**Hecho**
- Se copió el repo del curso (zip `AE_ML_ITAM_fall26-main`) a `clase/`: los 19 notebooks, las tareas 1–14, los lineamientos del proyecto y las láminas de GBM. `notas_completas.pdf` se quedó fuera porque pesa 60 MB (límite: 20 MB).
- `clase/APUNTES_CLASE.md`: resumen de la teoría por tema, qué notebook sirve en cada bloque (B, C, D) y una lista de errores para revisar el código.
- Conclusiones para el código: la validación del curso es aleatoria (`KFold`), pero aquí debe ser temporal; árboles y KNN no extrapolan la tendencia; un intervalo conformal en la serie solo es aproximado (no hay intercambiabilidad); en C, usar PR-AUC, umbral por capacidad comercial y split por periodo.

**Siguiente paso:** usar los apuntes al arrancar B1/B2.

### 2026-12-11: sesión de Miranda (rama `rama_miranda`)

**Hecho**
- Repo clonado en `C:\Users\miran\Documents\iowa-liquor-sales`, en Windows y fuera de OneDrive.
- Entorno: Python 3.13.9 de **Anaconda** en `C:\Users\miran\anaconda3\python.exe`. Ese Python no está en el PATH: hay que usar *Anaconda Prompt* o la ruta completa. Donde el HANDOFF dice `python3`, aquí es `python`.
- `requirements.txt`: se añadieron `statsmodels`, `scikit-learn` y `pytest`. Todo está instalado (incluido `duckdb` 2.0.1).
- **Pruebas de cordura de la sección 2: pasan** (Bacardi 2025 = $4.98M y 329 mil litros; mercado = $424.8M; 178 meses).
- Agentes `programador` y `revisor` creados en `.claude/agents/`. **Solo son locales:** `.gitignore` excluye `.claude/`.
- Reglas nuevas: preguntar antes de actuar si algo es incierto (README) y revisar a los agentes que tarden demasiado (sección 5.2).
- Git: autor `Miranda`, rama `rama_miranda`. Un hook local `pre-push` bloquea los push a `main`. Sin coautoría de Claude en los commits (decisión de Miranda).
- Se leyó el PDF del profesor. **Entrega: domingo 13 de diciembre, 10:00 AM.** Los requisitos están resumidos en `TAREAS.md`.
- `TAREAS.md` creado como fuente de verdad: reparto (propuesta), calendario, alcance recortado, decisiones y pendientes.
- Se revisó la coherencia entre documentos. PLAN y HANDOFF ahora apuntan a `TAREAS.md`. Las ramas quedan por persona (`rama_<nombre>`), la validación de B prueba en 2023–2025 y las columnas de salida son las de HANDOFF §3. La lista de trampas queda solo en HANDOFF §4.

**Brecha:** el código de entrenamiento y evaluación (B y C) todavía no existe, y tampoco el reporte escrito.

**Pendiente / siguiente paso**
- ~~Push forzado de `rama_miranda`, para quitar la coautoría del commit que ya se había subido.~~ Hecho el 2026-12-12 con autorización de Miranda (`--force-with-lease`; GitHub quedó en `d0cfff1`).
- Abrir el PR de `rama_miranda` → `main`.
- Que el equipo confirme el reparto de `TAREAS.md`.
- Preguntado y sin respuesta: copiar a `AGENTS.md` las reglas de preguntar antes de actuar y de vigilar a los agentes.
- Siguiente: Miranda arranca el bloque B (B1: la serie mensual y el baseline).
