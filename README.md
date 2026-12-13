# Ron Bacardi en Iowa — proyecto de Aprendizaje Estadístico

Proyectar a 2029 la venta del ron Bacardi en Iowa y de lo que la rodea (el mercado, los licores principales, el ron, sus líneas, sus formatos y sus marcas), ubicar qué movió las tendencias y de ahí sacar qué puede hacer la marca. Usamos datos públicos (no de nuestros trabajos).

> **Limpieza del 12 de diciembre (Diego).** Se quitó del repo lo que era del plan anterior: el pronóstico mensual de 2027 (bloque B, `src/b_pronostico/`), las tiendas en riesgo (bloque C, `src/c_riesgo/`), los reportes del primer EDA (`historia_bacardi.html`, `vias_litros.html` y los scripts `02`, `03` y `04`) y tres tablas de `data/` que ningún script leía. Todo sigue en el historial de git: el último commit que lo tiene es `0bef2cb`.

## La propuesta

Usamos **Iowa Liquor Sales**, un dataset público del gobierno de Iowa. Iowa es el único mayorista de destilados de su estado y publica cada venta que le hace a cada tienda: fecha, tienda, condado, categoría, proveedor, producto, tamaño de botella, botellas, litros y dólares, de 2012 a 2026 (~35 millones de registros).

Tomamos una marca, el **ron Bacardi**. En el EDA descomponemos su venta en **tiendas que la venden × venta por tienda × precio por litro**, más su participación dentro del ron y de cada línea de ron. Después proyectamos a 2029 la marca y lo que la rodea, en dólares (los litros van como comparación). Las partes 4 (qué movió las tendencias) y 5 (acciones para Bacardi) del plan están sin hacer; ver [`TAREAS.md`](TAREAS.md).

Limitaciones que van en el reporte: son ventas del estado a tiendas (*sell-in*), no al consumidor; sin bares ni restaurantes; solo Iowa.

## Lo que encontramos hasta ahora

| | 2012 | 2025 |
|---|---|---|
| Mercado total de destilados en Iowa | $255M | $425M (+66%) |
| Ron como % del mercado | 14% | 8% |
| Venta del ron Bacardi | $7.4M | **$5.0M (−32%)** |
| Litros del ron Bacardi | 515 mil | **329 mil (−36%)** |
| Share de Bacardi dentro del ron | 20% | 15% |
| Tiendas que compran ron Bacardi | 1,196 | 1,885 (+58%) |
| Venta por tienda | ~$6,170 | ~$2,640 (−57%) |

- **El ron es una categoría estancada.** Pierde litros (−19% desde 2012, −21% desde 2021). El tequila casi duplicó su volumen y lo rebasó en dólares en 2022.
- **No es un problema de precio.** Los mismos productos de Bacardi subieron 6% contra 40% de inflación: en términos reales es 24% más barato y aun así pierde volumen. El tequila sí se premiumizó (su mix subió 42%).
- **No es distribución, es rotación.** Bacardi está en más tiendas que nunca, pero cada una le vende menos de la mitad.
- **Bacardi se encogió a su ron blanco.** El especiado es el 58% de los litros de ron y Bacardi tiene el 0.3% de ese segmento; Bacardi Spiced (2020) vendió 3 mil litros contra 901 mil de Captain Morgan. Malibu (sabores) subió de 8% a 12.5% del ron.
- **Formatos y canal:** los minis ya son 21% de las botellas del mercado y solo 4.7% de las de Bacardi. La conveniencia (Casey's, Kum & Go) creció 162% en litros y ahí Bacardi bajó de 17% a 11% del ron.
- **La línea de ron explica casi toda la caída** (hallazgo del EDA nuevo, `reports/eda_exploracion.html`). De los 186 mil litros que perdió Bacardi, 52% es que cayó todo el ron, 36% es que sus líneas cayeron más que el resto (el ron blanco perdió 42% y Bacardi es 69% blanco) y 12% es participación perdida dentro de sus líneas. Por eso se replanteó el plan.
- **Malibu le ganó litros a las demás marcas en las mismas tiendas** (parte 4, `reports/f_tendencias.html`). En las 912 tiendas que compraban ron en 2014 y en 2021, Malibu creció 70% en litros, Bacardi cayó 13% y el ron entero se quedó igual. Las tiendas nuevas compran ~4 veces menos ron que las de siempre, así que la venta por tienda baja para todas las marcas; lo que separa a Bacardi es que pierde litros en las tiendas de siempre (−42% de 2012 a 2025 en las que siguen).
- **Ninguna acción sola revierte la caída** (parte 5, `reports/d_negocio.html`). La parte 3 proyecta a Bacardi de $4.98 M (2025) a $4.65 M (2029). Recuperar la participación de 2019 en el ron saborizado es la acción que más vale: $150 mil en 2029 con 50% de efectividad (supuesto), seguida del 1.75 L ($112 mil), la conveniencia ($100 mil) y el especiado ($91 mil). Las acciones se traslapan y no se suman.
- **Bacardi USA como empresa** compensa con Patrón (1.26× el ron Bacardi), aunque Patrón también cae desde 2023.

Los reportes completos están en `reports/` (abrir en el navegador):

- `reports/eda_exploracion.html`: explorador interactivo de series (por familia, marca, canal y formato), el ron por marca, ranking de marcas, qué series se dejan pronosticar, tiendas y condados. Sale solo de `data/`, sin el dato completo.
- `reports/e_proyecciones.html`: proyecciones a 2029 de la venta en dólares del mercado, tequila, whisky y vodka (litros en un anexo), con su validación a 0–3 años y la comparación de los modelos del temario (parte 3).
- `reports/e_ron_proyecciones.html` y `reports/e_ron_informe.html`: proyecciones a 2029 del ron, sus líneas, sus formatos y Bacardi, Captain Morgan y Malibu, en dólares y en litros. El informe trae la validación, los modelos probados, las pruebas y la investigación externa (parte 3).
- `reports/f_tendencias.html`: qué movió las tendencias de Malibu y del tequila: año de quiebre (regresión por tramos con BIC), por dónde llegó el crecimiento (tiendas, venta por tienda, formatos, canales, marcas, volumen o precio) y fuentes externas cruzadas con el dato (parte 4).
- `reports/d_negocio.html`: cuánto vale en 2029 cada acción para Bacardi (especiado, saborizado, conveniencia, 1.75 L), con un comparable del dato, los supuestos marcados, el gasto máximo que se paga, la sensibilidad y la recomendación (parte 5).
- **`reports/reporte_final.html`: el reporte escrito para el profesor**, con las 15 secciones de los lineamientos, 10 figuras y 22 tablas numeradas. Lo genera `src/reporte/reporte.py` desde `data/` y las tablas de `reports/`, así que sus cifras coinciden con las del código. Para el PDF: abrirlo en el navegador e imprimir a PDF.

## Plan de trabajo

- **[`TAREAS.md`](TAREAS.md): la fuente de verdad del equipo.** Reparto, calendario, requisitos del profesor, alcance, decisiones y pendientes.
- `PLAN.md`: el plan vigente. Se replanteó el 12 de diciembre, después del EDA: proyecciones a 2029 (ya hechas, con el efecto de la pandemia dentro), qué movió las tendencias, y oportunidad y acciones para Bacardi. Falta que el equipo lo confirme.

### Para agentes de código: `HANDOFF.md`

Si vas a escribir código con agentes de IA (Claude Code u otros), **empieza por [`HANDOFF.md`](HANDOFF.md)**. Es la guía operativa para los agentes y dice:

- **Qué falta**, tarea por tarea, con los archivos que lee y produce cada una y cuándo está terminada. Las secciones de los bloques B y C describen trabajo que ya se quitó del repo.
- **Contrato de salida** de las proyecciones: `data/proyecciones_2029.parquet` y `data/proyecciones_2029_ron.parquet`, con las mismas columnas.
- **Pruebas de cordura** que hay que pasar antes de tocar código.
- **Trampas de los datos** que el código debe respetar: nada de interpolar, validación siempre temporal, usar `litros`, entre otras.
- **El esquema de trabajo:** Opus 5.5 orquesta y revisa, los agentes `programador` (Sonnet) escriben el código y un agente `revisor` (Opus) hace una revisión independiente. Trae las definiciones de los agentes y los prompts listos para pegar.

## Estructura

```
src/
  00_descargar.py          baja los zips anuales del Iowa Data Hub (~9 GB, ~30 min)
  01_convertir_parquet.py  zips -> un Parquet por año, sin duplicados
  05_exportar_dataset.py   -> dataset limpio consolidado + tablas mensuales en data/
  marcas_curadas.py        lista de marcas que usa 05 para la columna marca
  06_eda_exploracion.py    -> reports/eda_exploracion.html (solo necesita data/)
  e_proyecciones_ron/      parte 3 (ron, líneas, formatos, Bacardi/Captain Morgan/Malibu):
                           series.py -> validacion.py -> proyeccion.py -> otros_modelos.py -> graficas.py -> informe.py;
                           método en METODO.md (-> data/proyecciones_2029_ron.parquet, reports/e_ron_proyecciones.html, reports/e_ron_informe.html)
  e_proyecciones/          parte 3: series.py -> validacion.py -> proyeccion.py -> graficas.py
                           (-> data/proyecciones_2029.parquet, reports/e_proyecciones.html; ver su README.md)
  f_tendencias/            parte 4: tendencias.py -> informe.py (solo necesita data/; ~10 s)
                           (-> reports/f_*.csv, reports/f_tendencias.html)
  d_negocio/               parte 5: acciones.py -> informe.py (necesita data/ y, para la evidencia, reports/f_*.csv; ~5 s)
                           (-> reports/d_*.csv, reports/d_negocio.html)
  reporte/                 reporte escrito: reporte.py (después de las partes 3 a 5; ~10 s)
                           (-> reports/reporte_final.html)
data/
  DICCIONARIO.md                   qué es cada columna y qué limpieza se aplicó
  iowa_mensual_marca.parquet       mes × familia × segmento × marca × formato × canal
  iowa_mensual_tienda_ron.parquet  mes × tienda × marca de ron (para la parte de tiendas del EDA)
  proyecciones_2029.parquet        proyecciones del mercado, tequila, whisky y vodka
  proyecciones_2029_ron.parquet    proyecciones del ron, sus líneas, formatos y marcas
  cpi_fred.csv                     inflación de EE.UU. (FRED) para precios reales
reports/                           HTML generados
clase/                             material del curso (notebooks, tareas) y APUNTES_CLASE.md: teoría aplicada al proyecto
```

## Cómo arrancar

```bash
pip install -r requirements.txt
```

**Para modelar no hace falta descargar nada:** las tablas de `data/` ya traen todo agregado por mes.

```python
import pandas as pd
marca = pd.read_parquet("data/iowa_mensual_marca.parquet")
tiendas = pd.read_parquet("data/iowa_mensual_tienda_ron.parquet")
bacardi = marca[(marca.familia == "Ron") & (marca.marca == "Bacardi")].groupby("mes")[["venta_usd", "litros"]].sum()
```

**Para regenerar los reportes o trabajar a nivel factura** hace falta el dato completo, que no cabe en GitHub. Vive en `~/Datos/iowa_liquor_sales/parquet/` (un Parquet por año, ~730 MB). Dos opciones:

1. Pedir la carpeta `parquet/` por Drive y copiarla a `~/Datos/iowa_liquor_sales/parquet/`.
2. Bajarla desde cero: `python3 src/00_descargar.py` y luego `python3 src/01_convertir_parquet.py`.

Después, `05` corre en pocos minutos.

## Ojo con los datos

- **La limpieza aplicada** (duplicados, litros recalculados, precios, minis, categorías) está documentada en [`data/DICCIONARIO.md`](data/DICCIONARIO.md).
- **Las trampas que debe respetar el código** están en [`HANDOFF.md`](HANDOFF.md) §4. Ahí está la lista completa.

## Pendiente de decidir

Ver [`TAREAS.md`](TAREAS.md), en las secciones "Decisiones tomadas" y "Pendiente de decidir".

## Para no pisarnos

- **Si algo es incierto o confuso, pregunta antes de actuar.** Aplica a personas y a agentes de IA. Esto incluye datos raros, instrucciones ambiguas, documentos que se contradicen (por ejemplo `PLAN.md` contra `HANDOFF.md`) o una decisión que no está tomada. No hay que suponer ni elegir por tu cuenta.
- Una rama por persona (`git checkout -b rama_<tu-nombre>`), y se junta a `main` con un pull request. Nunca se trabaja directo en `main`.
- No subir datos pesados: el `.gitignore` ya excluye zips y CSV grandes.
- Si cambias la limpieza en `01` o `05`, avisa: cambia los números de todos los reportes.
