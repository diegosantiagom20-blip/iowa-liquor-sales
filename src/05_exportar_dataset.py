"""Exporta el dataset limpio del proyecto.

1) ~/Datos/iowa_liquor_sales/iowa_liquor_sales_2012_2026_limpio.parquet  (nivel línea de factura, todas las columnas + derivadas)
2) data/iowa_mensual_marca.parquet            mes × familia × segmento × marca × formato × canal
3) data/iowa_mensual_tienda_ron.parquet   mes × tienda × grupo de marca de ron (para modelar "cuentas")
4) data/DICCIONARIO.md                    qué es cada columna

Uso: python3 src/05_exportar_dataset.py
"""
import importlib.util
from pathlib import Path
import duckdb
import pandas as pd

PROY = Path(__file__).resolve().parents[1]
BASE = Path.home() / "Datos" / "iowa_liquor_sales"
PQ = BASE / "parquet"
OUT_FULL = BASE / "iowa_liquor_sales_2012_2026_limpio.parquet"
DATA = PROY / "data"

# lista curada de marcas: se toma de 03_historia_bacardi.py sin ejecutarlo
src = (PROY / "src" / "03_historia_bacardi.py").read_text()
ns = {}
exec(src[src.index("MARCAS = ["):src.index("PORTAFOLIO_BACARDI")], ns)
MARCAS = ns["MARCAS"]

con = duckdb.connect()
descs = con.execute(f"""SELECT DISTINCT regexp_replace(upper(im_desc), '[^A-Z0-9 &]', '', 'g') d
  FROM read_parquet('{PQ}/iowa_*.parquet')""").df()

def marca(d):
    d = d or ""
    for m in MARCAS:
        if d.startswith(m):
            return m.strip().title()
    return d.split()[0].title() if d.split() else "Sin descripción"

descs["marca"] = descs.d.map(marca)
con.register("marcas", descs)

con.execute(f"""
CREATE TABLE t AS
SELECT x.*,
  CAST(date_trunc('month', ordered_on) AS DATE) AS mes,
  year(ordered_on) AS anio,
  coalesce(nullif(county_name, ''), first_value(nullif(county_name, '') IGNORE NULLS) OVER (PARTITION BY store_no ORDER BY ordered_on DESC)) AS condado,
  CASE
    WHEN category_name ILIKE '%COCKTAIL%' OR category_name ILIKE '%RTD%' THEN 'RTD / cocteles'
    WHEN category_name ILIKE '%RUM%' THEN 'Ron'
    WHEN category_name ILIKE '%TEQUILA%' OR category_name ILIKE '%MEZCAL%' THEN 'Tequila/Mezcal'
    WHEN category_name ILIKE '%VODKA%' THEN 'Vodka'
    WHEN regexp_matches(upper(category_name), 'WHISK|BOURBON|SCOTCH|RYE|TENNESSEE') THEN 'Whisky'
    WHEN regexp_matches(upper(category_name), '\\bGINS?\\b') THEN 'Gin'
    WHEN regexp_matches(upper(category_name), 'BRAND|COGNAC|ARMAGNAC') THEN 'Brandy/Cognac'
    WHEN regexp_matches(upper(category_name), 'SCHNAPP|LIQUEUR|CORDIAL|CREME|AMARETTO|TRIPLE SEC|ANISETTE') THEN 'Licores'
    ELSE 'Otros' END AS familia,
  m.marca,
  CASE WHEN NOT category_name ILIKE '%RUM%' THEN NULL
    WHEN category_name ILIKE '%SPICED%' OR m.d LIKE '%SPICED%' OR m.d LIKE '%OAKHEART%' THEN 'Especiado'
    WHEN category_name ILIKE '%FLAVORED%' OR regexp_matches(m.d, 'COCONUT|LIMON|LIME|MANGO|PINEAPPLE|CHERRY|BERRY|RAZZ|PEACH|BANANA|GRAPE|ORANGE|TANGERINE') THEN 'Saborizado'
    WHEN regexp_matches(m.d, 'GOLD|ORO|DARK|BLACK|ANEJO|AGED|RESERVA|\\b8\\b|\\b12\\b|ESTATE|GRAN') OR category_name ILIKE '%AGED%' OR category_name ILIKE '%GOLD%' THEN 'Oro / añejo'
    ELSE 'Blanco' END AS segmento_ron,
  CASE WHEN bottle_volume_ml <= 100 OR upper(im_desc) LIKE '%MINI%' THEN 'Mini (≤100 ml)' WHEN bottle_volume_ml <= 375 THEN '200–375 ml'
       WHEN bottle_volume_ml <= 750 THEN '750 ml' WHEN bottle_volume_ml <= 1000 THEN '1 L' ELSE '1.75 L o más' END AS formato,
  CASE
    WHEN upper(store_name) LIKE '%COSTCO%' OR upper(store_name) LIKE '%SAM''S CLUB%' THEN 'Club de precios'
    WHEN regexp_matches(upper(store_name), 'WALGREEN|CVS|DRUG|OSCO') THEN 'Farmacia'
    WHEN regexp_matches(upper(store_name), 'CASEY|KUM & GO|QUIK|KWIK|MAVERIK|YESWAY|BUCKY|CIRCLE K|SPEEDWAY|PILOT|LOVE''S|SINCLAIR|SHELL|\\bBP\\b|PHILLIPS 66|CONVENIENCE|SMOKIN|DOLLAR|GAS|FUEL|PETRO|EXPRESS|XPRESS|\\bSTOP\\b|C-STORE|7-ELEVEN|MART\\b|PANTRY') AND upper(store_name) NOT LIKE '%WAL%MART%' THEN 'Conveniencia / gasolinera'
    WHEN regexp_matches(upper(store_name), 'LIQUOR|WINE|SPIRIT|BOTTLE|BEER|CELLAR|TOBACCO|SMOKE|VAPE|CIGAR|BREW|DISTILL|BEVERAGE|CENTRAL CITY|ANOTHER ROUND') THEN 'Licorería'
    WHEN regexp_matches(upper(store_name), 'HY-VEE|HYVEE|FAREWAY|WAL-?MART|TARGET|ALDI|CUB FOODS|FOOD|GROCER|MARKET|SUPER|PRICE CHOPPER|SAVE|MEAT') THEN 'Supermercado'
    ELSE 'Otro' END AS canal,
  sales_dollars / nullif(litros_calc, 0) AS usd_por_litro
FROM read_parquet('{PQ}/iowa_*.parquet') x
LEFT JOIN marcas m ON m.d = regexp_replace(upper(x.im_desc), '[^A-Z0-9 &]', '', 'g')
WHERE ordered_on IS NOT NULL
""")
con.execute(f"COPY t TO '{OUT_FULL}' (FORMAT parquet, COMPRESSION zstd)")

con.execute(f"""COPY (
  SELECT mes, familia, coalesce(segmento_ron, '') segmento_ron, marca, any_value(vendor_name) proveedor, formato, canal,
    round(sum(sales_dollars), 2) venta_usd, round(sum(litros_calc), 3) litros, sum(sales_bottles) botellas,
    count(DISTINCT store_no) tiendas_activas
  FROM t GROUP BY mes, familia, segmento_ron, marca, formato, canal ORDER BY mes, familia, marca
) TO '{DATA}/iowa_mensual_marca.parquet' (FORMAT parquet, COMPRESSION zstd)""")

con.execute(f"""COPY (
  SELECT mes, store_no tienda, any_value(store_name) nombre_tienda, any_value(canal) canal, any_value(condado) condado,
    CASE WHEN marca='Bacardi' THEN 'Bacardi' WHEN marca='Captain Morgan' THEN 'Captain Morgan' WHEN marca='Malibu' THEN 'Malibu'
         WHEN marca='Admiral Nelson' THEN 'Admiral Nelson' ELSE 'Otras' END grupo_marca,
    round(sum(sales_dollars), 2) venta_usd, round(sum(litros_calc), 3) litros, sum(sales_bottles) botellas
  FROM t WHERE familia='Ron' GROUP BY ALL ORDER BY mes, tienda
) TO '{DATA}/iowa_mensual_tienda_ron.parquet' (FORMAT parquet, COMPRESSION zstd)""")

n_full = con.execute("SELECT count(*) FROM t").fetchone()[0]
n_m = con.execute(f"SELECT count(*) FROM '{DATA}/iowa_mensual_marca.parquet'").fetchone()[0]
n_t = con.execute(f"SELECT count(*) FROM '{DATA}/iowa_mensual_tienda_ron.parquet'").fetchone()[0]
desde, hasta = con.execute("SELECT min(ordered_on), max(ordered_on) FROM t").fetchone()

(DATA / "DICCIONARIO.md").write_text(f"""# Dataset del proyecto — Iowa Liquor Sales

Fuente: Iowa Alcoholic Beverages Division vía Iowa Data Hub (idh-be.iowa.gov, datasets 1249–1263).
Cobertura: {desde} a {hasta}. Ventas del estado (único mayorista de destilados) a tiendas Clase E.
No es venta al consumidor final; no incluye bares/restaurantes ni cerveza/vino.

## Archivos

| Archivo | Nivel | Filas |
|---|---|---|
| `~/Datos/iowa_liquor_sales/iowa_liquor_sales_2012_2026_limpio.parquet` | línea de factura | {n_full:,} |
| `data/iowa_mensual_marca.parquet` | mes × familia × segmento × marca × formato × canal | {n_m:,} |
| `data/iowa_mensual_tienda_ron.parquet` | mes × tienda × grupo de marca (solo ron) | {n_t:,} |
| `data/cpi_fred.csv` | CPI mensual de EE.UU. (FRED, CPIAUCSL) para pasar a precios reales | — |

## Limpieza aplicada

- Se eliminaron filas duplicadas exactas del export (2021 y 2025 traían ~15–18% repetidas).
- `litros_calc` = botellas × ml / 1000 (la columna `sales_liters` original viene redondeada).
- `state_bottle_cost` y `state_bottle_retail` vienen vacías en el export 2012 – mediados de 2025: usar `usd_por_litro`.
- `condado` se completa con el último condado conocido de la tienda cuando falta.
- Hasta 2019 los minis se registraban como paquetes (500–600 ml o dispensadores): los **litros** son comparables, las **botellas mini** solo desde 2020.

## Columnas originales (archivo de línea de factura)

| Columna | Descripción |
|---|---|
| invoice_id | ID de factura (varias líneas por factura) |
| ordered_on | Fecha del pedido de la tienda al estado |
| store_no, store_name, store_address, store_city, store_zip_code | Tienda (la "cuenta") |
| county_fips_code, county_name | Condado (99 en Iowa) |
| category_code, category_name | Categoría fina (cambió de esquema en 2016) |
| vendor_number, vendor_name | Proveedor (Diageo, Bacardi USA…) |
| item_no, im_desc | Producto (SKU) y descripción |
| pack | Botellas por caja |
| bottle_volume_ml | Tamaño de botella |
| state_bottle_cost, state_bottle_retail | Costo / precio por botella (mayormente vacíos, ver arriba) |
| sales_bottles, sales_dollars, sales_liters, sales_gallons | Cantidades vendidas |

## Columnas derivadas

| Columna | Descripción |
|---|---|
| litros_calc | Litros recalculados |
| mes, anio | Fecha truncada a mes / año |
| condado | Condado completado |
| familia | Ron, Tequila/Mezcal, Vodka, Whisky, Gin, Brandy/Cognac, Licores, RTD / cocteles, Otros |
| marca | Marca (lista curada por prefijo de la descripción; si no, primera palabra) |
| segmento_ron | Solo ron: Especiado, Saborizado, Blanco, Oro / añejo |
| formato | Mini (≤100 ml), 200–375 ml, 750 ml, 1 L, 1.75 L o más |
| canal | Supermercado, Licorería, Conveniencia / gasolinera, Club de precios, Farmacia, Otro (por nombre de tienda) |
| usd_por_litro | sales_dollars / litros_calc |

## Tablas mensuales

`iowa_mensual_marca.parquet`: venta_usd, litros, botellas, tiendas_activas (tiendas distintas en esa celda; no se suman entre celdas).
`iowa_mensual_tienda_ron.parquet`: venta_usd, litros, botellas por tienda y grupo de marca de ron (Bacardi, Captain Morgan, Malibu, Admiral Nelson, Otras).
""", encoding="utf-8")

for p_ in [OUT_FULL, DATA / "iowa_mensual_marca.parquet", DATA / "iowa_mensual_tienda_ron.parquet"]:
    print(f"{p_}: {p_.stat().st_size/1e6:,.0f} MB")
print(n_full, n_m, n_t)
