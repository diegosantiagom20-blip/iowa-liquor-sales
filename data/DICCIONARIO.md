# Dataset del proyecto — Iowa Liquor Sales

Fuente: Iowa Alcoholic Beverages Division vía Iowa Data Hub (idh-be.iowa.gov, datasets 1249–1263).
Cobertura: 2012-01-03 a 2026-10-30. Ventas del estado (único mayorista de destilados) a tiendas Clase E.
No es venta al consumidor final; no incluye bares/restaurantes ni cerveza/vino.

## Archivos

| Archivo | Nivel | Filas |
|---|---|---|
| `~/Datos/iowa_liquor_sales/iowa_liquor_sales_2012_2026_limpio.parquet` | línea de factura | 35,287,710 |
| `data/iowa_mensual_marca.parquet` | mes × familia × segmento × marca × formato × canal | 905,315 |
| `data/iowa_mensual_tienda_ron.parquet` | mes × tienda × grupo de marca (solo ron) | 851,480 |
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
