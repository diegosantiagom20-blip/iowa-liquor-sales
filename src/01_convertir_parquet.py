"""Convierte los zips anuales de Iowa Liquor Sales a Parquet (uno por año).

Raw (zips) y Parquet viven fuera de iCloud: ~/Datos/iowa_liquor_sales/
Uso: python3 src/01_convertir_parquet.py [año ...]   (sin args = todos los zips)
"""
import sys, zipfile, tempfile, shutil
from pathlib import Path
import duckdb

BASE = Path.home() / "Datos" / "iowa_liquor_sales"
RAW, PQ = BASE / "raw", BASE / "parquet"
PQ.mkdir(parents=True, exist_ok=True)

TIPOS = {
    "invoice_id": "VARCHAR", "ordered_on": "DATE", "store_no": "VARCHAR",
    "store_name": "VARCHAR", "store_address": "VARCHAR", "store_city": "VARCHAR",
    "store_zip_code": "VARCHAR", "county_fips_code": "VARCHAR", "county_name": "VARCHAR",
    "category_code": "VARCHAR", "category_name": "VARCHAR", "vendor_number": "VARCHAR",
    "vendor_name": "VARCHAR", "item_no": "VARCHAR", "im_desc": "VARCHAR",
    "pack": "INTEGER", "bottle_volume_ml": "DOUBLE", "state_bottle_cost": "DOUBLE",
    "state_bottle_retail": "DOUBLE", "sales_bottles": "DOUBLE", "sales_dollars": "DOUBLE",
    "sales_liters": "DOUBLE", "sales_gallons": "DOUBLE",
}


def convertir(zpath: Path):
    anio = zpath.stem.split("_")[-1]
    out = PQ / f"iowa_{anio}.parquet"
    if out.exists() and out.stat().st_mtime > zpath.stat().st_mtime:
        print(f"{anio}: ya convertido")
        return
    tmp = Path(tempfile.mkdtemp(dir=BASE))
    try:
        zipfile.ZipFile(zpath).extractall(tmp)
        con = duckdb.connect()
        casts = ",\n                     ".join(
            f"TRY_CAST({k} AS {v}) AS {k}" if v != "VARCHAR" else k for k, v in TIPOS.items())
        con.execute(f"""
            COPY (
              -- DISTINCT: el export de 2021 y 2025 trae filas duplicadas exactas (~15-18%)
              SELECT DISTINCT {casts},
                     -- litros recalculados: sales_liters viene redondeado en algunos registros
                     TRY_CAST(sales_bottles AS DOUBLE) * TRY_CAST(bottle_volume_ml AS DOUBLE) / 1000.0 AS litros_calc
              FROM read_csv('{tmp}/**/*.csv', header=true, all_varchar=true, union_by_name=true)
            ) TO '{out}' (FORMAT parquet, COMPRESSION zstd)
        """)
        n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
        print(f"{anio}: {n:,} filas -> {out.name} ({out.stat().st_size/1e6:.0f} MB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    anios = sys.argv[1:]
    zips = sorted(RAW.glob("iowa_*.zip"))
    for z in zips:
        if not anios or z.stem.split("_")[-1] in anios:
            convertir(z)
