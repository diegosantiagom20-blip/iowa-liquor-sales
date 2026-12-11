"""Descarga los zips anuales de Iowa Liquor Sales (2012 a hoy) a ~/Datos/iowa_liquor_sales/raw/.

Son ~600 MB por año (~9 GB en total) y el servidor entrega ~0.5 MB/s por archivo,
así que se bajan en paralelo. Tarda ~30 min. Los años ya descargados y válidos se saltan;
el año en curso se vuelve a bajar siempre porque se actualiza.

Uso: python3 src/00_descargar.py [año ...]   (sin args = todos)
Después: python3 src/01_convertir_parquet.py
"""
import sys
import zipfile
import datetime as dt
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path.home() / "Datos" / "iowa_liquor_sales" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
URL = "https://idh-be.iowa.gov/api/v1/datasets/{id}/rows.csv"
HOY = dt.date.today().year
IDS = {anio: 1249 + (anio - 2012) for anio in range(2012, HOY + 1)}   # 2012 -> 1249 ... 2026 -> 1263


def valido(p: Path) -> bool:
    try:
        with zipfile.ZipFile(p) as z:
            return z.testzip() is None
    except (zipfile.BadZipFile, OSError):
        return False


def bajar(anio: int):
    out = RAW / f"iowa_{anio}.zip"
    if out.exists() and anio != HOY and valido(out):
        return f"{anio}: ya estaba"
    tmp = out.with_suffix(".zip.part")
    with urllib.request.urlopen(URL.format(id=IDS[anio]), timeout=3600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if not valido(tmp):
        tmp.unlink(missing_ok=True)
        return f"{anio}: ERROR, zip incompleto (vuelve a correr el script)"
    tmp.replace(out)
    return f"{anio}: {out.stat().st_size / 1e6:,.0f} MB"


if __name__ == "__main__":
    anios = [int(a) for a in sys.argv[1:]] or list(IDS)
    with ThreadPoolExecutor(max_workers=len(anios)) as ex:
        for msg in ex.map(bajar, anios):
            print(msg, flush=True)
