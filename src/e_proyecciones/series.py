"""Parte 3. Series mensuales a proyectar: mercado, tequila, whisky y vodka.

Lee data/iowa_mensual_marca.parquet y devuelve una tabla ancha indexada por mes
(ene 2012 – oct 2026), con una columna por serie, en la variable pedida
(venta_usd por omisión, que es la variable principal; litros como vista alternativa).

- mercado: todas las familias.
- tequila: familia "Tequila/Mezcal".
- whisky: familia "Whisky".
- vodka: familia "Vodka".

No interpola: si falta un mes, falla (HANDOFF §4.6).
Uso: python src/e_proyecciones/series.py  (imprime los totales anuales)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RUTA_MARCA = RAIZ / "data" / "iowa_mensual_marca.parquet"

# Nombre de la serie -> familias que la forman (None = todo el mercado)
SERIES = {
    "mercado": None,
    "tequila": ["Tequila/Mezcal"],
    "whisky": ["Whisky"],
    "vodka": ["Vodka"],
}
INICIO_PANDEMIA, FIN_PANDEMIA = "2020-03-01", "2021-12-01"  # igual que el bloque B
ULTIMO_ANIO_COMPLETO = 2025
# Variable principal: dólares (venta_usd). Litros queda como vista alternativa.
VARIABLES = ["venta_usd", "litros"]


def sufijo(variable: str) -> str:
    """Sufijo de los archivos de reports/ para cada variable (e_*_venta_usd.csv, e_*_litros.csv)."""
    return f"_{variable}"


def variables_de_argv(argv) -> list:
    """Variables pedidas en la línea de comandos; sin argumentos, las dos (dólares primero)."""
    pedidas = argv[1:] or VARIABLES
    for v in pedidas:
        if v not in VARIABLES:
            raise ValueError(f"Variable desconocida: {v} (usar {VARIABLES})")
    return pedidas


def cargar_series(variable: str = "venta_usd") -> pd.DataFrame:
    """Tabla mes × serie con la suma mensual de la variable."""
    marca = pd.read_parquet(RUTA_MARCA, columns=["mes", "familia", variable])
    marca["mes"] = pd.to_datetime(marca["mes"])
    columnas = {}
    for nombre, familias in SERIES.items():
        sub = marca if familias is None else marca[marca["familia"].isin(familias)]
        columnas[nombre] = sub.groupby("mes")[variable].sum()
    tabla = pd.DataFrame(columnas).sort_index()
    completo = pd.date_range(tabla.index.min(), tabla.index.max(), freq="MS")
    if len(completo) != len(tabla) or tabla.isna().any().any():
        raise ValueError("Faltan meses en las series (no se interpola).")
    tabla.index = pd.DatetimeIndex(tabla.index, freq="MS", name="mes")
    return tabla


def pandemia(meses: pd.DatetimeIndex) -> np.ndarray:
    """Indicadora de pandemia: marzo de 2020 a diciembre de 2021."""
    meses = pd.DatetimeIndex(meses)
    return ((meses >= INICIO_PANDEMIA) & (meses <= FIN_PANDEMIA)).astype(int)


def anual(tabla: pd.DataFrame) -> pd.DataFrame:
    """Totales por año (2026 queda incompleto: llega a octubre)."""
    return tabla.groupby(tabla.index.year).sum()


if __name__ == "__main__":
    for var in VARIABLES:
        t = cargar_series(var)
        print(f"\n{var}: {len(t)} meses ({t.index.min():%Y-%m} a {t.index.max():%Y-%m})")
        print((anual(t) / 1e3).round(0).to_string())
