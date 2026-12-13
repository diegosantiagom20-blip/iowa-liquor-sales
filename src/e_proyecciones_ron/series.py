"""Parte 3 (ron). Series mensuales del ron: total, sus cuatro líneas, sus formatos y tres marcas.

Lee data/iowa_mensual_marca.parquet (solo familia == "Ron") y arma un panel largo con una
fila por serie y mes, en litros y en dólares, más las variables de calendario que usan los
modelos.

Grupos y series (13):
- ron:     Ron (todo el ron).
- linea:   Ron blanco, Ron especiado, Ron saborizado, Ron oro / añejo (columna segmento_ron).
- formato: Ron mini (≤100 ml), Ron 200–375 ml, Ron 750 ml, Ron 1 L, Ron 1.75 L o más.
- marca:   Bacardi, Captain Morgan, Malibu (columna marca).

Variables temporales por mes (las mismas para todas las series):
- tendencia: años desde enero de 2012 (0, 1/12, 2/12, ...);
- mes_del_anio: 1–12 (los modelos lo vuelven indicadoras);
- dias_habiles: lunes a viernes menos festivos federales entre semana (de calendario_base.py);
- pandemia: 1 de marzo de 2020 a diciembre de 2021;
- tendencia_post: años desde enero de 2022 (0 antes). Es el quiebre de tendencia después de la
  pandemia, igual que t_post en la parte de Ramsés (src/e_proyecciones); solo lo usa el
  escenario de tendencia reciente;
- registro_minis: 1 desde agosto de 2019. Solo la usa la serie de minis: antes los minis se
  registraban como paquetes (HANDOFF §4, trampa 3) y su serie cae de golpe de ~4,000 L en
  julio de 2019 a ~400 L en agosto. Es un cambio de registro, no venta real.

No se interpola: si a una serie le falta un mes, cargar_panel() falla.
Uso: python src/e_proyecciones_ron/series.py  (imprime los totales anuales)
"""
import sys
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]


def _calendario_base():
    """Carga calendario_base.py (días hábiles, festivos, pandemia) por su ruta, para que
    funcione igual desde los scripts y desde las pruebas."""
    ruta = Path(__file__).resolve().parent / "calendario_base.py"
    spec = importlib.util.spec_from_file_location("e_proyecciones_ron_calendario_base", ruta)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.calendario


calendario_b = _calendario_base()

RUTA_MARCA = RAIZ / "data" / "iowa_mensual_marca.parquet"
INICIO = pd.Timestamp("2012-01-01")
INICIO_REGISTRO_MINIS = pd.Timestamp("2019-08-01")
INICIO_QUIEBRE = pd.Timestamp("2022-01-01")  # el mismo quiebre que src/e_proyecciones
VARIABLES = ["litros", "venta_usd"]

LINEAS = {"Blanco": "Ron blanco", "Especiado": "Ron especiado",
          "Saborizado": "Ron saborizado", "Oro / añejo": "Ron oro / añejo"}
FORMATOS = {"Mini (≤100 ml)": "Ron mini (≤100 ml)", "200–375 ml": "Ron 200–375 ml",
            "750 ml": "Ron 750 ml", "1 L": "Ron 1 L", "1.75 L o más": "Ron 1.75 L o más"}
MARCAS = {"Bacardi": "Bacardi", "Captain Morgan": "Captain Morgan", "Malibu": "Malibu"}
SERIE_MINIS = "Ron mini (≤100 ml)"

# Orden fijo de las series y su grupo.
GRUPOS = {"ron": ["Ron"], "linea": list(LINEAS.values()),
          "formato": list(FORMATOS.values()), "marca": list(MARCAS.values())}
SERIES = [s for lista in GRUPOS.values() for s in lista]
GRUPO_DE = {s: g for g, lista in GRUPOS.items() for s in lista}


def calendario(meses) -> pd.DataFrame:
    """Variables temporales de una lista de meses (sirve también para meses futuros)."""
    meses = pd.DatetimeIndex(meses)
    cal = calendario_b(meses)
    cal["tendencia"] = (meses.year - INICIO.year) + (meses.month - 1) / 12
    cal["tendencia_post"] = np.maximum(0.0, cal["tendencia"] - (INICIO_QUIEBRE.year - INICIO.year))
    cal["registro_minis"] = (meses >= INICIO_REGISTRO_MINIS).astype(int)
    return cal


def cargar_panel() -> pd.DataFrame:
    """Panel ancho: índice = mes, columnas = (variable, serie). Sin huecos."""
    m = pd.read_parquet(RUTA_MARCA, columns=["mes", "familia", "segmento_ron", "marca",
                                             "formato", "litros", "venta_usd"])
    ron = m[m["familia"] == "Ron"].copy()
    ron["mes"] = pd.to_datetime(ron["mes"])
    partes = [ron.groupby("mes")[VARIABLES].sum().assign(serie="Ron")]
    for columna, nombres in [("segmento_ron", LINEAS), ("formato", FORMATOS), ("marca", MARCAS)]:
        sub = ron[ron[columna].isin(nombres)]
        tabla = sub.groupby(["mes", columna])[VARIABLES].sum().reset_index(columna)
        partes.append(tabla.assign(serie=tabla[columna].map(nombres)).drop(columns=columna))
    largo = pd.concat(partes).reset_index()
    ancho = largo.pivot(index="mes", columns="serie", values=VARIABLES)
    ancho = ancho.reindex(columns=pd.MultiIndex.from_product([VARIABLES, SERIES]))
    completo = pd.date_range(ancho.index.min(), ancho.index.max(), freq="MS")
    if len(completo) != len(ancho) or ancho.isna().any().any() or (ancho <= 0).any().any():
        raise ValueError("Hay meses faltantes o en cero en alguna serie (no se interpola).")
    ancho.index = pd.DatetimeIndex(ancho.index, freq="MS", name="mes")
    return ancho


def anual(panel: pd.DataFrame, variable: str = "litros") -> pd.DataFrame:
    """Totales por año calendario (2026 llega solo a octubre: no es año completo)."""
    return panel[variable].groupby(panel.index.year).sum()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
    panel = cargar_panel()
    pd.set_option("display.width", 250)
    print(f"Meses: {len(panel)} ({panel.index.min():%Y-%m} a {panel.index.max():%Y-%m}), "
          f"{len(SERIES)} series")
    print("\nLitros por año (miles; 2026 = ene–oct):")
    print((anual(panel) / 1e3).round(0).T.to_string())
    lineas = anual(panel)[GRUPOS["linea"]].sum(axis=1)
    print("\nLas cuatro líneas suman el ron:", np.allclose(lineas, anual(panel)["Ron"]))
