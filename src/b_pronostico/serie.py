"""B1. Serie mensual del ron Bacardi (dólares y litros) con variables de calendario.

Lee data/iowa_mensual_marca.parquet y devuelve un DataFrame indexado por mes con:
- venta_usd, litros: suma mensual de familia == "Ron" y marca == "Bacardi";
- mes_del_anio: 1–12;
- dias_habiles: lunes a viernes, menos festivos federales de EE.UU. que caen entre semana
  (supuesto: el mayorista de Iowa surte en días hábiles, ver HANDOFF B1);
- festivos: número de festivos federales entre semana en el mes;
- pandemia: 1 de marzo de 2020 a diciembre de 2021.

Uso: python src/b_pronostico/serie.py  (imprime un resumen y la revisión de octubre de 2026)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

RAIZ = Path(__file__).resolve().parents[2]
RUTA_MARCA = RAIZ / "data" / "iowa_mensual_marca.parquet"
VARIABLES = ["venta_usd", "litros"]
INICIO_PANDEMIA, FIN_PANDEMIA = "2020-03-01", "2021-12-01"


def calendario(meses: pd.DatetimeIndex) -> pd.DataFrame:
    """Variables de calendario para una lista de meses (sirve también para meses futuros)."""
    meses = pd.DatetimeIndex(meses)
    inicio, fin = meses.min(), meses.max() + pd.offsets.MonthEnd(0)
    festivos = USFederalHolidayCalendar().holidays(start=inicio, end=fin)
    festivos = festivos[festivos.dayofweek < 5]
    dias = pd.date_range(inicio, fin, freq="D")
    habiles = pd.Series((dias.dayofweek < 5) & ~dias.isin(festivos), index=dias)
    habiles_mes = habiles.groupby(dias.to_period("M")).sum()
    festivos_mes = pd.Series(1, index=festivos).groupby(festivos.to_period("M")).sum()
    periodos = meses.to_period("M")
    return pd.DataFrame(
        {
            "mes_del_anio": meses.month,
            "dias_habiles": habiles_mes.reindex(periodos).to_numpy(),
            "festivos": festivos_mes.reindex(periodos, fill_value=0).to_numpy(),
            "pandemia": ((meses >= INICIO_PANDEMIA) & (meses <= FIN_PANDEMIA)).astype(int),
        },
        index=meses,
    )


def cargar_serie() -> pd.DataFrame:
    """Serie mensual de Bacardi con calendario. No interpola: si faltara un mes, falla."""
    marca = pd.read_parquet(
        RUTA_MARCA, columns=["mes", "familia", "marca", "venta_usd", "litros"]
    )
    bacardi = marca[(marca["familia"] == "Ron") & (marca["marca"] == "Bacardi")]
    serie = bacardi.groupby(pd.to_datetime(bacardi["mes"]))[VARIABLES].sum().sort_index()
    serie.index.name = "mes"
    completo = pd.date_range(serie.index.min(), serie.index.max(), freq="MS")
    if len(completo) != len(serie):
        faltan = completo.difference(serie.index)
        raise ValueError(f"Faltan meses en la serie (no se interpola): {list(faltan)}")
    serie.index = pd.DatetimeIndex(serie.index, freq="MS")
    return serie.join(calendario(serie.index))


def revisar_ultimo_mes(serie: pd.DataFrame) -> pd.DataFrame:
    """Compara el último mes contra el mismo mes del año anterior, por día hábil."""
    ultimo = serie.index.max()
    previo = ultimo - pd.DateOffset(years=1)
    tabla = serie.loc[[previo, ultimo], VARIABLES + ["dias_habiles"]].copy()
    for var in VARIABLES:
        tabla[f"{var}_por_dia"] = tabla[var] / tabla["dias_habiles"]
    return tabla


if __name__ == "__main__":
    serie = cargar_serie()
    print(f"Meses: {len(serie)} ({serie.index.min():%Y-%m} a {serie.index.max():%Y-%m})")
    print("\nTotales anuales:")
    anual = serie[VARIABLES].groupby(serie.index.year).sum()
    anual["meses"] = serie.groupby(serie.index.year).size()
    print(anual.round(0).to_string())
    print("\nRevisión del último mes contra el mismo mes de un año antes:")
    print(revisar_ultimo_mes(serie).round(1).to_string())
    ene_oct = serie[serie.index.month <= 10][VARIABLES].groupby(
        serie[serie.index.month <= 10].index.year
    ).sum()
    print("\nEnero–octubre, cambio % anual:")
    print((ene_oct.pct_change() * 100).round(1).tail(5).to_string())
