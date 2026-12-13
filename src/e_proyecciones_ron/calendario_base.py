"""Calendario mensual que usan los modelos de la parte del ron.

Para una lista de meses (también futuros) devuelve:
- mes_del_anio: 1–12;
- dias_habiles: lunes a viernes, menos festivos federales de EE.UU. que caen entre semana
  (supuesto: el mayorista de Iowa surte en días hábiles);
- festivos: número de festivos federales entre semana en el mes;
- pandemia: 1 de marzo de 2020 a diciembre de 2021.

Esta función estaba en el pronóstico mensual de 2027 (bloque B), que se quitó del repo el
12 de diciembre de 2026. Se copió aquí sin cambios porque series.py la usa.
"""
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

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
