"""Pruebas del bloque B: serie, ausencia de fuga temporal y contrato de salida."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "b_pronostico"))

from modelos import pronosticar  # noqa: E402
from serie import calendario, cargar_serie  # noqa: E402


@pytest.fixture(scope="module")
def serie():
    return cargar_serie()


def test_serie_completa_y_cordura(serie):
    assert len(serie) == 178  # ene 2012 – oct 2026, sin huecos
    assert serie[["venta_usd", "litros"]].notna().all().all()
    anio_2025 = serie[serie.index.year == 2025]
    assert round(anio_2025["venta_usd"].sum() / 1e6, 2) == 4.98
    assert round(anio_2025["litros"].sum() / 1e3) == 329


def test_calendario():
    cal = calendario(pd.date_range("2026-07-01", "2026-10-01", freq="MS"))
    assert cal.loc["2026-07-01", "festivos"] == 1  # 4 de julio (se observa el viernes 3)
    assert cal.loc["2026-10-01", "dias_habiles"] == 21
    assert cal["pandemia"].sum() == 0


@pytest.mark.parametrize("modelo", ["ingenuo", "holt_winters", "regresion", "sarima", "ridge_rezagos"])
def test_sin_fuga_temporal(serie, modelo):
    """El pronóstico de 2023 no cambia si se alteran los datos de 2023 en adelante."""
    entrenamiento = serie[serie.index.year < 2023]
    prueba = serie[serie.index.year == 2023]
    alterada = serie.copy()
    alterada.loc[alterada.index.year >= 2023, "venta_usd"] *= 10
    orden = ((0, 1, 1), (0, 1, 1, 12))
    punto, _, _ = pronosticar(modelo, entrenamiento["venta_usd"], entrenamiento, prueba,
                              "log", orden_sarima=orden)
    ent_alt = alterada[alterada.index.year < 2023]
    punto_alt, _, _ = pronosticar(modelo, ent_alt["venta_usd"], ent_alt, prueba, "log",
                                  orden_sarima=orden)
    assert np.allclose(punto, punto_alt)


def test_contrato_pronostico():
    ruta = RAIZ / "data" / "pronostico_2027.parquet"
    if not ruta.exists():
        pytest.skip("Primero corre src/b_pronostico/pronostico.py")
    p = pd.read_parquet(ruta)
    assert list(p.columns) == ["mes", "variable", "modelo", "esperado",
                               "li_80", "ls_80", "li_95", "ls_95"]
    assert set(p["variable"]) == {"venta_usd", "litros"}
    for _, grupo in p.groupby("variable"):
        meses = pd.DatetimeIndex(grupo["mes"])
        assert meses.min() == pd.Timestamp("2026-11-01")
        assert meses.max() == pd.Timestamp("2027-12-01")
        assert len(meses) == 14
    assert (p["li_95"] <= p["li_80"]).all() and (p["li_80"] <= p["esperado"]).all()
    assert (p["esperado"] <= p["ls_80"]).all() and (p["ls_80"] <= p["ls_95"]).all()
