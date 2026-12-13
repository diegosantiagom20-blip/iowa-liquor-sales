"""Pruebas de la parte 4 (src/f_tendencias): quiebres, identidades de las descomposiciones y años completos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "f_tendencias"))

from tendencias import (PARAMS_POR_QUIEBRE, SERIES, anual, calibrar, candidatos, cargar,  # noqa: E402
                        contribuciones, descomponer, filtro, precio_dentro_y_mezcla, quiebres,
                        tiendas_continuas, tramos)


@pytest.fixture(scope="module")
def datos():
    return cargar()


def test_solo_anios_completos(datos):
    m, t, cpi, anios = datos
    assert anios[0] == 2012 and anios[-1] == 2025   # 2026 llega a octubre: no entra
    assert anios == list(range(anios[0], anios[-1] + 1))


def test_quiebres_recupera_quiebre_conocido():
    """Una serie que cambia de pendiente en 2014 y 2020, con poco ruido: el BIC debe encontrar esos años."""
    anios = np.arange(2012, 2026)
    pend = np.where(anios <= 2014, -0.03, np.where(anios <= 2020, 0.08, -0.05))
    y = np.concatenate([[0.0], np.cumsum(pend[1:])]) + np.random.default_rng(42).normal(0, 0.003, len(anios))
    mejor, sin, _ = quiebres(anios, y)
    assert mejor["quiebres"] == (2014, 2020)
    assert mejor["bic"] < sin["bic"]


def test_sin_quiebre_en_una_recta():
    anios = np.arange(2012, 2026)
    y = 0.02 * (anios - 2012) + np.random.default_rng(42).normal(0, 0.01, len(anios))
    mejor, _, _ = quiebres(anios, y)
    assert mejor["quiebres"] == ()


def test_calibracion_pocos_quiebres_falsos():
    """Con la penalización elegida hay menos quiebres falsos que con la usual y se conserva el acierto."""
    c = calibrar(n_sim=60, ruidos=(0.03,), penalizaciones=(2, PARAMS_POR_QUIEBRE)).set_index("params_por_quiebre")
    assert c.loc[PARAMS_POR_QUIEBRE, "falsos_pct"] < c.loc[2, "falsos_pct"]
    assert c.loc[PARAMS_POR_QUIEBRE, "cerca_pct"] >= 85


def test_tramos_tienen_al_menos_tres_anios():
    anios = np.arange(2012, 2026)
    for c in candidatos(anios):
        for d0, d1 in tramos(anios, c):
            assert d1 - d0 + 1 >= 3


@pytest.mark.parametrize("serie", list(SERIES))
def test_descomposicion_suma_exacto(datos, serie):
    """Los logaritmos de los factores suman exacto: venta = litros × precio; precio = dentro × mezcla;
    litros = tiendas de ron × cobertura × litros por tienda."""
    m, t, cpi, anios = datos
    a = anual(m, t, cpi, serie, anios)
    d = descomponer(filtro(m, serie), a, serie, 2014, 2021).set_index("factor")["puntos_log"]
    assert d["venta_usd"] == pytest.approx(d["litros"] + d["usd_por_litro"])
    assert d["usd_por_litro"] == pytest.approx(d["precio_dentro"] + d["precio_mezcla"])
    if "tiendas_ron" in d:
        assert d["litros"] == pytest.approx(d["tiendas_ron"] + d["cobertura"] + d["litros_por_tienda"])


def test_precio_sin_cambio_de_mezcla():
    """Si la mezcla no cambia, todo el cambio de precio es 'dentro' y la mezcla vale 1."""
    df = pd.DataFrame({"anio": [2020, 2020, 2021, 2021], "marca": ["a", "b", "a", "b"],
                       "litros": [10.0, 30.0, 20.0, 60.0], "venta_usd": [100.0, 600.0, 220.0, 1320.0]})
    dentro, mezcla = precio_dentro_y_mezcla(df, "marca", 2020, 2021)
    assert dentro == pytest.approx(1.1)
    assert mezcla == pytest.approx(1.0)


def test_contribuciones_suman_el_total(datos):
    m, t, cpi, anios = datos
    df = filtro(m, "Tequila")
    for dim in ["marca", "formato", "canal"]:
        c = contribuciones(df, dim, 2019, 2021)
        for v, g in c.groupby("variable"):
            total = df.loc[df["anio"] == 2021, v].sum() - df.loc[df["anio"] == 2019, v].sum()
            assert g["delta"].sum() == pytest.approx(total)
            assert g["parte_pct"].sum() == pytest.approx(100)


@pytest.mark.parametrize("serie", ["Malibu", "Bacardi", "Ron"])
def test_tiendas_continuas_suman_el_total(datos, serie):
    m, t, cpi, anios = datos
    r = tiendas_continuas(t, serie, 2014, 2021)
    cambio = r["litros_fin"] - r["litros_inicio"]
    assert cambio == pytest.approx(r["continuas_fin"] - r["continuas_inicio"] + r["aporte_nuevas"] - r["perdida_salen"])
    # la tabla por tienda cuadra con la tabla por marca
    a = filtro(m, serie).groupby("anio")["litros"].sum()
    assert r["litros_fin"] == pytest.approx(a[2021], rel=1e-6)
