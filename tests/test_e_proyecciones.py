"""Pruebas de la parte 3 (src/e_proyecciones): sin fuga temporal, forma y contrato."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "e_proyecciones"))

from modelos_proyeccion import MODELOS, anual_proyectado, proyectar  # noqa: E402
from series import SERIES, VARIABLES, cargar_series  # noqa: E402


@pytest.fixture(scope="module", params=VARIABLES)
def tabla(request):
    return cargar_series(request.param)


def test_series(tabla):
    assert list(tabla.columns) == list(SERIES)
    assert len(tabla) == 178  # ene 2012 – oct 2026, sin huecos
    anual = tabla.groupby(tabla.index.year).sum()
    # el mercado es la suma de todas las familias y contiene a las otras tres
    assert (anual["mercado"] > anual[["tequila", "whisky", "vodka"]].sum(axis=1)).all()


@pytest.mark.parametrize("modelo", MODELOS)
def test_sin_fuga_temporal(tabla, modelo):
    """Con corte en dic 2020, cambiar los datos posteriores no cambia la proyección."""
    corte = "2020-12-01"
    original = proyectar(modelo, tabla, corte, "2023-12-01")
    alterada = tabla.copy()
    alterada.loc[alterada.index > corte] *= 3.0
    otra = proyectar(modelo, alterada, corte, "2023-12-01")
    pd.testing.assert_frame_equal(original, otra)
    assert original.index.min() == pd.Timestamp("2021-01-01")
    assert len(original) == 36 and original.notna().all().all() and (original > 0).all().all()


def test_ensamble_es_promedio(tabla):
    corte = "2022-12-01"
    e = proyectar("ensamble", tabla, corte, "2024-12-01")
    m = (proyectar("ingenuo", tabla, corte, "2024-12-01")
         + proyectar("ridge_var", tabla, corte, "2024-12-01")) / 2
    pd.testing.assert_frame_equal(e, m)


def test_ingenuo_repite_ultimos_12_meses(tabla):
    pred = proyectar("ingenuo", tabla, "2026-10-01", "2028-12-01")
    a = anual_proyectado(tabla, pred, "2026-10-01")
    ultimos_12 = tabla[(tabla.index >= "2025-11-01") & (tabla.index <= "2026-10-01")].sum()
    np.testing.assert_allclose(a.loc[2027].to_numpy(), ultimos_12.to_numpy())
    # con corte en diciembre es repetir el último año calendario
    pred = proyectar("ingenuo", tabla, "2024-12-01", "2025-12-01")
    np.testing.assert_allclose(pred.sum().to_numpy(), tabla[tabla.index.year == 2024].sum().to_numpy())


def test_contrato_parquet():
    ruta = RAIZ / "data" / "proyecciones_2029.parquet"
    if not ruta.exists():
        pytest.skip("correr antes validacion.py y proyeccion.py")
    p = pd.read_parquet(ruta)
    assert list(p.columns) == ["serie", "anio", "variable", "escenario", "modelo", "valor", "li_80", "ls_80"]
    assert set(p["serie"]) == set(SERIES)
    assert set(p["variable"]) == set(VARIABLES)
    assert set(p["escenario"]) == {"central", "larga", "reciente"}
    assert sorted(p["anio"].unique()) == [2026, 2027, 2028, 2029]
    c = p[p["escenario"] == "central"]
    assert (c["li_80"] <= c["valor"]).all() and (c["valor"] <= c["ls_80"]).all()
    assert p.loc[p["escenario"] != "central", ["li_80", "ls_80"]].isna().all().all()
    assert len(p) == 4 * 3 * 4 * 2  # series × escenarios × años × variables
