"""Pruebas de la Parte 3 (ron): series, ausencia de fuga temporal, solo calendario y contrato."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _importar():
    """Importa src/e_proyecciones_ron sin dejar rastro en sys.modules ni en sys.path.

    B y C también tienen módulos llamados modelos y validacion; así las pruebas de todos los
    bloques corren juntas, en cualquier orden.
    """
    ruta = str(RAIZ / "src" / "e_proyecciones_ron")
    nombres = ("series", "modelos", "validacion", "proyeccion")
    previos = {nombre: sys.modules.pop(nombre, None) for nombre in nombres}
    sys.path.insert(0, ruta)
    try:
        import modelos
        import proyeccion
        import series
        import validacion
        return series, modelos, validacion, proyeccion
    finally:
        sys.path.remove(ruta)
        for nombre in nombres:
            sys.modules.pop(nombre, None)
            if previos[nombre] is not None:
                sys.modules[nombre] = previos[nombre]


series, modelos, validacion, proyeccion = _importar()


@pytest.fixture(scope="module")
def panel():
    return series.cargar_panel()


def test_series_completas_y_cordura(panel):
    assert len(panel) == 178  # ene 2012 – oct 2026, sin huecos
    assert list(panel["litros"].columns) == series.SERIES
    anual = series.anual(panel)
    assert np.allclose(anual[series.GRUPOS["linea"]].sum(axis=1), anual["Ron"])
    assert round(anual.loc[2025, "Bacardi"] / 1e3) == 329  # igual que el bloque B


def test_corte_de_minis(panel):
    minis = panel["litros"][series.SERIE_MINIS]
    assert minis["2019-07-01"] > 5 * minis["2019-08-01"]  # el cambio de registro
    cal = series.calendario(pd.DatetimeIndex(["2019-07-01", "2019-08-01"]))
    assert list(cal["registro_minis"]) == [0, 1]


@pytest.mark.parametrize("modelo", ["baseline", "lineal", "tendencia_larga", "tendencia_reciente",
                                    "ridge_boosting"])
def test_sin_fuga_temporal(panel, modelo, monkeypatch):
    """Lo proyectado desde octubre de 2019 no cambia si se alteran los meses posteriores."""
    monkeypatch.setattr(validacion, "MODELOS", [modelo])
    alterado = panel.copy()
    alterado.loc[alterado.index > "2019-10-01"] *= 10
    original = pd.DataFrame(validacion.evaluar_origen(panel, "litros", 2019))
    cambiado = pd.DataFrame(validacion.evaluar_origen(alterado, "litros", 2019))
    assert len(original) > 0
    assert np.allclose(original["proyectado"], cambiado["proyectado"])


def test_solo_variables_temporales(panel):
    """Las variables de los modelos son de calendario: ni rezagos ni valores de la serie."""
    cal = series.calendario(panel.index)
    X = modelos.matriz(cal, "Bacardi")
    assert set(X.columns) == set(modelos.VARIABLES_BASE) | {f"mes_{m}" for m in range(2, 13)}
    assert "registro_minis" in modelos.matriz(cal, series.SERIE_MINIS).columns
    assert set(modelos.VARIABLES_BOOSTING) <= set(cal.columns)
    assert "tendencia" not in modelos.VARIABLES_BOOSTING  # el boosting no extrapola tendencia


def test_cuantil_conforme():
    """Misma fórmula que el notebook 18: np.quantile(s, ⌈(n+1)(1−α)⌉/n, method="higher")."""
    scores = np.arange(1, 101) / 100  # n = 100
    esperado = np.quantile(scores, np.ceil(101 * 0.80) / 100, method="higher")
    assert proyeccion.cuantil_conforme(scores, 0.80) == esperado
    assert proyeccion.cuantil_conforme(scores, 0.80) >= np.sort(scores)[81 - 1]  # nunca menor
    assert proyeccion.cuantil_conforme(scores[:10], 0.95) == scores[9]  # ⌈11·0.95⌉ > n → el máximo


def test_contrato_proyecciones():
    ruta = RAIZ / "data" / "proyecciones_2030_ron.parquet"
    if not ruta.exists():
        pytest.skip("Primero corre src/e_proyecciones_ron/proyeccion.py")
    p = pd.read_parquet(ruta)
    assert list(p.columns) == ["serie", "grupo", "anio", "escenario", "litros",
                               "li_80", "ls_80", "li_95", "ls_95"]
    assert set(p["anio"]) == set(range(2026, 2031))
    assert set(p["serie"]) == set(series.SERIES)
    assert set(p["escenario"]) == set(modelos.MODELOS)
    assert p[["litros", "li_80", "ls_80", "li_95", "ls_95"]].notna().all().all()
    assert (p["li_95"] <= p["li_80"]).all() and (p["li_80"] <= p["litros"]).all()
    assert (p["litros"] <= p["ls_80"]).all() and (p["ls_80"] <= p["ls_95"]).all()
    assert len(p) == 13 * len(modelos.MODELOS) * 5  # series × modelos × años
