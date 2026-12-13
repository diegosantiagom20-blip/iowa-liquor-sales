"""Pruebas de la Parte 3 (ron): series, ausencia de fuga temporal, solo calendario, intervalos,
la regla de la central común con la parte de Ramsés y el contrato."""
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
    nombres = ("series", "modelos", "validacion", "proyeccion", "modelos_clase",
               "otros_modelos")
    previos = {nombre: sys.modules.pop(nombre, None) for nombre in nombres}
    sys.path.insert(0, ruta)
    try:
        import modelos
        import modelos_clase
        import otros_modelos
        import proyeccion
        import series
        import validacion
        return series, modelos, validacion, proyeccion, modelos_clase, otros_modelos
    finally:
        sys.path.remove(ruta)
        for nombre in nombres:
            sys.modules.pop(nombre, None)
            if previos[nombre] is not None:
                sys.modules[nombre] = previos[nombre]


series, modelos, validacion, proyeccion, modelos_clase, otros_modelos = _importar()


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


@pytest.mark.parametrize("modelo", modelos.MODELOS)
def test_sin_fuga_temporal(panel, modelo):
    """Lo proyectado desde un corte no cambia si se alteran los meses posteriores. El corte es
    octubre de 2019, salvo el quiebre de 2022, que solo se valida desde 2023."""
    origen = 2023 if modelo in validacion.MODELOS_QUIEBRE else 2019
    alterado = panel.copy()
    alterado.loc[alterado.index > f"{origen}-10-01"] *= 10
    original = pd.DataFrame(validacion.evaluar_origen(panel, "litros", origen, [modelo]))
    cambiado = pd.DataFrame(validacion.evaluar_origen(alterado, "litros", origen, [modelo]))
    assert len(original) > 0
    assert np.allclose(original["proyectado"], cambiado["proyectado"])


def test_validacion_como_ramses():
    """Cortes de octubre de 2017 a 2024, horizontes 0 a 3 (2029 = h3) y el quiebre de 2022
    validado solo con cortes de 2023 y 2024, como src/e_proyecciones/validacion.py."""
    assert validacion.ORIGENES == list(range(2017, 2025))
    assert list(validacion.HORIZONTES) == [0, 1, 2, 3]
    assert validacion.modelos_del_origen(2022) == [m for m in modelos.MODELOS
                                                   if m != "tendencia_reciente"]
    assert "tendencia_reciente" in validacion.modelos_del_origen(2023)


def test_quiebre_2022():
    """tendencia_post vale 0 hasta diciembre de 2021 y crece 1 por año desde enero de 2022."""
    cal = series.calendario(pd.DatetimeIndex(["2021-12-01", "2022-01-01", "2023-01-01"]))
    assert np.allclose(cal["tendencia_post"], [0, 0, 1])
    X = modelos.matriz(cal, "Bacardi", quiebre=True)
    assert "tendencia_post" in X.columns
    assert "tendencia_post" not in modelos.matriz(cal, "Bacardi").columns


def test_solo_variables_temporales(panel):
    """Las variables de los modelos son de calendario: ni rezagos ni valores de la serie."""
    cal = series.calendario(panel.index)
    X = modelos.matriz(cal, "Bacardi")
    assert set(X.columns) == set(modelos.VARIABLES_BASE) | {f"mes_{m}" for m in range(2, 13)}
    permitidas = set(cal.columns) | {f"mes_{m}" for m in range(2, 13)}
    for serie in series.SERIES:  # con y sin quiebre: solo columnas del calendario
        assert set(modelos.matriz(cal, serie, quiebre=True).columns) <= permitidas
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
    # El de Ramsés: con 8 errores, el del 80% es el máximo y el del 95% no existe.
    assert proyeccion.cuantil_ramses(scores[:8], 0.80) == scores[7]
    assert np.isinf(proyeccion.cuantil_ramses(scores[:8], 0.95))


def test_intervalo_por_serie():
    """El factor de cada serie es su error medio entre el de las 12; el intervalo usa q · f."""
    filas = []
    for origen in [2016, 2017, 2018]:
        for serie, score in [("A", 0.10), ("B", 0.30)]:
            filas.append({"variable": "litros", "modelo": "m", "serie": serie, "origen": origen,
                          "horizonte": 1, "score": score})
    detalle = pd.DataFrame(filas)
    f = proyeccion.factores_serie(detalle)
    assert np.isclose(f[("litros", "m", "A")], 0.5) and np.isclose(f[("litros", "m", "B")], 1.5)
    conformal, por_serie, _ = proyeccion.calibrar(detalle)
    assert np.allclose(conformal["q_log"], 0.2)  # scores normalizados: todos 0.2
    assert (por_serie["cobertura_80_pct"] == 100).all()  # cada serie cubierta con su ancho


def test_cuantil_no_baja_con_el_horizonte():
    """Como en Ramsés: si un horizonte lejano tuviera errores menores, hereda el ancho del
    anterior (máximo acumulado)."""
    filas = [{"variable": "litros", "modelo": "m", "serie": s, "origen": o, "horizonte": h,
              "score": {0: 0.05, 1: 0.30, 2: 0.10}[h]}
             for o in range(2017, 2022) for s in ["A", "B"] for h in [0, 1, 2]]
    conformal, _, _ = proyeccion.calibrar(pd.DataFrame(filas))
    q = conformal[conformal["nivel_pct"] == 80].set_index("horizonte")["q_log"]
    assert np.isclose(q[0], 0.05) and np.isclose(q[1], 0.30) and np.isclose(q[2], 0.30)


def _comparacion(mejoras):
    """Tabla como la de validacion.comparar_con_baseline: {modelo: {(periodo, h): mejora}}."""
    return pd.DataFrame([{"variable": "litros", "periodo": p, "modelo": m, "horizonte": h,
                          "mejora_pts": v} for m, d in mejoras.items() for (p, h), v in d.items()])


def test_regla_de_la_central():
    """La regla de Ramsés: reemplaza al baseline solo quien mejora en TODOS los horizontes de 1
    a 3, con todos los cortes y desde 2020; el horizonte 0 no cuenta; sin los 3 horizontes en
    los dos periodos no puede ganar."""
    periodos = ["todos los cortes", "cortes de 2020 en adelante"]
    todo = {(p, h): 1.0 for p in periodos for h in range(0, 4)}
    assert validacion.elegir_central(_comparacion({"a": todo})) == "a"
    un_hueco = {**todo, ("cortes de 2020 en adelante", 2): -0.1}
    assert validacion.elegir_central(_comparacion({"a": un_hueco})) == "baseline"
    pierde_h0 = {**todo, **{(p, 0): -5.0 for p in periodos}}
    assert validacion.elegir_central(_comparacion({"a": pierde_h0})) == "a"
    incompleto = {k: 9.0 for k in todo if k[1] <= 2}  # como el quiebre: sin h = 3
    assert validacion.elegir_central(_comparacion({"q": incompleto})) == "baseline"
    mejor = {k: 2.0 for k in todo}
    assert validacion.elegir_central(_comparacion({"a": todo, "b": mejor})) == "b"


def test_modelos_de_ramses(panel):
    """ridge_var y ensamble usan el código de Ramsés: el ensamble es el promedio de su ingenuo
    (idéntico a nuestro baseline) y su ridge_var; el sistema son las 12 series sin minis, y los
    minis solo se proyectan con 48 meses o más desde su cambio de registro."""
    litros = panel["litros"]
    for origen, minis_con_dato in [(2021, False), (2024, True)]:
        ent = litros[litros.index <= f"{origen}-10-01"]
        meses = pd.date_range(f"{origen}-11-01", f"{origen + 1}-12-01", freq="MS")
        rv = modelos.proyectar("ridge_var", ent, meses)
        ens = modelos.proyectar("ensamble", ent, meses)
        base = modelos.proyectar("baseline", ent, meses)
        sistema = [s for s in series.SERIES if s != series.SERIE_MINIS]
        assert list(rv.columns) == series.SERIES
        assert np.allclose(ens[sistema], (base[sistema] + rv[sistema]) / 2)
        assert rv[series.SERIE_MINIS].notna().all() == minis_con_dato


def test_contrato_proyecciones():
    """Las columnas de data/proyecciones_2029.parquet de Ramsés (más grupo y el 95%), las dos
    variables, los años 2026–2029, la central que dicta la regla común en cada variable y los
    escenarios sin intervalo."""
    ruta = RAIZ / "data" / "proyecciones_2029_ron.parquet"
    detalle = RAIZ / "reports" / "e_ron_validacion_detalle.csv"
    if not ruta.exists() or not detalle.exists():
        pytest.skip("Primero corre validacion.py y proyeccion.py de src/e_proyecciones_ron")
    p = pd.read_parquet(ruta)
    assert list(p.columns)[:8] == ["serie", "anio", "variable", "escenario", "modelo", "valor",
                                   "li_80", "ls_80"]  # mismas 8 columnas y orden que Ramsés
    assert list(p.columns)[8:] == ["grupo", "li_95", "ls_95"]
    assert list(p["variable"].unique()) == ["venta_usd", "litros"]  # la principal primero
    assert sorted(p["anio"].unique()) == [2026, 2027, 2028, 2029]
    assert set(p["serie"]) == set(series.SERIES)
    assert set(p["escenario"]) == {"central", "larga", "reciente"}
    assert len(p) == 2 * 13 * 3 * 4  # variables × series × (central, larga, reciente) × años
    comparacion = validacion.comparar_con_baseline(pd.read_csv(detalle))
    for variable, v in p.groupby("variable"):
        central = validacion.elegir_central(comparacion, variable)
        assert set(v.loc[v["escenario"] == "central", "modelo"]) == {
            proyeccion.NOMBRE_CONTRATO[central]}
    assert set(p.loc[p["escenario"] != "central", "modelo"]) == {"ridge_tendencia"}
    c = p[p["escenario"] == "central"]
    assert c[["valor", "li_80", "ls_80", "li_95", "ls_95"]].notna().all().all()
    assert (c["li_95"] <= c["li_80"]).all() and (c["li_80"] <= c["valor"]).all()
    assert (c["valor"] <= c["ls_80"]).all() and (c["ls_80"] <= c["ls_95"]).all()
    # Como en Ramsés: los escenarios no llevan intervalo.
    assert p.loc[p["escenario"] != "central", ["li_80", "ls_80", "li_95", "ls_95"]].isna().all().all()
    # El intervalo se abre con el horizonte y es más ancho en una serie volátil que en el ron.
    c = c.assign(ancho=c["ls_80"] / c["valor"])
    for _, v in c.groupby("variable"):
        assert (v.groupby("serie")["ancho"].apply(lambda a: a.is_monotonic_increasing)).all()
        assert v.loc[v["serie"] == "Malibu", "ancho"].max() > v.loc[v["serie"] == "Ron", "ancho"].max()


@pytest.mark.parametrize("modelo", modelos_clase.MODELOS_CLASE)
def test_modelos_clase_sin_fuga(panel, modelo, monkeypatch):
    """Los modelos de comparación tampoco ven el futuro: se alteran los meses posteriores a
    octubre de 2019 en el panel completo y se valida desde ese origen (solo Bacardi, para que
    sea rápido). otros_modelos.evaluar es quien recorta el entrenamiento."""
    monkeypatch.setattr(otros_modelos, "SERIES", ["Bacardi"])
    solo = panel.loc[:, [("litros", "Bacardi")]]
    alterado = solo.copy()
    alterado.loc[alterado.index > "2019-10-01"] *= 10
    original = pd.DataFrame(otros_modelos.evaluar(solo, modelo, 2019))
    cambiado = pd.DataFrame(otros_modelos.evaluar(alterado, modelo, 2019))
    assert len(original) == 4  # horizontes 0 a 3
    assert np.allclose(original["proyectado"], cambiado["proyectado"])
