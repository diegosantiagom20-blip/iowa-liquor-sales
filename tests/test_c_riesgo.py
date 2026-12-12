"""Pruebas del bloque C: panel sin fuga de datos del futuro, partición temporal y contrato."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]


def _importar_bloque_c():
    """Importa los módulos de src/c_riesgo sin dejar rastro en sys.modules ni en sys.path.

    Los bloques B y C tienen módulos con el mismo nombre (modelos, validacion). Así las
    pruebas de los dos bloques pueden correr juntas, en cualquier orden.
    """
    ruta = str(RAIZ / "src" / "c_riesgo")
    nombres = ("panel", "modelos", "validacion")
    previos = {nombre: sys.modules.pop(nombre, None) for nombre in nombres}
    sys.path.insert(0, ruta)
    try:
        import modelos
        import panel
        import validacion
        return modelos, panel, validacion
    finally:
        sys.path.remove(ruta)
        for nombre in nombres:
            sys.modules.pop(nombre, None)
            if previos[nombre] is not None:
                sys.modules[nombre] = previos[nombre]


_modelos, _panel, _validacion = _importar_bloque_c()
ajustar, matriz, probabilidad = _modelos.ajustar, _modelos.matriz, _modelos.probabilidad
FUTURAS, VARIABLES = _panel.FUTURAS, _panel.VARIABLES
cargar_tiendas, construir_panel = _panel.cargar_tiendas, _panel.construir_panel
etiqueta_periodo = _panel.etiqueta_periodo
partir = _validacion.partir

PERIODO_CORTE = 2024  # nov 2023 – oct 2024


@pytest.fixture(scope="module")
def tiendas():
    return cargar_tiendas()


@pytest.fixture(scope="module")
def panel(tiendas):
    return construir_panel(tiendas)


def _fila(mes, tienda, marca, venta):
    return {"mes": pd.Timestamp(mes), "tienda": tienda, "nombre_tienda": tienda,
            "canal": "Licorería", "condado": "POLK", "grupo_marca": marca,
            "venta_usd": venta, "litros": venta / 20, "botellas": venta / 15}


def test_una_fila_por_tienda_periodo(panel):
    assert not panel.duplicated(["tienda", "periodo"]).any()
    assert panel["periodo"].min() == 2015
    assert (panel["venta_bacardi"] > 0).all()  # universo: compra de Bacardi mayor a $0
    ultimo = panel["periodo"] == panel["periodo"].max()
    assert panel.loc[ultimo, FUTURAS].isna().all().all()  # el último periodo no tiene t+1
    assert panel.loc[~ultimo, "riesgo"].isin([0, 1]).all()


def test_las_variables_no_incluyen_columnas_del_futuro(panel):
    assert not set(VARIABLES) & set(FUTURAS)
    # Lo que entra al modelo son exactamente las variables declaradas, ni una columna más.
    assert set(matriz(panel).columns) == set(VARIABLES)


def test_variables_sin_fuga_del_futuro(tiendas, panel):
    """Las variables hasta el periodo de corte son idénticas si el dato terminara ahí."""
    hasta_corte = tiendas[tiendas["periodo"] <= PERIODO_CORTE]
    panel_corto = construir_panel(hasta_corte)
    completo = panel[panel["periodo"] <= PERIODO_CORTE].reset_index(drop=True)
    pd.testing.assert_frame_equal(panel_corto[["tienda", "periodo"] + VARIABLES],
                                  completo[["tienda", "periodo"] + VARIABLES])
    # El objetivo sí depende del futuro: sin t+1 queda vacío en el periodo de corte.
    assert panel_corto.loc[panel_corto["periodo"] == PERIODO_CORTE, "riesgo"].isna().all()


def test_objetivo_con_datos_sinteticos():
    """A cae 30% (riesgo), B cae 10% (no), C deja de comprar (riesgo), D crece (no)."""
    ventas = {"A": (100, 70), "B": (100, 90), "C": (100, None), "D": (100, 150)}
    filas = []
    for tienda, (antes, despues) in ventas.items():
        for anio in (2013, 2014, 2015, 2016):  # periodos completos 2014, 2015 y 2016
            for mes in range(1, 13):
                venta = antes / 12 if (anio, mes) < (2015, 11) else (despues or 0) / 12
                if venta > 0:
                    filas.append(_fila(f"{anio}-{mes:02d}-01", tienda, "Bacardi", venta))
                filas.append(_fila(f"{anio}-{mes:02d}-01", tienda, "Captain Morgan", 50.0))
    tabla = pd.DataFrame(filas)
    tabla["periodo"] = tabla["mes"].dt.year + (tabla["mes"].dt.month >= 11).astype(int)
    p = construir_panel(tabla, primer_periodo=2015)
    t = p[p["periodo"] == 2015].set_index("tienda")
    assert t["riesgo"].to_dict() == {"A": 1.0, "B": 0.0, "C": 1.0, "D": 0.0}
    assert t["deja_de_comprar"].to_dict() == {"A": 0.0, "B": 0.0, "C": 1.0, "D": 0.0}
    assert np.allclose(t["cambio_1"], 0.0) and np.allclose(t["meses_activos"], 12)
    assert np.allclose(t["share_bacardi"], 100 / 700)
    # En 2016 (último periodo) C ya no compra y sale del universo; nadie tiene objetivo.
    ultimo = p[p["periodo"] == 2016]
    assert set(ultimo["tienda"]) == {"A", "B", "D"} and ultimo["riesgo"].isna().all()


def test_particion_temporal(panel):
    entrenamiento, prueba = partir(panel, 2025)
    assert entrenamiento["periodo"].max() == 2024 and set(prueba["periodo"]) == {2025}
    assert entrenamiento["riesgo"].notna().all()


def test_prediccion_sin_fuga_de_punta_a_punta(tiendas, panel):
    """La predicción del periodo T es la misma si el dato terminara en octubre de T.

    Recorre todo el flujo (panel, elección de hiperparámetros, preprocesamiento y modelo).
    Si alguna parte usara información posterior a T, las dos predicciones serían distintas.
    """
    periodo = 2025
    entrenamiento, prueba = partir(panel, periodo)
    modelo, parametros = ajustar("logistica", entrenamiento)

    panel_corto = construir_panel(tiendas[tiendas["periodo"] <= periodo])
    assert panel_corto.loc[panel_corto["periodo"] == periodo, FUTURAS].isna().all().all()
    entrenamiento_corto, prueba_corta = partir(panel_corto, periodo)
    modelo_corto, parametros_corto = ajustar("logistica", entrenamiento_corto)

    assert parametros == parametros_corto
    assert list(prueba["tienda"]) == list(prueba_corta["tienda"])
    assert np.allclose(probabilidad(modelo, prueba), probabilidad(modelo_corto, prueba_corta))


def test_ajustar_rechaza_filas_sin_objetivo(panel):
    with pytest.raises(ValueError):
        ajustar("logistica", panel, {"C": 1.0})


def test_contrato_tiendas_riesgo(panel):
    ruta = RAIZ / "data" / "tiendas_riesgo.parquet"
    if not ruta.exists():
        pytest.skip("Primero corre src/c_riesgo/riesgo.py")
    r = pd.read_parquet(ruta)
    assert list(r.columns) == ["tienda", "periodo", "prob_riesgo", "venta_actual",
                               "venta_en_riesgo", "canal", "condado"]
    assert r["tienda"].is_unique
    ultimo = panel["periodo"].max()
    assert set(r["periodo"]) == {etiqueta_periodo(ultimo)}
    assert r["prob_riesgo"].between(0, 1).all() and (r["venta_actual"] > 0).all()
    assert np.allclose(r["venta_en_riesgo"], r["prob_riesgo"] * r["venta_actual"])
    actual = panel[panel["periodo"] == ultimo]
    assert set(r["tienda"]) == set(actual["tienda"])
    assert np.isclose(r["venta_actual"].sum(), actual["venta_bacardi"].sum())
