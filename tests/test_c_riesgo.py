"""Pruebas del bloque C: panel sin fuga de datos del futuro, partición temporal y contrato."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[1]
# Los bloques B y C tienen módulos con el mismo nombre (modelos, validacion). Se quitan
# los de B de la caché para que aquí se importen los de src/c_riesgo.
for _nombre in ("modelos", "validacion"):
    sys.modules.pop(_nombre, None)
sys.path.insert(0, str(RAIZ / "src" / "c_riesgo"))

from modelos import ajustar, probabilidad  # noqa: E402
from panel import (FUTURAS, VARIABLES, cargar_tiendas, construir_panel,  # noqa: E402
                   etiqueta_periodo)
from validacion import partir  # noqa: E402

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
    assert panel["periodo"].min() == 2015 and panel["periodo"].max() == 2026
    assert (panel["venta_bacardi"] > 0).all()  # universo: compra de Bacardi mayor a $0
    ultimo = panel["periodo"] == 2026
    assert panel.loc[ultimo, FUTURAS].isna().all().all()  # el último periodo no tiene t+1
    assert panel.loc[~ultimo, "riesgo"].isin([0, 1]).all()


def test_las_variables_no_incluyen_columnas_del_futuro():
    assert not set(VARIABLES) & set(FUTURAS)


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


def test_modelo_no_ve_el_periodo_de_prueba(panel):
    """La predicción de 2025 no cambia si se alteran el objetivo y las ventas de 2025 en adelante."""
    entrenamiento, prueba = partir(panel, 2025)
    modelo, _ = ajustar("logistica", entrenamiento, {"C": 1.0})
    alterado = panel.copy()
    futuro = alterado["periodo"] >= 2025
    alterado.loc[futuro, "venta_bacardi"] *= 10
    alterado.loc[futuro & alterado["riesgo"].notna(), "riesgo"] = 1.0
    entrenamiento_alt, _ = partir(alterado, 2025)
    modelo_alt, _ = ajustar("logistica", entrenamiento_alt, {"C": 1.0})
    assert np.allclose(probabilidad(modelo, prueba), probabilidad(modelo_alt, prueba))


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
    assert set(r["periodo"]) == {etiqueta_periodo(2026)}
    assert r["prob_riesgo"].between(0, 1).all() and (r["venta_actual"] > 0).all()
    assert np.allclose(r["venta_en_riesgo"], r["prob_riesgo"] * r["venta_actual"])
    actual = panel[panel["periodo"] == 2026]
    assert set(r["tienda"]) == set(actual["tienda"])
    assert np.isclose(r["venta_actual"].sum(), actual["venta_bacardi"].sum())
