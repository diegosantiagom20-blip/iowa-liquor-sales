"""Pruebas de la parte 5 (src/d_negocio/acciones.py): participaciones, metas, tamaños y sensibilidad."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "d_negocio"))

from acciones import (ACCIONES, MARCAS_PROPIAS, SUPUESTOS, VARIABLES, VARIACION, cargar,  # noqa: E402
                      contexto, economia, entrante, evaluar, participacion, sensibilidad, tamano_segmento)


@pytest.fixture(scope="module")
def datos():
    ron, proy, anio_base = cargar()
    anio_meta = int(proy["anio"].max())
    return ron, proy, anio_base, anio_meta, evaluar(ron, proy, anio_base, anio_meta)


def test_solo_ron_y_anios_completos(datos):
    ron, proy, anio_base, anio_meta, _ = datos
    assert set(ron["familia"]) == {"Ron"}
    assert anio_base == 2025 and anio_meta == 2029     # 2026 llega a octubre: no es año base


def test_participaciones_entre_0_y_1(datos):
    acc = datos[4]
    for v in VARIABLES:
        for c in ["actual", "meta"]:
            assert acc[f"{c}_{v}"].between(0, 1).all()


def test_participacion_suma_1_entre_marcas(datos):
    ron, _, anio_base, _, _ = datos
    marcas = ron.loc[(ron["anio"] == anio_base) & (ron["segmento_ron"] == "Saborizado"), "marca"].unique()
    total = sum(participacion(ron, m, "segmento_ron", "Saborizado", anio_base, "litros") for m in marcas)
    assert total == pytest.approx(1.0)


def test_brecha_y_valor_de_la_meta(datos):
    acc = datos[4]
    for v in VARIABLES:
        assert (acc[f"brecha_{v}"] >= 0).all()
        assert np.allclose(acc[f"brecha_{v}"], (acc[f"meta_{v}"] - acc[f"actual_{v}"]).clip(lower=0))
        assert np.allclose(acc[f"valor_meta_{v}"], acc[f"brecha_{v}"] * acc[f"segmento_{v}"])
        assert np.allclose(acc[f"valor_esperado_{v}"], acc[f"valor_meta_{v}"] * SUPUESTOS["efectividad"])


def test_tamanos_salen_de_la_parte_3(datos):
    ron, proy, anio_base, anio_meta, acc = datos
    for k, a in ACCIONES.items():
        if a["serie"] is None:
            continue
        for v in VARIABLES:
            p = proy[(proy["serie"] == a["serie"]) & (proy["anio"] == anio_meta) & (proy["variable"] == v)
                     & (proy["escenario"] == "central")]["valor"].iloc[0]
            assert acc.set_index("accion").loc[k, f"segmento_{v}"] == pytest.approx(p)


def test_conveniencia_es_ron_por_la_parte_del_canal(datos):
    ron, proy, anio_base, anio_meta, _ = datos
    b = ron[ron["anio"] == anio_base]
    parte = b.loc[b["canal"] == "Conveniencia / gasolinera", "litros"].sum() / b["litros"].sum()
    r = proy[(proy["serie"] == "Ron") & (proy["anio"] == anio_meta) & (proy["variable"] == "litros")
             & (proy["escenario"] == "central")].iloc[0]
    t, li, ls = tamano_segmento(ron, proy, "conveniencia", "litros", anio_base, anio_meta)
    assert t == pytest.approx(r["valor"] * parte)
    assert li <= t <= ls


def test_entrante_no_es_bacardi_ni_marca_propia(datos):
    ron, _, anio_base, _, _ = datos
    m = entrante(ron, "segmento_ron", "Especiado", anio_base)
    assert m != "Bacardi" and m not in MARCAS_PROPIAS


def test_economia():
    venta, ingreso, contrib = economia(300.0, 0.5, 0.5, 0.5)
    assert venta == 150.0 and ingreso == pytest.approx(100.0) and contrib == pytest.approx(50.0)


def test_gasto_maximo_cuadra(datos):
    acc = datos[4]
    esperado = acc["valor_esperado_venta_usd"] / (1 + SUPUESTOS["recargo_estado"]) * SUPUESTOS["margen_bacardi"]
    assert np.allclose(acc["gasto_maximo"], esperado)


def test_sensibilidad_se_mueve_en_la_direccion_esperada(datos):
    ron, proy, anio_base, anio_meta, _ = datos
    s = sensibilidad(ron, proy, anio_base, anio_meta).pivot_table(index="caso", columns="accion",
                                                                   values="gasto_maximo")
    c = s.loc["Central"]
    for f in ["efectividad", "margen_bacardi", "brecha"]:
        assert np.allclose(s.loc[f"{f} baja"], c * (1 - VARIACION))
        assert np.allclose(s.loc[f"{f} alta"], c * (1 + VARIACION))
    assert (s.loc["segmento li_80"] <= c).all() and (s.loc["segmento ls_80"] >= c).all()


def test_contexto_bacardi_cuadra_con_el_dato(datos):
    ron, proy, anio_base, anio_meta, _ = datos
    c = contexto(ron, proy, anio_base, anio_meta).set_index("variable")
    for v in VARIABLES:
        real = ron.loc[(ron["anio"] == anio_base) & (ron["marca"] == "Bacardi"), v].sum()
        assert c.loc[v, "bacardi_base"] == pytest.approx(real)
        assert c.loc[v, "bacardi_li_80"] <= c.loc[v, "bacardi_meta"] <= c.loc[v, "bacardi_ls_80"]
