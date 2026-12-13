"""Parte 3 (ron). Validación de los demás modelos de regresión del curso (modelos_clase.py).

Misma validación que validacion.py (corte en octubre de 2017 a 2024, horizontes 0 a 3,
error del total anual en litros) y comparación contra el baseline y las Ridge, cuyos errores
se leen de reports/e_ron_validacion_detalle.csv (corre antes validacion.py).

Resumen, sobre las 12 series sin minis:
- MAPE del total anual por modelo y horizonte;
- mejora contra el baseline en puntos de MAPE con el corte como unidad (las series no son
  independientes: el ron contiene a sus líneas, formatos y marcas), con
  validacion.comparar_con_baseline: todos los cortes y cortes de 2020 en adelante, como Ramsés;
- si cumple la regla de la central (validacion.elegir_central), igual que en
  src/e_proyecciones/comparar_modelos.py.

No cambia la proyección oficial. Salidas:
- reports/e_ron_otros_modelos_detalle.csv: una fila por modelo, serie, origen y año;
- reports/e_ron_otros_modelos.csv: MAPE y mejora contra el baseline por modelo y horizonte.
Uso: python src/e_proyecciones_ron/otros_modelos.py  (varios minutos; usa todos los núcleos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modelos_clase import MODELOS_CLASE, proyectar_clase
from series import GRUPO_DE, SERIE_MINIS, SERIES, cargar_panel
from validacion import (HORIZONTES, ORIGENES, PRIMER_ORIGEN_MINIS, ULTIMO_ANIO_REAL,
                        comparar_con_baseline, elegir_central, totales_anuales)

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
REFERENCIA = ["baseline", "lineal", "tendencia_larga", "ventana_reciente", "ridge_boosting"]


def evaluar(panel, modelo, origen):
    datos = panel["litros"]
    corte = pd.Timestamp(f"{origen}-10-01")
    ultimo = min(origen + max(HORIZONTES), ULTIMO_ANIO_REAL)
    meses_fut = pd.date_range(corte + pd.offsets.MonthBegin(1), f"{ultimo}-12-01", freq="MS")
    totales = totales_anuales(datos, proyectar_clase(modelo, datos[datos.index <= corte],
                                                     meses_fut), origen)
    real_anual = datos.groupby(datos.index.year).sum()
    filas = []
    for anio in totales.index:
        h = anio - origen
        if h not in HORIZONTES:
            continue
        for serie in SERIES:
            if serie == SERIE_MINIS and origen < PRIMER_ORIGEN_MINIS:
                continue
            pred, obs = totales.loc[anio, serie], real_anual.loc[anio, serie]
            filas.append({"variable": "litros", "modelo": modelo, "serie": serie,
                          "grupo": GRUPO_DE[serie], "origen": origen, "anio": anio,
                          "horizonte": h, "real": obs, "proyectado": pred,
                          "error_pct": (pred / obs - 1) * 100,
                          "score": abs(np.log(pred) - np.log(obs))})
    return filas


def resumir(detalle):
    """MAPE y sesgo por modelo y horizonte, la mejora contra el baseline (corte como unidad)
    y si el modelo cumple la regla de la central."""
    d = detalle[detalle["serie"] != SERIE_MINIS].assign(error_abs=lambda x: x["error_pct"].abs())
    mape = d.groupby(["modelo", "horizonte"])["error_abs"].mean().rename("mape")
    sesgo = d.groupby(["modelo", "horizonte"])["error_pct"].mean().rename("sesgo_pct")
    comp = comparar_con_baseline(detalle)
    columnas = []
    for periodo, etiqueta in [("todos los cortes", "todos"),
                              ("cortes de 2020 en adelante", "desde_2020")]:
        c = comp[comp["periodo"] == periodo].set_index(["modelo", "horizonte"])
        columnas += [c["mejora_pts"].rename(f"mejora_{etiqueta}"),
                     c["mejora_de"].rename(f"de_{etiqueta}"),
                     c["n_cortes"].rename(f"cortes_{etiqueta}")]
    resumen = pd.concat([mape, sesgo] + columnas, axis=1).reset_index()
    cumple = {}
    for modelo in resumen["modelo"].unique():
        if modelo == "baseline":
            continue
        solo = comp[comp["modelo"].isin(["baseline", modelo])]
        cumple[modelo] = elegir_central(solo) == modelo
    resumen["cumple_regla"] = resumen["modelo"].map(cumple)
    return resumen


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
    panel = cargar_panel()
    tareas = [(m, o) for m in MODELOS_CLASE for o in ORIGENES]
    resultados = Parallel(n_jobs=-1)(delayed(evaluar)(panel, *t) for t in tareas)
    nuevos = pd.DataFrame([f for lista in resultados for f in lista])
    nuevos.round(4).to_csv(SALIDA / "e_ron_otros_modelos_detalle.csv", index=False)

    previos = pd.read_csv(SALIDA / "e_ron_validacion_detalle.csv")
    previos = previos[(previos["variable"] == "litros") & previos["modelo"].isin(REFERENCIA)]
    resumen = resumir(pd.concat([previos, nuevos], ignore_index=True))
    resumen.round(3).to_csv(SALIDA / "e_ron_otros_modelos.csv", index=False)

    pd.set_option("display.width", 220)
    orden = REFERENCIA + MODELOS_CLASE
    for col in ["mape", "mejora_todos", "mejora_desde_2020"]:
        print(f"\n{col} (litros, 12 series sin minis), por horizonte:")
        print(resumen.pivot(index="modelo", columns="horizonte", values=col)
              .loc[orden].round(1).to_string())
    print("\nCumplen la regla de la central:",
          sorted(resumen.loc[resumen["cumple_regla"] == True, "modelo"].unique()))
