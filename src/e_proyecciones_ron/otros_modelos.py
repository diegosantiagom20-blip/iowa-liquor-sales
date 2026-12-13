"""Parte 3 (ron). Validación de los demás modelos de regresión del curso (modelos_clase.py).

Misma validación que validacion.py (origen en octubre de 2016 a 2024, horizontes 0 a 4,
error del total anual en litros) y comparación contra el baseline y las dos Ridge, cuyos
errores se leen de reports/e_ron_validacion_detalle.csv (corre antes validacion.py).

Resumen, sobre las 12 series sin minis:
- MAPE del total anual por modelo y horizonte;
- mejora contra el baseline en puntos de MAPE con el corte como unidad (las series no son
  independientes: el ron contiene a sus líneas, formatos y marcas). En cada corte se promedia
  el error de las 12 series y se reporta promedio ± desviación entre cortes, con todos los
  cortes y sin los de 2019–2021, cuyo baseline repite años de la pandemia.

No cambia la proyección oficial. Salidas:
- reports/e_ron_otros_modelos_detalle.csv: una fila por modelo, serie, origen y año;
- reports/e_ron_otros_modelos.csv: MAPE y mejora contra el baseline por modelo y horizonte.
Uso: python src/e_proyecciones_ron/otros_modelos.py  (varios minutos; usa todos los núcleos)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modelos_clase import MODELOS_CLASE, proyectar_clase
from series import GRUPO_DE, SERIE_MINIS, SERIES, cargar_panel
from validacion import (HORIZONTES, ORIGENES, PRIMER_ORIGEN_MINIS, ULTIMO_ANIO_REAL,
                        totales_anuales)

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
REFERENCIA = ["baseline", "tendencia_larga", "tendencia_reciente", "lineal", "ridge_boosting"]
CORTES_PANDEMIA = [2019, 2020, 2021]


def evaluar(panel, modelo, origen):
    datos = panel["litros"]
    corte = pd.Timestamp(f"{origen}-10-01")
    meses_fut = pd.date_range(corte + pd.offsets.MonthBegin(1), f"{ULTIMO_ANIO_REAL}-12-01",
                              freq="MS")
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
    d = detalle[detalle["serie"] != SERIE_MINIS].assign(error_abs=lambda x: x["error_pct"].abs())
    mape = d.groupby(["modelo", "horizonte"])["error_abs"].mean().rename("mape")
    sesgo = d.groupby(["modelo", "horizonte"])["error_pct"].mean().rename("sesgo_pct")
    por_corte = d.groupby(["modelo", "origen", "horizonte"])["error_abs"].mean().unstack("modelo")
    mejora = por_corte.rsub(por_corte["baseline"], axis=0)  # + = mejor que el baseline
    columnas = []
    for etiqueta, sub in [("todos", mejora),
                          ("sin_pandemia", mejora[~mejora.index.get_level_values("origen")
                                                  .isin(CORTES_PANDEMIA)])]:
        g = sub.stack().rename("m").reset_index().groupby(["modelo", "horizonte"])["m"]
        columnas += [g.mean().rename(f"mejora_{etiqueta}"), g.std().rename(f"de_{etiqueta}"),
                     g.size().rename(f"cortes_{etiqueta}")]
    return pd.concat([mape, sesgo] + columnas, axis=1).reset_index()


if __name__ == "__main__":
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
    for col in ["mape", "mejora_todos", "mejora_sin_pandemia"]:
        print(f"\n{col} (litros, 12 series sin minis), por horizonte:")
        print(resumen.pivot(index="modelo", columns="horizonte", values=col)
              .loc[orden].round(1).to_string())
