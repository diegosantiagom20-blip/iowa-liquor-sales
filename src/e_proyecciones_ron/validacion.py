"""Parte 3 (ron). Validación temporal al mismo horizonte que la proyección.

La proyección final parte de octubre de 2026 (el último mes con datos) y llega a diciembre de
2030. La validación repite esa misma situación en el pasado:

- Origen: octubre del año T, para T = 2016, …, 2024. Se entrena solo con los meses hasta
  octubre de T (los modelos no ven nada posterior).
- Se proyecta de noviembre de T a diciembre de 2025 y se arma el total de cada año:
  * año T (horizonte 0): enero–octubre reales + noviembre–diciembre proyectados, igual que
    2026 en la proyección final;
  * años T+1 … T+4 (horizontes 1 a 4): los 12 meses proyectados. El horizonte 4 es la
    distancia de 2030 desde el origen de octubre de 2026.
- Número de orígenes por horizonte: 9 (h = 0), 9 (h = 1), 8 (h = 2), 7 (h = 3) y 6 (h = 4).
- Minis: su cambio de registro de agosto de 2019 no se puede anticipar desde un origen
  anterior, así que solo se validan con orígenes desde 2020. Además, las métricas agregadas
  por horizonte (y los intervalos conformales) no los incluyen: son 0.2% de los litros del
  ron y su error, de otra escala, dominaría el promedio.

Métricas, por variable, modelo, serie y horizonte, sobre el total anual:
- error % = proyectado / real − 1 (con signo: positivo = sobreestimó);
- MAPE = promedio del error % absoluto;
- mejora contra el baseline = 1 − MAPE del modelo / MAPE del baseline (positivo = mejor).
El score conformal es |log(proyectado) − log(real)| y se guarda para proyeccion.py.

Salidas:
- reports/e_ron_validacion_detalle.csv: una fila por variable, modelo, serie, origen y año;
- reports/e_ron_validacion_resumen.csv: MAPE y sesgo por variable, modelo, serie y horizonte;
- reports/e_ron_validacion_horizonte.csv: MAPE y mejora contra el baseline por horizonte.
Uso: python src/e_proyecciones_ron/validacion.py  (≈1 min; usa todos los núcleos)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modelos import MODELOS, proyectar
from series import GRUPO_DE, SERIE_MINIS, SERIES, VARIABLES, cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
ORIGENES = list(range(2016, 2025))  # octubre de cada año
ULTIMO_ANIO_REAL = 2025
HORIZONTES = range(0, 5)
PRIMER_ORIGEN_MINIS = 2020


def totales_anuales(real, proyectado, origen):
    """Totales anuales desde el año del origen: el año del origen usa ene–oct reales."""
    real_ene_oct = real[(real.index.year == origen) & (real.index.month <= 10)].sum()
    totales = proyectado.groupby(proyectado.index.year).sum(min_count=1)
    totales.loc[origen] = totales.loc[origen] + real_ene_oct
    return totales


def evaluar_origen(panel, variable, origen):
    datos = panel[variable]
    corte = pd.Timestamp(f"{origen}-10-01")
    ent = datos[datos.index <= corte]
    meses_fut = pd.date_range(corte + pd.offsets.MonthBegin(1), f"{ULTIMO_ANIO_REAL}-12-01",
                              freq="MS")
    real_anual = datos.groupby(datos.index.year).sum()
    filas = []
    for modelo in MODELOS:
        proyectado = proyectar(modelo, ent, meses_fut)
        totales = totales_anuales(datos, proyectado, origen)
        for anio in totales.index:
            h = anio - origen
            if h not in HORIZONTES:
                continue
            for serie in SERIES:
                pred, obs = totales.loc[anio, serie], real_anual.loc[anio, serie]
                if np.isnan(pred):  # minis en el VAR
                    continue
                if serie == SERIE_MINIS and origen < PRIMER_ORIGEN_MINIS:
                    continue
                filas.append({"variable": variable, "modelo": modelo, "serie": serie,
                              "grupo": GRUPO_DE[serie], "origen": origen, "anio": anio,
                              "horizonte": h, "real": obs, "proyectado": pred,
                              "error_pct": (pred / obs - 1) * 100,
                              "score": abs(np.log(pred) - np.log(obs))})
    return filas


def correr_validacion(panel):
    tareas = [(v, o) for v in VARIABLES for o in ORIGENES]
    resultados = Parallel(n_jobs=-1)(delayed(evaluar_origen)(panel, *t) for t in tareas)
    return pd.DataFrame([fila for lista in resultados for fila in lista])


def resumir(detalle):
    detalle = detalle.assign(error_abs=detalle["error_pct"].abs())
    por_serie = (detalle.groupby(["variable", "modelo", "grupo", "serie", "horizonte"])
                 .agg(mape=("error_abs", "mean"), sesgo_pct=("error_pct", "mean"),
                      n_origenes=("origen", "size")).reset_index())
    # Mejora contra el baseline: solo en las series y orígenes que tienen los dos modelos.
    base = detalle[detalle["modelo"] == "baseline"][
        ["variable", "serie", "origen", "anio", "error_abs"]
    ].rename(columns={"error_abs": "error_abs_baseline"})
    pareado = detalle.merge(base, on=["variable", "serie", "origen", "anio"])
    pareado = pareado[pareado["serie"] != SERIE_MINIS]
    por_horizonte = (pareado.groupby(["variable", "modelo", "horizonte"])
                     .agg(mape=("error_abs", "mean"), mape_baseline=("error_abs_baseline", "mean"),
                          sesgo_pct=("error_pct", "mean"), n=("error_abs", "size"))
                     .reset_index())
    por_horizonte["mejora_vs_baseline_pct"] = (1 - por_horizonte["mape"]
                                               / por_horizonte["mape_baseline"]) * 100
    gana = pareado.assign(gana=pareado["error_abs"] < pareado["error_abs_baseline"])
    por_horizonte["gana_al_baseline_pct"] = (gana.groupby(["variable", "modelo", "horizonte"])
                                             ["gana"].mean().to_numpy() * 100)
    return por_serie, por_horizonte


if __name__ == "__main__":
    panel = cargar_panel()
    detalle = correr_validacion(panel)
    por_serie, por_horizonte = resumir(detalle)
    SALIDA.mkdir(exist_ok=True)
    detalle.round(4).to_csv(SALIDA / "e_ron_validacion_detalle.csv", index=False)
    por_serie.round(3).to_csv(SALIDA / "e_ron_validacion_resumen.csv", index=False)
    por_horizonte.round(3).to_csv(SALIDA / "e_ron_validacion_horizonte.csv", index=False)
    pd.set_option("display.width", 220)
    print("MAPE del total anual por horizonte (las 12 series del ron sin minis, litros):")
    print(por_horizonte[por_horizonte["variable"] == "litros"].round(1).to_string(index=False))
    tabla = por_serie[por_serie["variable"] == "litros"].pivot_table(
        index="serie", columns=["horizonte", "modelo"], values="mape")
    print("\nMAPE por serie (litros), horizontes 1 y 4:")
    print(tabla.loc[SERIES, [1, 4]].round(1).to_string())
