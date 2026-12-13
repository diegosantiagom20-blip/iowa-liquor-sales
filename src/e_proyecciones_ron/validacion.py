"""Parte 3 (ron). Validación temporal en la misma posición que la proyección real (0 a 3 años).

Misma validación que la parte de Ramsés (src/e_proyecciones/validacion.py), para que las dos
tablas se lean igual. La proyección real parte de octubre de 2026 (el último mes con datos) y
llega a 2029. La validación repite esa situación en el pasado:

- Corte: octubre del año T, para T = 2017, …, 2024. Se entrena solo con los meses hasta
  octubre de T (los modelos no ven nada posterior).
- Se proyecta de noviembre de T a diciembre de 2025 y se arma el total de cada año:
  * año T (horizonte 0): enero–octubre reales + noviembre–diciembre proyectados, igual que
    2026 en la proyección real;
  * años T+1 … T+3 (horizontes 1 a 3): los 12 meses proyectados. 2029 es el horizonte 3.
- Cortes por horizonte: 8 (h = 0 y 1), 7 (h = 2) y 6 (h = 3).
- tendencia_reciente (quiebre en enero de 2022) solo se valida con cortes de 2023 y 2024, como
  el escenario reciente de Ramsés: antes casi no hay meses después del quiebre.
- Minis: su cambio de registro de agosto de 2019 no se puede anticipar desde un corte
  anterior, así que solo se validan con cortes desde 2020. Además, las métricas agregadas
  (y los intervalos conformales) no los incluyen: son 0.2% de los litros del ron y su error,
  de otra escala, dominaría el promedio.

Métricas, por variable, modelo, serie y horizonte, sobre el total anual:
- error % = proyectado / real − 1 (con signo: positivo = sobreestimó);
- MAPE = promedio del error % absoluto;
- score = |log(proyectado) − log(real)| (el error_log de Ramsés en valor absoluto), para los
  intervalos conformales de proyeccion.py.

La comparación contra el baseline usa el CORTE como unidad, igual que Ramsés: las 12 series no
son independientes (el ron contiene a sus líneas, formatos y marcas), así que en cada corte se
promedia el error de las 12 y la dispersión se mide entre cortes. Se reporta con todos los
cortes y con los de 2020 en adelante. La regla para la central (elegir_central) es la misma.

Salidas:
- reports/e_ron_validacion_detalle.csv: una fila por variable, modelo, serie, corte y año;
- reports/e_ron_validacion_resumen.csv: MAPE y sesgo por variable, modelo, serie y horizonte;
- reports/e_ron_validacion_horizonte.csv: MAPE y mejora contra el baseline por horizonte;
- reports/e_ron_validacion_vs_baseline.csv: mejora contra el baseline con el corte como
  unidad (mismas columnas que reports/e_validacion_vs_baseline.csv de Ramsés, más variable).
Uso: python src/e_proyecciones_ron/validacion.py  (≈1 min; usa todos los núcleos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modelos import MODELOS, proyectar
from series import GRUPO_DE, SERIE_MINIS, SERIES, VARIABLES, cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
ORIGENES = list(range(2017, 2025))  # octubre de cada año, como CORTES["larga"] de Ramsés
ORIGENES_QUIEBRE = [2023, 2024]  # como CORTES["reciente"] de Ramsés
MODELOS_QUIEBRE = ["tendencia_reciente"]
ULTIMO_ANIO_REAL = 2025
HORIZONTES = range(0, 4)
PRIMER_ORIGEN_MINIS = 2020
DESDE_2020 = 2020


def modelos_del_origen(origen, modelos=MODELOS):
    """Los modelos que se validan desde ese corte (el quiebre de 2022 solo desde 2023)."""
    return [m for m in modelos if m not in MODELOS_QUIEBRE or origen in ORIGENES_QUIEBRE]


def totales_anuales(real, proyectado, origen):
    """Totales anuales desde el año del origen: el año del origen usa ene–oct reales."""
    real_ene_oct = real[(real.index.year == origen) & (real.index.month <= 10)].sum()
    totales = proyectado.groupby(proyectado.index.year).sum(min_count=1)
    totales.loc[origen] = totales.loc[origen] + real_ene_oct
    return totales


def evaluar_origen(panel, variable, origen, modelos=None):
    datos = panel[variable]
    corte = pd.Timestamp(f"{origen}-10-01")
    ent = datos[datos.index <= corte]
    ultimo = min(origen + max(HORIZONTES), ULTIMO_ANIO_REAL)
    meses_fut = pd.date_range(corte + pd.offsets.MonthBegin(1), f"{ultimo}-12-01", freq="MS")
    real_anual = datos.groupby(datos.index.year).sum()
    filas = []
    for modelo in modelos_del_origen(origen, MODELOS if modelos is None else modelos):
        proyectado = proyectar(modelo, ent, meses_fut)
        totales = totales_anuales(datos, proyectado, origen)
        for anio in totales.index:
            h = anio - origen
            if h not in HORIZONTES:
                continue
            for serie in SERIES:
                pred, obs = totales.loc[anio, serie], real_anual.loc[anio, serie]
                if serie == SERIE_MINIS and origen < PRIMER_ORIGEN_MINIS:
                    continue
                if not np.isfinite(pred):  # minis sin meses suficientes (ridge_var, ensamble)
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
    pareado = pareado.assign(gana=pareado["error_abs"] < pareado["error_abs_baseline"])
    por_horizonte = (pareado.groupby(["variable", "modelo", "horizonte"])
                     .agg(mape=("error_abs", "mean"), mape_baseline=("error_abs_baseline", "mean"),
                          sesgo_pct=("error_pct", "mean"), n=("error_abs", "size"),
                          gana_al_baseline_pct=("gana", "mean"))
                     .reset_index())
    por_horizonte["mejora_vs_baseline_pct"] = (1 - por_horizonte["mape"]
                                               / por_horizonte["mape_baseline"]) * 100
    por_horizonte["gana_al_baseline_pct"] *= 100
    return por_serie, por_horizonte


def comparar_con_baseline(detalle):
    """Mejora de cada modelo contra el baseline, por variable y horizonte, con el CORTE como
    unidad (como validacion.comparar_con_baseline de Ramsés).

    En cada corte se promedia el error absoluto de las 12 series sin minis, y mejora_pts =
    APE del baseline − APE del modelo (positivo: el modelo se equivoca menos). Se reporta con
    todos los cortes y con los de 2020 en adelante (los que ya ven el cambio de tendencia).
    """
    d = detalle[detalle["serie"] != SERIE_MINIS].assign(ape=detalle["error_pct"].abs())
    por_corte = (d.groupby(["variable", "modelo", "horizonte", "origen"])["ape"].mean()
                 .unstack("modelo"))
    filas = []
    for periodo, desde in [("todos los cortes", 0), ("cortes de 2020 en adelante", DESDE_2020)]:
        sub = por_corte[por_corte.index.get_level_values("origen") >= desde]
        for modelo in [m for m in sub.columns if m != "baseline"]:
            dif = (sub["baseline"] - sub[modelo]).dropna()
            for (variable, h), g in dif.groupby(level=["variable", "horizonte"]):
                filas.append({"variable": variable, "periodo": periodo, "modelo": modelo,
                              "horizonte": h, "n_cortes": len(g), "mejora_pts": g.mean(),
                              "mejora_de": g.std(), "cortes_que_gana_pct": (g > 0).mean() * 100})
    return pd.DataFrame(filas)


def elegir_central(comparacion, variable="litros"):
    """La regla de Ramsés (validacion.elegir_central), fijada de antemano: un modelo reemplaza
    al baseline solo si mejora en promedio en TODOS los horizontes de 1 a 3 años, tanto con
    todos los cortes como con los de 2020 en adelante. Entre los que cumplan, el de mayor
    mejora promedio. Si ninguno cumple, el baseline. El horizonte 0 no cuenta (casi todo es
    dato real). Los modelos que no tienen los 3 horizontes en los dos periodos (el quiebre de
    2022, validado solo con 2 cortes) no pueden reemplazarlo."""
    c = comparacion[(comparacion["variable"] == variable) & (comparacion["horizonte"] >= 1)]
    completos = c.groupby("modelo").size() == 2 * (max(HORIZONTES))
    c = c[c["modelo"].isin(completos[completos].index)]
    ok = c.groupby("modelo")["mejora_pts"].min() > 0
    candidatos = ok[ok].index
    if len(candidatos) == 0:
        return "baseline"
    c = c[c["modelo"].isin(candidatos)]
    return c.groupby("modelo")["mejora_pts"].mean().idxmax()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
    panel = cargar_panel()
    detalle = correr_validacion(panel)
    por_serie, por_horizonte = resumir(detalle)
    comparacion = comparar_con_baseline(detalle)
    SALIDA.mkdir(exist_ok=True)
    detalle.round(4).to_csv(SALIDA / "e_ron_validacion_detalle.csv", index=False)
    por_serie.round(3).to_csv(SALIDA / "e_ron_validacion_resumen.csv", index=False)
    por_horizonte.round(3).to_csv(SALIDA / "e_ron_validacion_horizonte.csv", index=False)
    comparacion.round(3).to_csv(SALIDA / "e_ron_validacion_vs_baseline.csv", index=False)
    pd.set_option("display.width", 220)
    for variable in VARIABLES:
        print(f"\nMAPE del total anual por horizonte (12 series sin minis, {variable}):")
        print(por_horizonte[por_horizonte["variable"] == variable]
              .pivot(index="horizonte", columns="modelo", values="mape").round(2).to_string())
        c = comparacion[comparacion["variable"] == variable]
        c = c.assign(txt=c["mejora_pts"].map("{:+.1f}".format) + " ± "
                     + c["mejora_de"].map("{:.1f}".format))
        print(f"\nMejora contra el baseline en puntos de MAPE, corte como unidad ({variable}):")
        print(c.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt",
                            aggfunc="first").to_string())
        print(f"Proyección central ({variable}): {elegir_central(comparacion, variable)}")
