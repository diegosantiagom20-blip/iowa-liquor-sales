"""Parte 3. Validación temporal en la misma posición que la proyección real (0 a 3 años).

La proyección real parte de octubre de 2026 (el último mes con datos) y llega a 2029. La
validación reproduce esa situación: para cada año de corte T se entrena con los meses hasta
OCTUBRE de T y se proyectan
- el cierre de T (enero–octubre reales + noviembre–diciembre proyectados): horizonte 0;
- los años T+1, T+2 y T+3 ya conocidos (hasta 2025): horizontes 1 a 3.
Así, 2026 se valida como horizonte 0 y 2027, 2028 y 2029 como horizontes 1, 2 y 3.

- Escenario "larga": cortes de octubre de 2017 a octubre de 2024 (8 cortes a 0 y 1 año,
  7 a 2 años y 6 a 3 años).
- Escenario "reciente": solo cortes de 2023 y 2024; antes casi no hay meses después del
  quiebre de 2022 para estimarlo.

Por serie, modelo, horizonte y corte se guarda el error del total anual:
- error_pct = (proyectado / real − 1) × 100;
- error_log = log(real / proyectado), que se usa para los intervalos conformales.

Salidas:
- reports/e_validacion_detalle_<variable>.csv: una fila por serie × modelo × escenario × corte × horizonte.
- reports/e_validacion_resumen_<variable>.csv: por modelo, escenario, horizonte (y serie), el MAPE,
  el sesgo, el número de errores y la mejora contra el baseline (1 − MAPE / MAPE_ingenuo).
- reports/e_validacion_vs_baseline_<variable>.csv: mejora contra el baseline con el corte como
  unidad (las 4 series no son independientes), con todos los cortes y desde 2020.
Uso: python src/e_proyecciones/validacion.py [venta_usd] [litros]  (sin argumentos: las dos)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modelos_proyeccion import MODELOS, anual_proyectado, proyectar
from series import ULTIMO_ANIO_COMPLETO, anual, cargar_series, sufijo, variables_de_argv

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
CORTES = {"larga": list(range(2017, 2025)), "reciente": [2023, 2024]}
HORIZONTE_MAX = 3
MES_CORTE = 10  # el dato real termina en octubre de 2026: los cortes de validación también


def fecha_corte(anio: int) -> pd.Timestamp:
    return pd.Timestamp(year=anio, month=MES_CORTE, day=1)


def evaluar_corte(tabla, real_anual, modelo, escenario, anio_corte):
    corte = fecha_corte(anio_corte)
    ultimo = min(anio_corte + HORIZONTE_MAX, ULTIMO_ANIO_COMPLETO)
    pred = proyectar(modelo, tabla, corte, f"{ultimo}-12-01", escenario)
    anual_pred = anual_proyectado(tabla, pred, corte)
    filas = []
    for anio in anual_pred.index:
        for serie in tabla.columns:
            p, r = anual_pred.loc[anio, serie], real_anual.loc[anio, serie]
            filas.append({
                "serie": serie, "modelo": modelo, "escenario": escenario,
                "anio_corte": anio_corte, "horizonte": anio - anio_corte, "anio": anio,
                "real": r, "proyectado": p,
                "error_pct": (p / r - 1) * 100, "error_log": np.log(r / p),
            })
    return filas


def resumir(detalle: pd.DataFrame, por: list) -> pd.DataFrame:
    detalle = detalle.assign(ape=detalle["error_pct"].abs())
    res = detalle.groupby(por + ["modelo"]).agg(
        mape=("ape", "mean"), mape_de=("ape", "std"),
        sesgo_pct=("error_pct", "mean"), n=("ape", "size"),
    ).reset_index()
    base = res[res["modelo"] == "ingenuo"].set_index(por)["mape"].rename("mape_ingenuo")
    res = res.join(base, on=por)
    res["mejora_vs_ingenuo_pct"] = (1 - res["mape"] / res["mape_ingenuo"]) * 100
    return res.drop(columns="mape_ingenuo")


def validar(variable: str = "venta_usd") -> tuple[pd.DataFrame, pd.DataFrame]:
    tabla = cargar_series(variable)
    real_anual = anual(tabla)
    tareas = [(m, e, c) for e, cortes in CORTES.items() for m in MODELOS for c in cortes]
    resultados = Parallel(n_jobs=-1)(
        delayed(evaluar_corte)(tabla, real_anual, m, e, c) for m, e, c in tareas
    )
    detalle = pd.DataFrame([f for filas in resultados for f in filas])
    detalle = detalle.sort_values(["escenario", "modelo", "serie", "anio_corte", "horizonte"])
    resumen = pd.concat([
        resumir(detalle, ["escenario", "horizonte"]).assign(serie="(las 4)"),
        resumir(detalle, ["escenario", "horizonte", "serie"]),
    ], ignore_index=True)
    return detalle, resumen


def comparar_con_baseline(detalle: pd.DataFrame) -> pd.DataFrame:
    """Mejora de cada modelo contra el baseline, por horizonte, con el CORTE como unidad.

    Las 4 series no son datos independientes (el mercado contiene a las otras tres y sus
    errores se mueven juntos), así que primero se promedia el error de las 4 series en cada
    corte y luego se compara entre cortes. mejora_pts = APE del baseline − APE del modelo
    (positivo: el modelo se equivoca menos). Se reporta con todos los cortes y solo con los
    de 2020 en adelante (los que ya ven el cambio de tendencia).
    """
    d = detalle[detalle["escenario"] == "larga"].assign(ape=detalle["error_pct"].abs())
    por_corte = d.groupby(["modelo", "horizonte", "anio_corte"])["ape"].mean().unstack("modelo")
    filas = []
    for periodo, desde in [("todos los cortes", 0), ("cortes de 2020 en adelante", 2020)]:
        sub = por_corte[por_corte.index.get_level_values("anio_corte") >= desde]
        for modelo in [m for m in sub.columns if m != "ingenuo"]:
            mejora = (sub["ingenuo"] - sub[modelo]).groupby(level="horizonte")
            filas += [{"periodo": periodo, "modelo": modelo, "horizonte": h,
                       "n_cortes": len(g), "mejora_pts": g.mean(), "mejora_de": g.std(),
                       "cortes_que_gana_pct": (g > 0).mean() * 100} for h, g in mejora]
    return pd.DataFrame(filas)


def elegir_central(comparacion: pd.DataFrame) -> str:
    """Regla fijada de antemano: un modelo reemplaza al baseline solo si mejora en promedio
    en TODOS los horizontes de 1 a 3 años, tanto con todos los cortes como con los de 2020 en
    adelante. Entre los que cumplan, el de mayor mejora promedio. Si ninguno cumple, el
    baseline. (El horizonte 0, el cierre del año en curso, no cuenta: casi todo es dato real.)"""
    comparacion = comparacion[comparacion["horizonte"] >= 1]
    ok = comparacion.groupby("modelo")["mejora_pts"].min() > 0
    candidatos = ok[ok].index
    if len(candidatos) == 0:
        return "ingenuo"
    c = comparacion[comparacion["modelo"].isin(candidatos)]
    return c.groupby("modelo")["mejora_pts"].mean().idxmax()


if __name__ == "__main__":
    for variable in variables_de_argv(sys.argv):
        suf = sufijo(variable)
        detalle, resumen = validar(variable)
        comparacion = comparar_con_baseline(detalle)
        detalle.to_csv(SALIDA / f"e_validacion_detalle{suf}.csv", index=False)
        resumen.to_csv(SALIDA / f"e_validacion_resumen{suf}.csv", index=False)
        comparacion.to_csv(SALIDA / f"e_validacion_vs_baseline{suf}.csv", index=False)
        tabla = resumen[resumen["serie"] == "(las 4)"].pivot_table(
            index=["escenario", "horizonte"], columns="modelo", values="mape")
        print(f"\n===== {variable} =====")
        print("MAPE del total anual (%), las 4 series juntas:")
        print(tabla.round(2).to_string())
        print("\nMejora contra el baseline en puntos de MAPE (promedio entre cortes ± desv. est.):")
        c = comparacion.assign(txt=comparacion["mejora_pts"].map("{:+.1f}".format) + " ± "
                               + comparacion["mejora_de"].map("{:.1f}".format))
        print(c.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt",
                            aggfunc="first").to_string())
        print(f"\nProyección central ({variable}): {elegir_central(comparacion)}")
