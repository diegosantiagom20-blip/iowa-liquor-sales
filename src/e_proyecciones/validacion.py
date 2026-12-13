"""Parte 3. Validación temporal al mismo horizonte que se proyecta (1 a 5 años adelante).

Origen móvil anual: para cada año de corte T se entrena con los meses hasta diciembre de T
y se proyectan los años T+1 … T+5 que ya se conocen (hasta 2025). Así, el error a 5 años
sale de cortes en 2017–2020; el de 1 año, de cortes en 2017–2024.

- Escenario "larga": cortes 2017 a 2024 (el primero deja 6 años de entrenamiento).
- Escenario "reciente": solo cortes 2023 y 2024; antes no hay meses después del quiebre
  de 2022 para estimarlo. Con eso solo hay errores a 1 y 2 años.

Por serie, modelo, horizonte y corte se guarda el error del total anual:
- error_pct = (proyectado / real − 1) × 100;
- error_log = log(real / proyectado), que se usa para los intervalos conformales.

Salidas:
- reports/e_validacion_detalle.csv: una fila por serie × modelo × escenario × corte × horizonte.
- reports/e_validacion_resumen.csv: por modelo, escenario, horizonte (y serie), el MAPE,
  el sesgo, el número de cortes y la mejora contra el baseline (1 − MAPE / MAPE_ingenuo).
Uso: python src/e_proyecciones/validacion.py [litros|venta_usd]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from modelos_proyeccion import MODELOS, anual_proyectado, proyectar
from series import ULTIMO_ANIO_COMPLETO, anual, cargar_series

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
CORTES = {"larga": list(range(2017, 2025)), "reciente": [2023, 2024]}
HORIZONTE_MAX = 5


def evaluar_corte(tabla, real_anual, modelo, escenario, anio_corte):
    corte = pd.Timestamp(f"{anio_corte}-12-01")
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


def validar(variable: str = "litros") -> tuple[pd.DataFrame, pd.DataFrame]:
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


def elegir_modelo(resumen: pd.DataFrame) -> str:
    """El de menor MAPE promedio a 1, 3 y 5 años, escenario larga, juntando las 4 series."""
    r = resumen[(resumen["escenario"] == "larga") & (resumen["serie"] == "(las 4)")
                & resumen["horizonte"].isin([1, 3, 5])]
    r = r[r["modelo"] != "ingenuo"]
    return r.groupby("modelo")["mape"].mean().idxmin()


if __name__ == "__main__":
    variable = sys.argv[1] if len(sys.argv) > 1 else "litros"
    sufijo = "" if variable == "litros" else f"_{variable}"
    detalle, resumen = validar(variable)
    detalle.to_csv(SALIDA / f"e_validacion_detalle{sufijo}.csv", index=False)
    resumen.to_csv(SALIDA / f"e_validacion_resumen{sufijo}.csv", index=False)
    tabla = resumen[resumen["serie"] == "(las 4)"].pivot_table(
        index=["escenario", "horizonte"], columns="modelo", values="mape")
    print(f"MAPE del total anual (%), las 4 series juntas — {variable}")
    print(tabla.round(2).to_string())
    print("\nMejora contra repetir el último año (%):")
    print(resumen[resumen["serie"] == "(las 4)"].pivot_table(
        index=["escenario", "horizonte"], columns="modelo",
        values="mejora_vs_ingenuo_pct").round(1).to_string())
    print(f"\nModelo elegido (menor MAPE promedio a 1, 3 y 5 años): {elegir_modelo(resumen)}")
