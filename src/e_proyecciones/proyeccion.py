"""Parte 3. Proyecciones anuales a 2030: una central con intervalo y dos escenarios.

1. Proyección central: el modelo que dicta la regla de validacion.elegir_central (un
   modelo reemplaza al baseline solo si le gana en promedio en todos los horizontes, con
   todos los cortes y con los de 2020 en adelante). Con los datos actuales ninguno cumple,
   así que la central es el baseline: repetir los últimos 12 meses observados
   (noviembre de 2025 a octubre de 2026).
2. Intervalo conformal al 80%, POR SERIE. Para la serie s y el horizonte h se usan los
   errores de validación del modelo central, e = |log(real / proyectado)| del total
   anual, solo de esa serie (un error por corte: n = 8 a 1 año … 4 a 5 años). Se toma el
   cuantil de orden ⌈(n+1)·0.8⌉/n (con n = 4 es el error máximo) y q no baja con h.
   Intervalo: proyectado × [exp(−q), exp(q)]. Horizonte h = año − 2025; en 2026 solo se
   aplica a noviembre y diciembre. Supuesto: los errores de 2017–2025 se parecen a los de
   2026–2030; con un cambio de tendencia no es cierto del todo, así que es aproximado.
3. Escenarios (sin intervalo; dicen "qué pasa si", no "qué es lo más probable"), con
   ridge_var, que en la práctica es crecer al ritmo promedio del entrenamiento:
   - larga: al ritmo promedio de 2012 a 2026 (pandemia aislada);
   - reciente: al ritmo posterior a enero de 2022.

Salidas:
- data/proyecciones_2030.parquet: serie, anio, escenario (central|larga|reciente), modelo,
  litros, li_80, ls_80 (los límites solo en la central).
- reports/e_proyecciones_anual.csv: historia 2012–2025 y todos los modelos y escenarios.
- reports/e_cuantiles_conformales.csv (por serie y horizonte) y reports/e_coeficientes_var.csv.
Uso: python src/e_proyecciones/proyeccion.py [litros|venta_usd]
"""
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from modelos_proyeccion import ESCENARIOS, MODELOS, anual_proyectado, coeficientes_ridge_var, proyectar
from series import ULTIMO_ANIO_COMPLETO, anual, cargar_series
from validacion import comparar_con_baseline, elegir_central

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
HASTA = "2030-12-01"
NIVEL = 0.80
MODELO_ESCENARIOS = "ridge_var"


def cuantiles_conformales(detalle: pd.DataFrame, modelo: str) -> pd.DataFrame:
    d = detalle[(detalle["modelo"] == modelo) & (detalle["escenario"] == "larga")]
    filas = []
    for (serie, h), grupo in d.groupby(["serie", "horizonte"]):
        scores = np.sort(grupo["error_log"].abs().to_numpy())
        n = len(scores)
        k = ceil((n + 1) * NIVEL)
        filas.append({"serie": serie, "horizonte": h, "n_cortes": n,
                      "q_crudo": scores[k - 1] if k <= n else np.inf})
    q = pd.DataFrame(filas).sort_values(["serie", "horizonte"])
    q["q"] = q.groupby("serie")["q_crudo"].cummax()
    q["ancho_pct"] = (np.exp(q["q"]) - 1) * 100
    return q


def proyectar_todo(tabla: pd.DataFrame) -> pd.DataFrame:
    corte = tabla.index.max()
    filas = []
    for escenario in ESCENARIOS:
        for modelo in MODELOS:
            pred = proyectar(modelo, tabla, corte, HASTA, escenario)
            a = anual_proyectado(tabla, pred, corte)
            parte_proy = pred.groupby(pred.index.year).sum()  # lo que es proyección
            for anio in a.index:
                for serie in tabla.columns:
                    filas.append({"serie": serie, "anio": anio, "escenario": escenario,
                                  "modelo": modelo, "valor": a.loc[anio, serie],
                                  "proyectado_meses": parte_proy.loc[anio, serie]})
    return pd.DataFrame(filas)


def agregar_intervalos(proy: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
    proy = proy.copy()
    h = (proy["anio"] - ULTIMO_ANIO_COMPLETO).clip(upper=q["horizonte"].max())
    qv = pd.Series(list(zip(proy["serie"], h))).map(q.set_index(["serie", "horizonte"])["q"]).to_numpy()
    real = proy["valor"] - proy["proyectado_meses"]  # meses reales (solo en 2026)
    proy["li_80"] = real + proy["proyectado_meses"] * np.exp(-qv)
    proy["ls_80"] = real + proy["proyectado_meses"] * np.exp(qv)
    return proy


def tabla_final(proy: pd.DataFrame, central: str) -> pd.DataFrame:
    """Central (con intervalo) y los dos escenarios (sin intervalo)."""
    c = proy[(proy["modelo"] == central) & (proy["escenario"] == "larga")].assign(escenario="central")
    e = proy[proy["modelo"] == MODELO_ESCENARIOS].assign(li_80=np.nan, ls_80=np.nan)
    return pd.concat([c, e], ignore_index=True)


if __name__ == "__main__":
    variable = sys.argv[1] if len(sys.argv) > 1 else "litros"
    sufijo = "" if variable == "litros" else f"_{variable}"
    tabla = cargar_series(variable)
    detalle = pd.read_csv(REPORTES / f"e_validacion_detalle{sufijo}.csv")
    central = elegir_central(comparar_con_baseline(detalle))
    q = cuantiles_conformales(detalle, central)

    proy = proyectar_todo(tabla)
    final = tabla_final(agregar_intervalos(proy, q), central)
    historia = anual(tabla).loc[:ULTIMO_ANIO_COMPLETO].stack().rename("valor").reset_index()
    historia.columns = ["anio", "serie", "valor"]
    historia = historia.assign(escenario="real", modelo="real")
    otros = proy.assign(escenario=proy["escenario"].map({"larga": "modelo_larga", "reciente": "modelo_reciente"}))
    completo = pd.concat([historia, final, otros], ignore_index=True).drop(columns="proyectado_meses")
    completo.to_csv(REPORTES / f"e_proyecciones_anual{sufijo}.csv", index=False)
    q.to_csv(REPORTES / f"e_cuantiles_conformales{sufijo}.csv", index=False)
    coeficientes_ridge_var(tabla, tabla.index.max()).to_csv(REPORTES / f"e_coeficientes_var{sufijo}.csv")

    if variable == "litros":
        contrato = final.rename(columns={"valor": "litros"})
        contrato = contrato[["serie", "anio", "escenario", "modelo", "litros", "li_80", "ls_80"]]
        contrato.to_parquet(RAIZ / "data" / "proyecciones_2030.parquet", index=False)

    print(f"Proyección central: {central}; escenarios: {MODELO_ESCENARIOS}")
    print("\nCuantiles conformales al 80% por serie (± %):")
    print(q.pivot_table(index="horizonte", columns="serie", values="ancho_pct").round(1).to_string())
    base = anual(tabla).loc[ULTIMO_ANIO_COMPLETO]
    f = final.copy()
    f["cambio_vs_2025_pct"] = (f["valor"] / f["serie"].map(base) - 1) * 100
    for col in ["valor", "li_80", "ls_80"]:
        f[col] = f[col] / 1e3
    print(f"\n{variable} (miles):")
    print(f[f["anio"].isin([2026, 2027, 2030])][["escenario", "serie", "anio", "valor", "li_80", "ls_80",
                                                 "cambio_vs_2025_pct"]].round(1).to_string(index=False))
