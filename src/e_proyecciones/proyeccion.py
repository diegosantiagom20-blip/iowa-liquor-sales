"""Parte 3. Proyecciones anuales a 2029: una central con intervalo y dos escenarios.

Horizonte: el cierre de 2026 y los 3 años siguientes (2027–2029). El dato real llega a
octubre de 2026. Variable principal: dólares (venta_usd); litros como vista alternativa.
Se corre la misma receta para las dos y la regla de validación elige la central de cada una
(hoy: en dólares, el promedio baseline + ridge_var; en litros, el baseline).

1. Proyección central: el modelo que dicta la regla de validacion.elegir_central (un
   modelo reemplaza al baseline solo si le gana en promedio en todos los horizontes de 1 a
   3 años, con todos los cortes y con los de 2020 en adelante). Con los datos actuales:
   - dólares: el promedio de baseline y ridge_var ("ensamble");
   - litros: ninguno cumple, así que es el baseline, repetir los últimos 12 meses
     observados (noviembre de 2025 a octubre de 2026).
2. Intervalo conformal al 80%, POR SERIE. La validación se hace con cortes en octubre,
   igual que la proyección real, así que el horizonte h = año − 2026 tiene sus propios
   errores: 2026 es h = 0 (cierre del año), 2027 es h = 1, …, 2029 es h = 3. Para la serie s
   y el horizonte h se usan los errores del modelo central, e = |log(real / proyectado)|
   del total anual, solo de esa serie (un error por corte: n = 8 a 0 y 1 año … 6 a 3
   años). Se toma el cuantil de orden ⌈(n+1)·0.8⌉/n y q no baja con h. Intervalo:
   proyectado × [exp(−q), exp(q)]. Supuesto: los errores de 2017–2025 se parecen a los de
   2026–2029; con un cambio de tendencia no es cierto del todo, así que es aproximado.
3. Escenarios (sin intervalo; dicen "qué pasa si", no "qué es lo más probable"), con
   ridge_var, que en la práctica es crecer al ritmo promedio del entrenamiento:
   - larga: al ritmo promedio de 2012 a 2026 (pandemia aislada);
   - reciente: al ritmo posterior a enero de 2022.

Salidas:
- data/proyecciones_2029.parquet: serie, anio, variable (venta_usd|litros), escenario
  (central|larga|reciente), modelo, valor, li_80, ls_80 (los límites solo en la central).
  Solo se escribe cuando se corren las dos variables.
- reports/e_proyecciones_anual_<variable>.csv: historia 2012–2025 y todos los modelos y escenarios.
- reports/e_cuantiles_conformales_<variable>.csv y reports/e_coeficientes_var_<variable>.csv.
Uso: python src/e_proyecciones/proyeccion.py [venta_usd] [litros]  (sin argumentos: las dos)
"""
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from modelos_proyeccion import ESCENARIOS, MODELOS, anual_proyectado, coeficientes_ridge_var, proyectar
from series import ULTIMO_ANIO_COMPLETO, VARIABLES, anual, cargar_series, sufijo, variables_de_argv
from validacion import comparar_con_baseline, elegir_central

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
HASTA = "2029-12-01"
ANIO_CORTE = 2026  # el último dato es octubre de 2026
NIVEL = 0.80
MODELO_ESCENARIOS = "ridge_var"
COLUMNAS_CONTRATO = ["serie", "anio", "variable", "escenario", "modelo", "valor", "li_80", "ls_80"]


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
    # El error de validación es el del total anual (en el horizonte 0 incluye los meses
    # reales), así que el intervalo se aplica al total.
    h = proy["anio"] - ANIO_CORTE
    qv = pd.Series(list(zip(proy["serie"], h))).map(q.set_index(["serie", "horizonte"])["q"]).to_numpy()
    proy["li_80"] = proy["valor"] * np.exp(-qv)
    proy["ls_80"] = proy["valor"] * np.exp(qv)
    return proy


def tabla_final(proy: pd.DataFrame, central: str) -> pd.DataFrame:
    """Central (con intervalo) y los dos escenarios (sin intervalo)."""
    c = proy[(proy["modelo"] == central) & (proy["escenario"] == "larga")].assign(escenario="central")
    e = proy[proy["modelo"] == MODELO_ESCENARIOS].assign(li_80=np.nan, ls_80=np.nan)
    return pd.concat([c, e], ignore_index=True)


def proyectar_variable(variable: str) -> pd.DataFrame:
    """Proyección central + escenarios de una variable; escribe sus CSV y devuelve la tabla final."""
    suf = sufijo(variable)
    tabla = cargar_series(variable)
    detalle = pd.read_csv(REPORTES / f"e_validacion_detalle{suf}.csv")
    central = elegir_central(comparar_con_baseline(detalle))
    q = cuantiles_conformales(detalle, central)

    proy = proyectar_todo(tabla)
    final = tabla_final(agregar_intervalos(proy, q), central)
    historia = anual(tabla).loc[:ULTIMO_ANIO_COMPLETO].stack().rename("valor").reset_index()
    historia.columns = ["anio", "serie", "valor"]
    historia = historia.assign(escenario="real", modelo="real")
    otros = proy.assign(escenario=proy["escenario"].map({"larga": "modelo_larga", "reciente": "modelo_reciente"}))
    completo = pd.concat([historia, final, otros], ignore_index=True).drop(columns="proyectado_meses")
    completo.to_csv(REPORTES / f"e_proyecciones_anual{suf}.csv", index=False)
    q.to_csv(REPORTES / f"e_cuantiles_conformales{suf}.csv", index=False)
    coeficientes_ridge_var(tabla, tabla.index.max()).to_csv(REPORTES / f"e_coeficientes_var{suf}.csv")

    print(f"\n===== {variable} =====")
    print(f"Proyección central: {central}; escenarios: {MODELO_ESCENARIOS}")
    print("Cuantiles conformales al 80% por serie (± %):")
    print(q.pivot_table(index="horizonte", columns="serie", values="ancho_pct").round(1).to_string())
    base = anual(tabla).loc[ULTIMO_ANIO_COMPLETO]
    f = final.copy()
    f["cambio_vs_2025_pct"] = (f["valor"] / f["serie"].map(base) - 1) * 100
    for col in ["valor", "li_80", "ls_80"]:
        f[col] = f[col] / 1e6
    print(f"{variable} (millones):")
    print(f[f["anio"].isin([2026, 2027, 2029])][["escenario", "serie", "anio", "valor", "li_80", "ls_80",
                                                 "cambio_vs_2025_pct"]].round(2).to_string(index=False))
    return final.drop(columns="proyectado_meses").assign(variable=variable)


if __name__ == "__main__":
    finales = [proyectar_variable(v) for v in variables_de_argv(sys.argv)]
    ruta = RAIZ / "data" / "proyecciones_2029.parquet"
    if len(finales) == len(VARIABLES):  # el contrato solo se escribe con las dos variables
        contrato = pd.concat(finales, ignore_index=True)[COLUMNAS_CONTRATO]
        contrato.to_parquet(ruta, index=False)
        print(f"\nEscrito {ruta.relative_to(RAIZ)} ({len(contrato)} filas)")
