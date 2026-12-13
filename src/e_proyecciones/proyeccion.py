"""Parte 3. Proyecciones anuales a 2030 con intervalos conformales.

1. Lee la validación (reports/e_validacion_*.csv; correr antes validacion.py) y toma el
   modelo con menor MAPE promedio a 1, 3 y 5 años (escenario larga).
2. Reentrena cada modelo con todos los meses hasta octubre de 2026 y proyecta de
   noviembre de 2026 a diciembre de 2030, en los dos escenarios (larga y reciente).
   2026 = enero–octubre reales + noviembre–diciembre proyectados.
3. Intervalo conformal al 80%: con los errores de validación del modelo elegido,
   e = |log(real / proyectado)| del total anual, juntando las 4 series, se toma por
   horizonte h el cuantil de orden ⌈(n+1)·0.8⌉/n (notebook 18 del curso). El intervalo es
   proyectado × [exp(−q_h), exp(q_h)]. Se fuerza que q_h no baje con h (el intervalo se
   abre cada año). Horizonte: h = año − 2025 (2027 es h=2 porque el último año completo
   es 2025). En 2026 el intervalo solo se aplica a los 2 meses proyectados.
   Supuesto: los errores de 2017–2025 son intercambiables con los de 2026–2030. Con
   tendencia y quiebres no es cierto del todo: el intervalo es aproximado.
   El escenario reciente usa los mismos q_h (no hay cortes para validarlo a 3–5 años).

Salidas:
- data/proyecciones_2030.parquet: serie, anio, escenario, modelo, litros, li_80, ls_80
  (solo el modelo elegido; contrato de PLAN.md §3, parte 3).
- reports/e_proyecciones_anual.csv: todos los modelos, con la historia 2012–2025.
- reports/e_cuantiles_conformales.csv y reports/e_coeficientes_var.csv.
Uso: python src/e_proyecciones/proyeccion.py [litros|venta_usd]
"""
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from modelos_proyeccion import ESCENARIOS, MODELOS, anual_proyectado, coeficientes_ridge_var, proyectar
from series import ULTIMO_ANIO_COMPLETO, anual, cargar_series
from validacion import elegir_modelo

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
HASTA = "2030-12-01"
NIVEL = 0.80


def cuantiles_conformales(detalle: pd.DataFrame, modelo: str) -> pd.DataFrame:
    d = detalle[(detalle["modelo"] == modelo) & (detalle["escenario"] == "larga")]
    filas = []
    for h, grupo in d.groupby("horizonte"):
        scores = np.sort(grupo["error_log"].abs().to_numpy())
        n = len(scores)
        k = ceil((n + 1) * NIVEL)
        q = scores[k - 1] if k <= n else np.inf
        filas.append({"horizonte": h, "n": n, "q_crudo": q})
    q = pd.DataFrame(filas)
    q["q"] = q["q_crudo"].cummax()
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
    qh = q.set_index("horizonte")["q"]
    h = (proy["anio"] - ULTIMO_ANIO_COMPLETO).clip(upper=qh.index.max())
    qv = h.map(qh).to_numpy()
    real = proy["valor"] - proy["proyectado_meses"]  # meses reales (solo en 2026)
    proy["li_80"] = real + proy["proyectado_meses"] * np.exp(-qv)
    proy["ls_80"] = real + proy["proyectado_meses"] * np.exp(qv)
    return proy


if __name__ == "__main__":
    variable = sys.argv[1] if len(sys.argv) > 1 else "litros"
    sufijo = "" if variable == "litros" else f"_{variable}"
    tabla = cargar_series(variable)
    detalle = pd.read_csv(REPORTES / f"e_validacion_detalle{sufijo}.csv")
    resumen = pd.read_csv(REPORTES / f"e_validacion_resumen{sufijo}.csv")
    elegido = elegir_modelo(resumen)
    q = cuantiles_conformales(detalle, elegido)

    proy = agregar_intervalos(proyectar_todo(tabla), q)
    historia = anual(tabla).loc[:ULTIMO_ANIO_COMPLETO].stack().rename("valor").reset_index()
    historia.columns = ["anio", "serie", "valor"]
    historia = historia.assign(escenario="real", modelo="real")
    completo = pd.concat([historia, proy.drop(columns="proyectado_meses")], ignore_index=True)
    completo.to_csv(REPORTES / f"e_proyecciones_anual{sufijo}.csv", index=False)
    q.to_csv(REPORTES / f"e_cuantiles_conformales{sufijo}.csv", index=False)
    coeficientes_ridge_var(tabla, tabla.index.max()).to_csv(
        REPORTES / f"e_coeficientes_var{sufijo}.csv")

    if variable == "litros":
        contrato = proy[proy["modelo"] == elegido].rename(columns={"valor": "litros"})
        contrato = contrato[["serie", "anio", "escenario", "modelo", "litros", "li_80", "ls_80"]]
        contrato.to_parquet(RAIZ / "data" / "proyecciones_2030.parquet", index=False)

    print(f"Modelo elegido: {elegido}")
    print("\nCuantiles conformales (80%, las 4 series juntas):")
    print(q.round(4).to_string(index=False))
    base = anual(tabla).loc[ULTIMO_ANIO_COMPLETO]
    sel = proy[(proy["modelo"] == elegido)].copy()
    sel["cambio_vs_2025_pct"] = (sel["valor"] / sel["serie"].map(base) - 1) * 100
    print(f"\n{variable} (miles), modelo {elegido}:")
    print(sel.assign(valor=sel["valor"] / 1e3, li_80=sel["li_80"] / 1e3, ls_80=sel["ls_80"] / 1e3)
          [["escenario", "serie", "anio", "valor", "li_80", "ls_80", "cambio_vs_2025_pct"]]
          .round(1).to_string(index=False))
