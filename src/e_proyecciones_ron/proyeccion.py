"""Parte 3 (ron). Proyección anual 2026–2030 con intervalos conformales y revisión de coherencia.

1. Ajusta los cuatro modelos (baseline, tendencia_larga, tendencia_reciente, var) con todos
   los meses hasta octubre de 2026 y proyecta de noviembre de 2026 a diciembre de 2030.
2. Totales anuales: 2026 = enero–octubre reales + noviembre–diciembre proyectados; 2027–2030
   son 12 meses proyectados. El horizonte es h = año − 2026 (0 a 4), igual que en validacion.py.
3. Intervalos conformales (Split Conformal, notebook 18 del curso), uno por modelo y
   horizonte. La calibración son los errores fuera de muestra de validacion.py en ese mismo
   horizonte: score = |log(proyectado) − log(real)| del total anual, juntando las 12 series sin
   minis (de 72 a 108 scores por horizonte). Con el cuantil conforme q:
   intervalo = proyección · exp(±q). Se abre con el horizonte porque los errores a 4 años son
   más grandes que a 1 año.
   Revisión: la cobertura se mide dejando fuera un origen a la vez (se calibra con los demás).
4. Coherencia:
   - las cuatro líneas deben sumar el ron: se compara la suma de las líneas proyectadas con la
     proyección directa del ron (en el VAR coinciden por construcción);
   - Bacardi de abajo hacia arriba: litros proyectados de cada línea × la parte de Bacardi en
     esa línea en los últimos 12 meses (nov 2025 – oct 2026, supuesto: se mantiene), contra
     su proyección directa.

Salidas:
- data/proyecciones_2030_ron.parquet: serie, grupo, anio, escenario, litros, li_80, ls_80,
  li_95, ls_95 (contrato de PLAN.md §3, más el intervalo al 80%);
- reports/e_ron_proyecciones.csv: lo mismo en litros y dólares, con el real de 2025 y el
  cambio % de 2030 contra 2025;
- reports/e_ron_conformal.csv: cuantiles conformes por modelo y horizonte, y su cobertura;
- reports/e_ron_coherencia.csv: las dos revisiones de coherencia;
- reports/e_ron_tendencias.csv: la tendencia anual (%) que estimó cada Ridge, en litros;
- reports/e_ron_var.csv: rezagos elegidos, estabilidad y raíz más grande de cada VAR;
- reports/e_ron_validacion_reciente.csv: el error por horizonte separado en años objetivo
  2017–2022 y 2023–2025 (todos los modelos sobreestimaron los años recientes).
Uso: python src/e_proyecciones_ron/proyeccion.py  (antes: validacion.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from modelos import MODELOS, SERIES_VAR, VENTANA_RECIENTE, ajustar_var, coeficientes_ridge, proyectar
from series import (GRUPO_DE, GRUPOS, LINEAS, RUTA_MARCA, SERIE_MINIS, SERIES, VARIABLES,
                    cargar_panel)

RAIZ = Path(__file__).resolve().parents[2]
RUTA_DETALLE = RAIZ / "reports" / "e_ron_validacion_detalle.csv"
RUTA_SALIDA = RAIZ / "data" / "proyecciones_2030_ron.parquet"
FIN = "2030-12-01"
NIVELES = [0.80, 0.95]


def cuantil_conforme(scores, nivel):
    """Cuantil conforme con la corrección de muestra finita (notebook 18)."""
    scores = np.asarray(scores)
    n = len(scores)
    orden = min(np.ceil((n + 1) * nivel) / n, 1.0)
    return np.quantile(scores, orden, method="higher")


def calibrar(detalle):
    """q por variable, modelo, horizonte y nivel, y su cobertura dejando un origen fuera."""
    calib = detalle[detalle["serie"] != SERIE_MINIS]
    filas = []
    for (variable, modelo, h), g in calib.groupby(["variable", "modelo", "horizonte"]):
        for nivel in NIVELES:
            dentro = []
            for origen in g["origen"].unique():
                q_sin = cuantil_conforme(g.loc[g["origen"] != origen, "score"], nivel)
                dentro += list(g.loc[g["origen"] == origen, "score"] <= q_sin)
            q = cuantil_conforme(g["score"], nivel)
            filas.append({"variable": variable, "modelo": modelo, "horizonte": h,
                          "nivel_pct": int(nivel * 100), "n_scores": len(g),
                          "q_log": q, "q_relativo_pct": (np.exp(q) - 1) * 100,
                          "cobertura_pct": np.mean(dentro) * 100})
    return pd.DataFrame(filas)


def proyectar_todo(panel):
    corte = panel.index.max()
    meses_fut = pd.date_range(corte + pd.offsets.MonthBegin(1), FIN, freq="MS")
    anio_origen = corte.year
    filas = []
    for variable in VARIABLES:
        datos = panel[variable]
        real_anual = datos.groupby(datos.index.year).sum()
        real_ene_oct = datos[datos.index.year == anio_origen].sum()
        for modelo in MODELOS:
            proyectado = proyectar(modelo, datos, meses_fut)
            totales = proyectado.groupby(proyectado.index.year).sum(min_count=1)
            totales.loc[anio_origen] += real_ene_oct
            for anio, fila in totales.iterrows():
                for serie in SERIES:
                    if np.isnan(fila[serie]):
                        continue
                    filas.append({"variable": variable, "serie": serie, "grupo": GRUPO_DE[serie],
                                  "anio": anio, "horizonte": anio - anio_origen,
                                  "escenario": modelo, "valor": fila[serie],
                                  "real_2025": real_anual.loc[2025, serie]})
    return pd.DataFrame(filas)


def agregar_intervalos(proy, conformal):
    tabla = conformal.pivot_table(index=["variable", "modelo", "horizonte"], columns="nivel_pct",
                                  values="q_log").add_prefix("q_").reset_index()
    proy = proy.merge(tabla.rename(columns={"modelo": "escenario"}),
                      on=["variable", "escenario", "horizonte"], how="left")
    for nivel in [80, 95]:
        proy[f"li_{nivel}"] = proy["valor"] * np.exp(-proy[f"q_{nivel}"])
        proy[f"ls_{nivel}"] = proy["valor"] * np.exp(proy[f"q_{nivel}"])
        # En 2026 diez meses son reales: el intervalo solo abre los dos proyectados, y q_0
        # ya viene de errores con esa misma estructura.
    proy["cambio_vs_2025_pct"] = (proy["valor"] / proy["real_2025"] - 1) * 100
    proy["intervalo_aproximado"] = proy["serie"] == SERIE_MINIS
    return proy.drop(columns=["q_80", "q_95"])


def coherencia(proy, panel):
    litros = proy[proy["variable"] == "litros"]
    filas = []
    for (escenario, anio), g in litros.groupby(["escenario", "anio"]):
        valor = g.set_index("serie")["valor"]
        suma = valor[GRUPOS["linea"]].sum()
        filas.append({"revision": "lineas_vs_ron", "escenario": escenario, "anio": anio,
                      "directo": valor["Ron"], "de_abajo_hacia_arriba": suma})
    # Parte de Bacardi en cada línea, últimos 12 meses observados.
    m = pd.read_parquet(RUTA_MARCA, columns=["mes", "familia", "segmento_ron", "marca", "litros"])
    ron = m[m["familia"] == "Ron"].copy()
    ron["mes"] = pd.to_datetime(ron["mes"])
    ultimos = ron[ron["mes"] > panel.index.max() - pd.DateOffset(months=12)]
    parte = (ultimos[ultimos["marca"] == "Bacardi"].groupby("segmento_ron")["litros"].sum()
             / ultimos.groupby("segmento_ron")["litros"].sum()).rename(index=LINEAS)
    for (escenario, anio), g in litros.groupby(["escenario", "anio"]):
        valor = g.set_index("serie")["valor"]
        filas.append({"revision": "bacardi_lineas_x_parte", "escenario": escenario, "anio": anio,
                      "directo": valor["Bacardi"],
                      "de_abajo_hacia_arriba": (valor[parte.index] * parte).sum()})
    tabla = pd.DataFrame(filas)
    tabla["diferencia_pct"] = (tabla["de_abajo_hacia_arriba"] / tabla["directo"] - 1) * 100
    return tabla, parte


def interpretacion(panel):
    """Tendencia anual de cada Ridge (exp(b_tendencia) − 1) y resumen de cada VAR, en litros."""
    litros = panel["litros"]
    filas = []
    for serie in SERIES:
        for escenario, ventana in [("tendencia_larga", None), ("tendencia_reciente", VENTANA_RECIENTE)]:
            coef = coeficientes_ridge(litros, serie, ventana)
            filas.append({"serie": serie, "escenario": escenario,
                          "tendencia_anual_pct": (np.exp(coef["tendencia"]) - 1) * 100,
                          "efecto_pandemia_pct": (np.exp(coef["pandemia"]) - 1) * 100,
                          "efecto_dia_habil_pct": (np.exp(coef["dias_habiles"]) - 1) * 100,
                          "alpha": coef["alpha"]})
    tendencias = pd.DataFrame(filas)
    filas = []
    for grupo in SERIES_VAR:
        res, exogenas = ajustar_var(litros, grupo)
        filas.append({"grupo": grupo, "series": ", ".join(SERIES_VAR[grupo]),
                      "rezagos": res.k_ar, "estable": bool(res.is_stable()),
                      "modulo_raiz_mayor": float(np.max(np.abs(1 / res.roots))),
                      "n_meses": res.nobs, "exogenas": ", ".join(exogenas),
                      "parametros_por_ecuacion": res.params.shape[0]})
    return tendencias, pd.DataFrame(filas)


def validacion_reciente(detalle):
    d = detalle[(detalle["serie"] != SERIE_MINIS)].copy()
    d["periodo"] = np.where(d["anio"] >= 2023, "2023-2025", "2017-2022")
    d["error_abs"] = d["error_pct"].abs()
    return (d.groupby(["variable", "periodo", "modelo", "horizonte"])
            .agg(mape=("error_abs", "mean"), sesgo_pct=("error_pct", "mean"), n=("score", "size"))
            .reset_index())


if __name__ == "__main__":
    panel = cargar_panel()
    detalle = pd.read_csv(RUTA_DETALLE)
    conformal = calibrar(detalle)
    proy = agregar_intervalos(proyectar_todo(panel), conformal)
    tabla_coherencia, parte = coherencia(proy, panel)

    contrato = (proy[proy["variable"] == "litros"]
                .rename(columns={"valor": "litros"})
                [["serie", "grupo", "anio", "escenario", "litros",
                  "li_80", "ls_80", "li_95", "ls_95"]].reset_index(drop=True))
    contrato.to_parquet(RUTA_SALIDA, index=False)
    proy.round(2).to_csv(RAIZ / "reports" / "e_ron_proyecciones.csv", index=False)
    conformal.round(4).to_csv(RAIZ / "reports" / "e_ron_conformal.csv", index=False)
    tabla_coherencia.round(2).to_csv(RAIZ / "reports" / "e_ron_coherencia.csv", index=False)
    tendencias, resumen_var = interpretacion(panel)
    tendencias.round(3).to_csv(RAIZ / "reports" / "e_ron_tendencias.csv", index=False)
    resumen_var.round(4).to_csv(RAIZ / "reports" / "e_ron_var.csv", index=False)
    validacion_reciente(detalle).round(3).to_csv(
        RAIZ / "reports" / "e_ron_validacion_reciente.csv", index=False)

    pd.set_option("display.width", 220)
    print("Cuantiles conformes (litros) y cobertura dejando un origen fuera:")
    print(conformal[conformal["variable"] == "litros"].round(1).to_string(index=False))
    print("\nLitros de 2030 (miles) y cambio contra 2025:")
    l30 = proy[(proy["variable"] == "litros") & (proy["anio"] == 2030)]
    print(l30.pivot_table(index="serie", columns="escenario", values="cambio_vs_2025_pct")
          .loc[SERIES].round(1).to_string())
    print("\nParte de Bacardi en cada línea (últimos 12 meses):")
    print((parte * 100).round(1).to_string())
    print("\nCoherencia en 2030:")
    print(tabla_coherencia[tabla_coherencia["anio"] == 2030].round(1).to_string(index=False))
    print("\nTendencia anual estimada por la Ridge (% por año, litros):")
    print(tendencias.pivot(index="serie", columns="escenario", values="tendencia_anual_pct")
          .loc[SERIES].round(1).to_string())
    print("\nVAR con toda la serie:")
    print(resumen_var.drop(columns=["series", "exogenas"]).round(3).to_string(index=False))
    print(f"\nEscrito {RUTA_SALIDA.relative_to(RAIZ)} ({len(contrato)} filas)")
