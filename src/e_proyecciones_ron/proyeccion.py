"""Parte 3 (ron). Proyección anual 2026–2029: una central con intervalo y dos escenarios.

Homologada con la parte de Ramsés (src/e_proyecciones/proyeccion.py): mismo horizonte, misma
regla para la central, mismas columnas de salida y escenarios sin intervalo.

1. Ajusta los modelos de modelos.py con todos los meses hasta octubre de 2026 y proyecta de
   noviembre de 2026 a diciembre de 2029. Totales anuales: 2026 = enero–octubre reales +
   noviembre–diciembre proyectados; 2027–2029 son 12 meses proyectados. El horizonte es
   h = año − 2026 (0 a 3), igual que en validacion.py.
2. Central: el modelo que dicta validacion.elegir_central (la regla de Ramsés: reemplaza al
   baseline solo si le gana en promedio en todos los horizontes de 1 a 3 años, con todos los
   cortes y con los de 2020 en adelante). Se aplica por variable. Con los modelos de Ramsés
   como candidatos, la regla elige ridge_var en litros y ensamble en dólares.
3. Intervalo conformal de la central (Split Conformal, notebook 18), al 80% y al 95%, con un
   ancho propio para cada serie (conformal normalizado):
   - factor de la serie f_s: en cada horizonte, el score medio de la serie entre el score
     medio de las 12 series sin minis; f_s es el promedio sobre los horizontes;
   - score normalizado = score / f_s; se juntan las 12 series (66 a 96 scores por
     horizonte) y se toma el cuantil conforme q; como en Ramsés, q no baja con el horizonte;
   - intervalo = proyección · exp(±q · f_s).
   Ramsés usa, por serie y horizonte, solo los 6 a 8 errores de esa serie (con 6 a 8 errores
   el cuantil al 80% es el máximo y el del 95% no existe). Aquí se calculan los dos y se
   compara su cobertura dejando fuera un corte a la vez (q y f_s se recalculan sin él).
4. Escenarios, sin intervalo (dicen "qué pasa si", no "qué es lo más probable"):
   - larga: la Ridge con tendencia desde 2012 (pandemia aislada por su indicadora);
   - reciente: la misma Ridge con un quiebre de pendiente en enero de 2022 (t_post de Ramsés).
5. Coherencia: las cuatro líneas deben sumar el ron, y Bacardi de abajo hacia arriba (litros
   de cada línea × la parte de Bacardi en esa línea en los últimos 12 meses, supuesto: se
   mantiene) contra su proyección directa.

Salidas:
- data/proyecciones_2029_ron.parquet: las columnas de data/proyecciones_2029.parquet de Ramsés
  (serie, anio, variable, escenario, modelo, valor, li_80, ls_80) más grupo, li_95 y ls_95. Trae
  las dos variables: venta_usd (la principal, como en Ramsés) y litros; la central de cada una
  sale de la regla. Los límites solo vienen en la central, como en su tabla;
- reports/e_ron_proyecciones.csv: todos los modelos, en litros y dólares, con el real de 2025,
  el cambio contra 2025 y el intervalo conformal de cada modelo (con su propia calibración);
- reports/e_ron_conformal.csv: cuantiles conformes por modelo y horizonte y su cobertura;
- reports/e_ron_conformal_series.csv: factor f_s y cobertura de cada serie, por modelo, con el
  método normalizado, con un ancho común y con el de Ramsés (solo los errores de la serie);
- reports/e_ron_coherencia.csv, reports/e_ron_tendencias.csv y
  reports/e_ron_validacion_reciente.csv (error en años objetivo 2017–2022 contra 2023–2025).
Uso: python src/e_proyecciones_ron/proyeccion.py  (antes: validacion.py)
"""
import sys
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from modelos import MODELOS, VENTANA_RECIENTE, coeficientes_ridge, proyectar
from series import (GRUPO_DE, GRUPOS, LINEAS, RUTA_MARCA, SERIE_MINIS, SERIES, VARIABLES,
                    cargar_panel)
from validacion import comparar_con_baseline, elegir_central

RAIZ = Path(__file__).resolve().parents[2]
RUTA_DETALLE = RAIZ / "reports" / "e_ron_validacion_detalle.csv"
RUTA_SALIDA = RAIZ / "data" / "proyecciones_2029_ron.parquet"
FIN = "2029-12-01"
ANIO_CORTE = 2026
NIVELES = [0.80, 0.95]
ESCENARIOS = {"larga": "tendencia_larga", "reciente": "tendencia_reciente"}
# Nombre de cada modelo en la columna `modelo` del contrato (los de Ramsés donde coinciden).
NOMBRE_CONTRATO = {"baseline": "ingenuo", "tendencia_larga": "ridge_tendencia",
                   "tendencia_reciente": "ridge_tendencia", "ventana_reciente": "ridge_ventana_5a",
                   "lineal": "regresion_lineal", "ridge_boosting": "ridge_boosting",
                   "ridge_var": "ridge_var", "ensamble": "ensamble"}
COLUMNAS_CONTRATO = ["serie", "anio", "variable", "escenario", "modelo", "valor", "li_80", "ls_80",
                     "grupo", "li_95", "ls_95"]
# Orden de las variables en el contrato: primero la principal, como en Ramsés.
VARIABLES_CONTRATO = ["venta_usd", "litros"]


def cuantil_conforme(scores, nivel):
    """Cuantil conforme con la corrección de muestra finita (notebook 18)."""
    scores = np.asarray(scores)
    n = len(scores)
    orden = min(np.ceil((n + 1) * nivel) / n, 1.0)
    return np.quantile(scores, orden, method="higher")


def cuantil_ramses(scores, nivel):
    """El cuantil de proyeccion.cuantiles_conformales de Ramsés: el k-ésimo score ordenado con
    k = ⌈(n+1)·nivel⌉, o infinito si k > n (no hay suficientes errores para ese nivel)."""
    scores = np.sort(np.asarray(scores))
    k = ceil((len(scores) + 1) * nivel)
    return scores[k - 1] if k <= len(scores) else np.inf


def factores_serie(detalle):
    """f_s por variable, modelo y serie: promedio sobre horizontes de score medio de la serie /
    score medio de las 12 series sin minis. Los minis se comparan contra las mismas medias."""
    media = detalle.groupby(["variable", "modelo", "serie", "horizonte"])["score"].mean()
    calib = detalle[detalle["serie"] != SERIE_MINIS]
    pool = calib.groupby(["variable", "modelo", "horizonte"])["score"].mean()
    clave = media.index.droplevel("serie")
    razon = media / pool.reindex(clave).to_numpy()
    return razon.groupby(["variable", "modelo", "serie"]).mean().rename("factor")


def _normalizado(g, factores):
    """Score / f_s de las filas g."""
    f = factores.reindex(pd.MultiIndex.from_frame(g[["variable", "modelo", "serie"]]))
    return g["score"].to_numpy() / f.to_numpy()


def _monotono(tabla, columnas, por):
    """Como Ramsés: el cuantil no baja con el horizonte (máximo acumulado)."""
    tabla = tabla.sort_values(por + ["horizonte"])
    for c in columnas:
        tabla[c] = tabla.groupby(por)[c].cummax()
    return tabla


def _q_normalizado(calib, factores):
    """q normalizado (monótono en h) por variable, modelo, horizonte y nivel."""
    filas = [{"variable": v, "modelo": m, "horizonte": h, "nivel_pct": int(nivel * 100),
              "n_scores": len(g), "q_log": cuantil_conforme(_normalizado(g, factores), nivel)}
             for (v, m, h), g in calib.groupby(["variable", "modelo", "horizonte"])
             for nivel in NIVELES]
    return _monotono(pd.DataFrame(filas), ["q_log"], ["variable", "modelo", "nivel_pct"])


def _q_comun(calib):
    filas = [{"variable": v, "modelo": m, "horizonte": h, "nivel_pct": int(nivel * 100),
              "q_comun": cuantil_conforme(g["score"], nivel)}
             for (v, m, h), g in calib.groupby(["variable", "modelo", "horizonte"])
             for nivel in NIVELES]
    return _monotono(pd.DataFrame(filas), ["q_comun"], ["variable", "modelo", "nivel_pct"])


def _q_ramses(detalle):
    """q por serie y horizonte con solo los errores de esa serie (método de Ramsés)."""
    filas = [{"variable": v, "modelo": m, "serie": s, "horizonte": h, "nivel_pct": int(nivel * 100),
              "q_serie": cuantil_ramses(g["score"], nivel)}
             for (v, m, s, h), g in detalle.groupby(["variable", "modelo", "serie", "horizonte"])
             for nivel in NIVELES]
    return _monotono(pd.DataFrame(filas), ["q_serie"], ["variable", "modelo", "serie", "nivel_pct"])


def calibrar(detalle):
    """q normalizado por variable, modelo, horizonte y nivel; f_s por serie; y la cobertura
    (global y por serie) dejando un corte fuera, con tres métodos: normalizado (el oficial),
    ancho común y solo los errores de cada serie (Ramsés)."""
    factores = factores_serie(detalle)
    calib = detalle[detalle["serie"] != SERIE_MINIS]
    conformal = _q_normalizado(calib, factores)

    llaves = ["variable", "modelo", "horizonte", "nivel_pct"]
    cobertura = []
    for origen in calib["origen"].unique():
        resto, fuera = detalle[detalle["origen"] != origen], calib[calib["origen"] == origen]
        f_sin = factores_serie(resto)
        calib_resto = resto[resto["serie"] != SERIE_MINIS]
        q_n = _q_normalizado(calib_resto, f_sin)
        q_c = _q_comun(calib_resto)
        q_r = _q_ramses(resto)
        f_o = f_sin.reindex(pd.MultiIndex.from_frame(fuera[["variable", "modelo", "serie"]]))
        fuera = fuera.assign(f=f_o.to_numpy())
        for nivel in NIVELES:
            x = fuera.assign(nivel_pct=int(nivel * 100))
            x = (x.merge(q_n[llaves + ["q_log"]], on=llaves, how="left")
                 .merge(q_c, on=llaves, how="left")
                 .merge(q_r, on=llaves + ["serie"], how="left"))
            x = x.dropna(subset=["q_log", "q_comun", "q_serie", "f"])
            cobertura.append(x.assign(dentro=x["score"] <= x["q_log"] * x["f"],
                                      dentro_comun=x["score"] <= x["q_comun"],
                                      dentro_serie=x["score"] <= x["q_serie"]))
    cob = pd.concat(cobertura, ignore_index=True)
    nombres = {"dentro": "cobertura_pct", "dentro_comun": "cobertura_comun_pct",
               "dentro_serie": "cobertura_ramses_pct"}
    glob = cob.groupby(llaves)[list(nombres)].mean().mul(100).rename(columns=nombres)
    conformal = conformal.merge(glob.reset_index(), on=llaves, how="left")
    conformal["q_relativo_pct"] = (np.exp(conformal["q_log"]) - 1) * 100
    por_serie = cob.pivot_table(index=["variable", "modelo", "serie"], columns="nivel_pct",
                                values=list(nombres), aggfunc="mean") * 100
    por_serie.columns = [nombres[c].replace("_pct", f"_{n}_pct") for c, n in por_serie.columns]
    por_serie = factores.to_frame().join(por_serie).reset_index()
    return conformal, por_serie, factores


def proyectar_todo(panel):
    corte = panel.index.max()
    meses_fut = pd.date_range(corte + pd.offsets.MonthBegin(1), FIN, freq="MS")
    filas = []
    for variable in VARIABLES:
        datos = panel[variable]
        real_anual = datos.groupby(datos.index.year).sum()
        real_ene_oct = datos[datos.index.year == ANIO_CORTE].sum()
        for modelo in MODELOS:
            proyectado = proyectar(modelo, datos, meses_fut)
            totales = proyectado.groupby(proyectado.index.year).sum(min_count=1)
            totales.loc[ANIO_CORTE] += real_ene_oct
            for anio, fila in totales.iterrows():
                for serie in SERIES:
                    filas.append({"variable": variable, "serie": serie, "grupo": GRUPO_DE[serie],
                                  "anio": anio, "horizonte": anio - ANIO_CORTE,
                                  "escenario": modelo, "valor": fila[serie],
                                  "real_2025": real_anual.loc[2025, serie]})
    return pd.DataFrame(filas)


def agregar_intervalos(proy, conformal, factores):
    """Intervalo = proyección · exp(±q · f_s): q del modelo y horizonte, f_s de la serie. Un
    modelo sin calibración en un horizonte (el quiebre de 2022 a 3 años) queda sin intervalo."""
    tabla = conformal.pivot_table(index=["variable", "modelo", "horizonte"], columns="nivel_pct",
                                  values="q_log").add_prefix("q_").reset_index()
    proy = proy.merge(tabla.rename(columns={"modelo": "escenario"}),
                      on=["variable", "escenario", "horizonte"], how="left")
    proy = proy.merge(factores.reset_index().rename(columns={"modelo": "escenario"}),
                      on=["variable", "escenario", "serie"], how="left")
    for nivel in [80, 95]:
        ancho = proy[f"q_{nivel}"] * proy["factor"]
        proy[f"li_{nivel}"] = proy["valor"] * np.exp(-ancho)
        proy[f"ls_{nivel}"] = proy["valor"] * np.exp(ancho)
    proy["cambio_vs_2025_pct"] = (proy["valor"] / proy["real_2025"] - 1) * 100
    proy["intervalo_aproximado"] = proy["serie"] == SERIE_MINIS
    return proy.drop(columns=["q_80", "q_95"])


def contrato(proy, centrales):
    """Central (con intervalo) y los dos escenarios (sin intervalo) de cada variable, con las
    columnas de la tabla de Ramsés (más grupo, li_95 y ls_95). centrales: {variable: modelo}."""
    partes = []
    for variable in VARIABLES_CONTRATO:
        v = proy[proy["variable"] == variable]
        central = centrales[variable]
        partes.append(v[v["escenario"] == central].assign(escenario="central",
                                                          modelo=NOMBRE_CONTRATO[central]))
        for escenario, modelo in ESCENARIOS.items():
            e = v[v["escenario"] == modelo].assign(escenario=escenario,
                                                   modelo=NOMBRE_CONTRATO[modelo])
            partes.append(e.assign(li_80=np.nan, ls_80=np.nan, li_95=np.nan, ls_95=np.nan))
    c = pd.concat(partes, ignore_index=True)
    orden = {"central": 0, "larga": 1, "reciente": 2,
             **{v: i for i, v in enumerate(VARIABLES_CONTRATO)}}
    c = c.sort_values(["variable", "serie", "anio", "escenario"],
                      key=lambda x: x.map(orden) if x.name in ("escenario", "variable") else x)
    return c[COLUMNAS_CONTRATO].reset_index(drop=True)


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
    """Tendencia anual (exp(b) − 1) que estimó cada Ridge, en litros. En el quiebre de 2022 la
    pendiente posterior es b_tendencia + b_tendencia_post."""
    litros = panel["litros"]
    filas = []
    for serie in SERIES:
        for modelo, kw in [("tendencia_larga", {}), ("tendencia_reciente", {"quiebre": True}),
                           ("ventana_reciente", {"ventana": VENTANA_RECIENTE})]:
            coef = coeficientes_ridge(litros, serie, **kw)
            b = coef["tendencia"] + coef.get("tendencia_post", 0.0)
            filas.append({"serie": serie, "escenario": modelo,
                          "tendencia_anual_pct": (np.exp(b) - 1) * 100,
                          "efecto_pandemia_pct": (np.exp(coef["pandemia"]) - 1) * 100,
                          "efecto_dia_habil_pct": (np.exp(coef["dias_habiles"]) - 1) * 100,
                          "alpha": coef["alpha"]})
    return pd.DataFrame(filas)


def validacion_reciente(detalle):
    d = detalle[(detalle["serie"] != SERIE_MINIS)].copy()
    d["periodo"] = np.where(d["anio"] >= 2023, "2023-2025", "2017-2022")
    d["error_abs"] = d["error_pct"].abs()
    return (d.groupby(["variable", "periodo", "modelo", "horizonte"])
            .agg(mape=("error_abs", "mean"), sesgo_pct=("error_pct", "mean"), n=("score", "size"))
            .reset_index())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
    panel = cargar_panel()
    detalle = pd.read_csv(RUTA_DETALLE)
    comparacion = comparar_con_baseline(detalle)
    centrales = {v: elegir_central(comparacion, v) for v in VARIABLES}
    conformal, conformal_series, factores = calibrar(detalle)
    proy = agregar_intervalos(proyectar_todo(panel), conformal, factores)
    proy["es_central"] = proy["escenario"] == proy["variable"].map(centrales)
    tabla_coherencia, parte = coherencia(proy, panel)

    tabla_contrato = contrato(proy, centrales)
    tabla_contrato.to_parquet(RUTA_SALIDA, index=False)
    proy.drop(columns="factor").round(2).to_csv(RAIZ / "reports" / "e_ron_proyecciones.csv",
                                                index=False)
    conformal.round(4).to_csv(RAIZ / "reports" / "e_ron_conformal.csv", index=False)
    conformal_series.round(3).to_csv(RAIZ / "reports" / "e_ron_conformal_series.csv", index=False)
    tabla_coherencia.round(2).to_csv(RAIZ / "reports" / "e_ron_coherencia.csv", index=False)
    tendencias = interpretacion(panel)
    tendencias.round(3).to_csv(RAIZ / "reports" / "e_ron_tendencias.csv", index=False)
    validacion_reciente(detalle).round(3).to_csv(
        RAIZ / "reports" / "e_ron_validacion_reciente.csv", index=False)

    pd.set_option("display.width", 220)
    print("Central por variable:", centrales)
    central = centrales["litros"]
    print(f"\nCuantiles conformes de la central ({central}, litros) y cobertura dejando un corte fuera:")
    print(conformal[(conformal["variable"] == "litros") & (conformal["modelo"] == central)]
          .round(1).to_string(index=False))
    print(f"\nFactor y cobertura por serie (litros, {central}):")
    cs = conformal_series[(conformal_series["variable"] == "litros")
                          & (conformal_series["modelo"] == central)]
    print(cs.round(1).to_string(index=False))
    print("\nLitros de 2029: cambio % contra 2025:")
    l29 = proy[(proy["variable"] == "litros") & (proy["anio"] == 2029)]
    print(l29.pivot_table(index="serie", columns="escenario", values="cambio_vs_2025_pct")
          .loc[SERIES].round(1).to_string())
    print("\nParte de Bacardi en cada línea (últimos 12 meses):")
    print((parte * 100).round(1).to_string())
    print("\nCoherencia en 2029:")
    print(tabla_coherencia[tabla_coherencia["anio"] == 2029].round(1).to_string(index=False))
    print("\nTendencia anual estimada por la Ridge (% por año, litros):")
    print(tendencias.pivot(index="serie", columns="escenario", values="tendencia_anual_pct")
          .loc[SERIES].round(1).to_string())
    print(f"\nEscrito {RUTA_SALIDA.relative_to(RAIZ)} ({len(tabla_contrato)} filas)")
