"""Parte 3 (ron). Proyección anual 2026–2030 con intervalos conformales y revisión de coherencia.

1. Ajusta los cinco modelos de modelos.py (baseline, lineal, tendencia_larga,
   tendencia_reciente, ridge_boosting) con todos
   los meses hasta octubre de 2026 y proyecta de noviembre de 2026 a diciembre de 2030.
2. Totales anuales: 2026 = enero–octubre reales + noviembre–diciembre proyectados; 2027–2030
   son 12 meses proyectados. El horizonte es h = año − 2026 (0 a 4), igual que en validacion.py.
3. Intervalos conformales (Split Conformal, notebook 18 del curso) por modelo y horizonte,
   con un ancho propio para cada serie (conformal normalizado). La calibración son los errores
   fuera de muestra de validacion.py: score = |log(proyectado) − log(real)| del total anual.
   - Factor de la serie f_s: en cada horizonte, el score medio de la serie entre el score
     medio de las 12 series; f_s es el promedio de esas razones sobre los horizontes 0 a 4.
     Malibu se equivoca ≈1.6 veces el promedio; el ron total, ≈0.65 veces.
   - Score normalizado: score / f_s. Se juntan las 12 series sin minis (72 a 108 scores por
     horizonte) y se toma el cuantil conforme q.
   - Intervalo = proyección · exp(±q · f_s): se abre con el horizonte (q) y con la
     volatilidad de la serie (f_s).
   Con un ancho común para todas, la cobertura global era la nominal pero la de cada serie no:
   al 80%, Malibu y el saborizado quedaban cubiertos en 64% a 66% de los casos y el ron total
   en 94%. Es lo mismo que pasaba con el tequila en la parte de Ramsés (src/e_proyecciones).
   Revisión: la cobertura, global y por serie, se mide dejando fuera un origen a la vez
   (f_s y q se recalculan sin ese origen). Se guarda también la del ancho común.
4. Coherencia:
   - las cuatro líneas deben sumar el ron: se compara la suma de las líneas proyectadas con la
     proyección directa del ron (en el baseline coinciden por construcción);
   - Bacardi de abajo hacia arriba: litros proyectados de cada línea × la parte de Bacardi en
     esa línea en los últimos 12 meses (nov 2025 – oct 2026, supuesto: se mantiene), contra
     su proyección directa.

Salidas:
- data/proyecciones_2030_ron.parquet: mismas columnas que data/proyecciones_2030.parquet de
  Ramsés (serie, anio, escenario, modelo, litros, li_80, ls_80) más grupo, li_95 y ls_95.
  Mismo criterio que su parte: escenario central = baseline (modelo «ingenuo», repetir los
  últimos 12 meses); larga y reciente = la Ridge con tendencia («ridge_tendencia») con la
  ventana larga y la reciente. Aquí los tres llevan intervalo. La lineal y la Ridge +
  boosting quedan solo en reports/e_ron_proyecciones.csv;
- reports/e_ron_proyecciones.csv: lo mismo en litros y dólares, con el real de 2025 y el
  cambio % de 2030 contra 2025;
- reports/e_ron_conformal.csv: cuantiles conformes (normalizados) por modelo y horizonte, y
  su cobertura, con la del ancho común para comparar;
- reports/e_ron_conformal_series.csv: factor f_s y cobertura de cada serie, por modelo;
- reports/e_ron_coherencia.csv: las dos revisiones de coherencia;
- reports/e_ron_tendencias.csv: la tendencia anual (%) que estimó cada Ridge, en litros;
- reports/e_ron_validacion_reciente.csv: el error por horizonte separado en años objetivo
  2017–2022 y 2023–2025 (todos los modelos sobreestimaron los años recientes).
Uso: python src/e_proyecciones_ron/proyeccion.py  (antes: validacion.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from modelos import MODELOS, VENTANA_RECIENTE, coeficientes_ridge, proyectar
from series import (GRUPO_DE, GRUPOS, LINEAS, RUTA_MARCA, SERIE_MINIS, SERIES, VARIABLES,
                    cargar_panel)

RAIZ = Path(__file__).resolve().parents[2]
RUTA_DETALLE = RAIZ / "reports" / "e_ron_validacion_detalle.csv"
RUTA_SALIDA = RAIZ / "data" / "proyecciones_2030_ron.parquet"
FIN = "2030-12-01"
NIVELES = [0.80, 0.95]
# Contrato común con la parte de Ramsés: modelo de aquí → (escenario, modelo) de allá.
CONTRATO = {"baseline": ("central", "ingenuo"),
            "tendencia_larga": ("larga", "ridge_tendencia"),
            "tendencia_reciente": ("reciente", "ridge_tendencia")}
COLUMNAS_CONTRATO = ["serie", "anio", "escenario", "modelo", "litros", "li_80", "ls_80",
                     "grupo", "li_95", "ls_95"]


def cuantil_conforme(scores, nivel):
    """Cuantil conforme con la corrección de muestra finita (notebook 18)."""
    scores = np.asarray(scores)
    n = len(scores)
    orden = min(np.ceil((n + 1) * nivel) / n, 1.0)
    return np.quantile(scores, orden, method="higher")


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
    """Score / f_s de las filas g (una variable y un modelo)."""
    f = factores.reindex(pd.MultiIndex.from_frame(g[["variable", "modelo", "serie"]]))
    return g["score"].to_numpy() / f.to_numpy()


def calibrar(detalle):
    """q normalizado por variable, modelo, horizonte y nivel; f_s por serie; y la cobertura
    (global y por serie) dejando un origen fuera, con el ancho por serie y con el común."""
    factores = factores_serie(detalle)
    calib = detalle[detalle["serie"] != SERIE_MINIS]
    f_sin_origen = {o: factores_serie(detalle[detalle["origen"] != o])
                    for o in detalle["origen"].unique()}
    filas, filas_serie = [], []
    for (variable, modelo, h), g in calib.groupby(["variable", "modelo", "horizonte"]):
        for nivel in NIVELES:
            for origen in g["origen"].unique():
                f_sin = f_sin_origen[origen]
                g_sin, g_o = g[g["origen"] != origen], g[g["origen"] == origen]
                q_sin = cuantil_conforme(_normalizado(g_sin, f_sin), nivel)
                q_comun = cuantil_conforme(g_sin["score"], nivel)
                f_o = f_sin.reindex(pd.MultiIndex.from_frame(g_o[["variable", "modelo", "serie"]]))
                for serie, score, f in zip(g_o["serie"], g_o["score"], f_o.to_numpy()):
                    filas_serie.append({"variable": variable, "modelo": modelo, "serie": serie,
                                        "horizonte": h, "nivel_pct": int(nivel * 100),
                                        "dentro": score <= q_sin * f,
                                        "dentro_comun": score <= q_comun})
            q = cuantil_conforme(_normalizado(g, factores), nivel)
            filas.append({"variable": variable, "modelo": modelo, "horizonte": h,
                          "nivel_pct": int(nivel * 100), "n_scores": len(g),
                          "q_log": q, "q_relativo_pct": (np.exp(q) - 1) * 100})
    conformal = pd.DataFrame(filas)
    cob = pd.DataFrame(filas_serie)
    glob = (cob.groupby(["variable", "modelo", "horizonte", "nivel_pct"])
            [["dentro", "dentro_comun"]].mean().mul(100)
            .rename(columns={"dentro": "cobertura_pct", "dentro_comun": "cobertura_comun_pct"}))
    conformal = conformal.merge(glob.reset_index(), on=["variable", "modelo", "horizonte", "nivel_pct"])
    por_serie = (cob.pivot_table(index=["variable", "modelo", "serie"], columns="nivel_pct",
                                 values=["dentro", "dentro_comun"], aggfunc="mean") * 100)
    por_serie.columns = [f"cobertura_{n}_pct" if c == "dentro" else f"cobertura_comun_{n}_pct"
                         for c, n in por_serie.columns]
    por_serie = factores.to_frame().join(por_serie).reset_index()
    return conformal, por_serie, factores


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
                    filas.append({"variable": variable, "serie": serie, "grupo": GRUPO_DE[serie],
                                  "anio": anio, "horizonte": anio - anio_origen,
                                  "escenario": modelo, "valor": fila[serie],
                                  "real_2025": real_anual.loc[2025, serie]})
    return pd.DataFrame(filas)


def agregar_intervalos(proy, conformal, factores):
    """Intervalo = proyección · exp(±q · f_s): q del modelo y horizonte, f_s de la serie."""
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
        # En 2026 diez meses son reales: el intervalo solo abre los dos proyectados, y q_0
        # ya viene de errores con esa misma estructura.
    proy["cambio_vs_2025_pct"] = (proy["valor"] / proy["real_2025"] - 1) * 100
    proy["intervalo_aproximado"] = proy["serie"] == SERIE_MINIS
    return proy.drop(columns=["q_80", "q_95"])


def contrato(proy):
    """Tabla con las columnas de la parte de Ramsés (más grupo, li_95 y ls_95)."""
    c = proy[(proy["variable"] == "litros") & proy["escenario"].isin(CONTRATO)].copy()
    c["modelo"] = c["escenario"].map(lambda e: CONTRATO[e][1])
    c["escenario"] = c["escenario"].map(lambda e: CONTRATO[e][0])
    orden = {"central": 0, "larga": 1, "reciente": 2}
    c = c.rename(columns={"valor": "litros"}).sort_values(
        ["serie", "anio", "escenario"], key=lambda x: x.map(orden) if x.name == "escenario" else x)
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
    """Tendencia anual de cada Ridge (exp(b_tendencia) − 1) y efectos de calendario, en litros."""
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
    return pd.DataFrame(filas)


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
    conformal, conformal_series, factores = calibrar(detalle)
    proy = agregar_intervalos(proyectar_todo(panel), conformal, factores)
    tabla_coherencia, parte = coherencia(proy, panel)

    tabla_contrato = contrato(proy)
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
    print("Cuantiles conformes (litros) y cobertura dejando un origen fuera:")
    print(conformal[conformal["variable"] == "litros"].round(1).to_string(index=False))
    print("\nFactor y cobertura por serie (litros), tendencia larga:")
    cs = conformal_series[(conformal_series["variable"] == "litros")
                          & (conformal_series["modelo"] == "tendencia_larga")]
    print(cs.round(2).to_string(index=False))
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
    print(f"\nEscrito {RUTA_SALIDA.relative_to(RAIZ)} ({len(tabla_contrato)} filas)")
