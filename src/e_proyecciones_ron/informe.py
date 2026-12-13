"""Informe de la Parte 3 (ron): resultados y todas las pruebas -> reports/e_ron_informe.html.

Documento explicativo para el equipo y el reporte final. Lee los datos y las salidas de
validacion.py y proyeccion.py, corre las pruebas automáticas (pytest) y escribe un HTML con
la explicación, los resultados y cada prueba con su resultado. No ajusta modelos: todos los
números salen de los archivos de reports/ y data/.

Uso: python src/e_proyecciones_ron/informe.py  (después de validacion.py y proyeccion.py;
≈2 min, porque corre las pruebas)
"""
import html
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from graficas import (ANIO_FINAL, AZUL, NOMBRE_CENTRAL, REJILLA, TEXTO, TEXTO_2, central_de, figura,
                      lineas, tabla_final, tabla_html)
from modelos import ramses
from series import GRUPOS, SERIE_MINIS, SERIES, anual, cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
SALIDA = REPORTES / "e_ron_informe.html"
NOMBRES_MODELO = {
    "baseline": "Baseline (repetir el último año)",
    "lineal": "Regresión lineal",
    "tendencia_larga": "Ridge desde 2012",
    "ventana_reciente": "Ridge, últimos 5 años",
    "ridge_boosting": "Ridge + Gradient Boosting",
    "tendencia_reciente": "Ridge con quiebre en 2022",
    "ridge_var": "Ridge sobre crecimientos (ridge_var, de Ramsés)",
    "ensamble": "Ensamble de Ramsés (baseline + ridge_var)",
}
NOMBRES_CLASE = {
    "baseline": ("Baseline (repetir el último año)", "Notebook 01"),
    "lineal": ("Regresión lineal", "Notebook 02"),
    "tendencia_larga": ("Ridge desde 2012", "Notebooks 04, 05, 09"),
    "ventana_reciente": ("Ridge, últimos 5 años", "Notebooks 04, 05, 09"),
    "polinomial": ("Ridge con tendencia²", "Notebooks 03, 05"),
    "lasso": ("Lasso", "Notebook 04"),
    "elastic_net": ("Elastic Net", "Notebook 04"),
    "pcr": ("PCA + regresión (PCR)", "Notebook 13"),
    "svr": ("SVR con kernel RBF", "Notebook 11"),
    "knn": ("KNN", "Notebook 06"),
    "arbol": ("Árbol de regresión", "Notebook 08"),
    "random_forest": ("Random Forest", "Notebook 16"),
    "extra_trees": ("Extra Trees", "Notebook 16"),
    "gbm": ("Gradient Boosting", "Notebook 16"),
    "mlp": ("Red neuronal (MLP)", "Notebook 17"),
    "ridge_boosting": ("Ridge + Gradient Boosting en residuos", "Notebook 16"),
    "ridge_rf": ("Ridge + Random Forest en residuos", "Notebook 16"),
    "ridge_arbol": ("Ridge + árbol en residuos", "Notebook 08"),
    "ridge_knn": ("Ridge + KNN en residuos", "Notebook 06"),
    "ridge_mlp": ("Ridge + MLP en residuos", "Notebook 17"),
}
COLORES_MODELO = {"baseline": "#999999", "lineal": "#257de0", "tendencia_larga": "#f47230",
                  "ventana_reciente": "#191919", "tendencia_reciente": "#8a3ffc",
                  "ridge_boosting": "#1a9e77", "ridge_var": "#d62728", "ensamble": "#e7a600"}
PRUEBAS = {  # qué revisa cada prueba automática de tests/test_e_proyecciones_ron.py
    "test_series_completas_y_cordura": (
        "Datos completos y cifras de control",
        "Hay 178 meses sin huecos, las 13 series están en el orden esperado, las cuatro líneas "
        "suman exactamente el ron y los litros de Bacardi en 2025 son 329 mil, la misma cifra "
        "que el EDA."),
    "test_corte_de_minis": (
        "Cambio de registro de los minis",
        "Los litros de minis de julio de 2019 son más de 5 veces los de agosto de 2019, y la "
        "variable registro_minis vale 0 en julio y 1 en agosto."),
    "test_sin_fuga_temporal": (
        "Sin fuga de información del futuro",
        "Se multiplican por 10 todos los datos posteriores al corte (octubre de 2019; octubre de "
        "2023 para la Ridge con quiebre en 2022) y se vuelve a proyectar desde ese corte. Si el "
        "modelo usara algo del futuro, la proyección cambiaría; debe quedar idéntica. Se corre "
        "una vez por modelo, incluidos ridge_var y ensamble de Ramsés."),
    "test_modelos_de_ramses": (
        "Modelos de Ramsés integrados",
        "ridge_var y ensamble corren con el código de Ramsés: el ensamble es el promedio de su "
        "ingenuo (idéntico a nuestro baseline) y su ridge_var, el sistema son las 12 series sin "
        "minis y los minis solo se proyectan con 48 meses o más desde su cambio de registro."),
    "test_validacion_como_ramses": (
        "Validación igual a la de la parte de Ramsés",
        "Cortes en octubre de 2017 a 2024, horizontes 0 a 3 (2029 = 3) y la Ridge con quiebre en "
        "2022 validada solo con cortes de 2023 y 2024, como src/e_proyecciones/validacion.py."),
    "test_quiebre_2022": (
        "Quiebre de tendencia en 2022",
        "tendencia_post vale 0 hasta diciembre de 2021 y crece 1 por año desde enero de 2022 "
        "(el t_post de Ramsés), y solo entra al modelo cuando se pide el quiebre."),
    "test_solo_variables_temporales": (
        "Solo variables temporales en los modelos propios",
        "Las variables de los seis modelos propios son tendencia, días hábiles, festivos, pandemia y mes del "
        "año (más registro_minis en minis y tendencia_post con el quiebre): ni rezagos ni "
        "valores de la propia serie, en las 13 series. El boosting no recibe la tendencia, así "
        "que no tiene que extrapolarla."),
    "test_cuantil_conforme": (
        "Cuantil conforme",
        "El cuantil de los intervalos usa la misma fórmula del notebook 18 y nunca queda por "
        "debajo del cuantil teórico. El de Ramsés, con 8 errores, da el máximo al 80% y no "
        "existe al 95%."),
    "test_intervalo_por_serie": (
        "Intervalo con ancho por serie",
        "Con datos inventados de dos series, una con el triple de error que la otra, el factor "
        "de cada una es su error entre el promedio (0.5 y 1.5), el cuantil normalizado es el "
        "mismo y cada serie queda cubierta con su propio ancho."),
    "test_cuantil_no_baja_con_el_horizonte": (
        "El intervalo no se angosta con el horizonte",
        "Como en Ramsés: si un horizonte lejano tiene errores menores que uno cercano, hereda el "
        "ancho del cercano (máximo acumulado)."),
    "test_regla_de_la_central": (
        "Regla de la central",
        "Con mejoras inventadas: un modelo reemplaza al baseline solo si mejora en los horizontes "
        "1 a 3 con todos los cortes y desde 2020; el horizonte 0 no cuenta; un modelo sin los 3 "
        "horizontes no puede ganar; entre dos que cumplen, gana el de mayor mejora."),
    "test_contrato_proyecciones": (
        "Contrato del archivo de salida",
        "data/proyecciones_2029_ron.parquet tiene las 8 columnas de data/proyecciones_2029.parquet "
        "de Ramsés, en el mismo orden, más grupo y el 95%; dólares y litros; los años 2026–2029, las "
        "13 series, la central que dicta la regla en cada variable con su intervalo (95% ⊇ 80% ⊇ proyección, más ancho cada año "
        "y más ancho en Malibu que en el ron) y los escenarios larga y reciente sin intervalo."),
    "test_modelos_clase_sin_fuga": (
        "Modelos del curso sin fuga de información",
        "Lo mismo que la prueba de fuga, para cada uno de los 15 modelos de comparación "
        "(polinomial, Lasso, Elastic Net, PCR, SVR, KNN, árbol, Random Forest, Extra Trees, GBM, "
        "MLP y los 4 sobre residuos), con Bacardi para que sea rápido."),
}


# --- pruebas automáticas ----------------------------------------------------------------------

def correr_pruebas():
    """Corre pytest sobre todo tests/ y devuelve una fila por prueba con su resultado."""
    with tempfile.TemporaryDirectory() as carpeta:
        reporte = Path(carpeta) / "pytest.xml"
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        f"--junitxml={reporte}", str(RAIZ / "tests")],
                       cwd=RAIZ, capture_output=True, text=True)
        arbol = ET.parse(reporte)
    filas = []
    for caso in arbol.iter("testcase"):
        if caso.find("failure") is not None or caso.find("error") is not None:
            estado = "Falla"
        elif caso.find("skipped") is not None:
            estado = "Omitida"
        else:
            estado = "Pasa"
        filas.append({"archivo": caso.get("classname", "").split(".")[-1],
                      "prueba": caso.get("name"), "estado": estado,
                      "segundos": float(caso.get("time", 0))})
    return pd.DataFrame(filas)


def tabla_pruebas(pruebas):
    propias = pruebas[pruebas["archivo"] == "test_e_proyecciones_ron"].copy()
    propias["base"] = propias["prueba"].str.split("[").str[0]
    propias["caso"] = propias["prueba"].str.extract(r"\[(.*)\]")[0].fillna("")
    filas = []
    for base, grupo in propias.groupby("base", sort=False):
        titulo, que = PRUEBAS.get(base, (base, ""))
        casos = ", ".join(f"{c}: {e}" for c, e in zip(grupo["caso"], grupo["estado"]) if c)
        estado = "Pasa" if (grupo["estado"] == "Pasa").all() else "Revisar"
        filas.append(f"<tr><td><b>{html.escape(titulo)}</b><br><code>{base}</code></td>"
                     f"<td>{html.escape(que)}{'<br><span class=nota>' + html.escape(casos) + '</span>' if casos else ''}</td>"
                     f"<td class='{'ok' if estado == 'Pasa' else 'mal'}'>{estado}</td></tr>")
    return ("<table class='tabla texto'><thead><tr><th>Prueba</th><th>Qué revisa</th>"
            "<th>Resultado</th></tr></thead><tbody>" + "".join(filas) + "</tbody></table>")


# --- gráficas nuevas ----------------------------------------------------------------------

def _estilo(fig, titulo, alto=380, sufijo=""):
    fig.update_layout(
        title=dict(text=titulo, font=dict(color=TEXTO, size=15)), template="plotly_white",
        hovermode="x unified", height=alto,
        font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"),
        legend=dict(orientation="h", y=-0.2), margin=dict(l=55, r=15, t=50, b=60),
        yaxis=dict(gridcolor=REJILLA, ticksuffix=sufijo, rangemode="tozero"),
        xaxis=dict(gridcolor=REJILLA))
    return fig


def figura_minis(panel):
    minis = panel["litros"][SERIE_MINIS]["2017-01-01":"2021-12-01"]
    fig = go.Figure(go.Bar(x=minis.index, y=minis, marker_color=AZUL,
                           hovertemplate="%{x|%b %Y}: %{y:,.0f} L<extra></extra>"))
    fig.add_vline(x=pd.Timestamp("2019-08-01").timestamp() * 1000, line=dict(color="#f47230", dash="dash"))
    return _estilo(fig, "Ron mini (≤100 ml): litros por mes. La línea marca agosto de 2019", 330)


def cumplen_regla(vs_base, variable):
    """Modelos que cumplen la regla de la central: mejora > 0 en los horizontes 1 a 3, con
    todos los cortes y desde 2020 (6 casilleros)."""
    c = vs_base[(vs_base["variable"] == variable) & (vs_base["horizonte"] >= 1)]
    n, minimo = c.groupby("modelo").size(), c.groupby("modelo")["mejora_pts"].min()
    return [m for m in NOMBRES_MODELO if m in minimo.index and minimo[m] > 0 and n[m] == 6]


def figura_horizonte(horizonte):
    h = horizonte[horizonte["variable"] == "litros"]
    fig = go.Figure()
    for modelo, nombre in NOMBRES_MODELO.items():
        if modelo == "tendencia_reciente":  # solo 2 cortes: no es comparable en esta gráfica
            continue
        d = h[h["modelo"] == modelo].sort_values("horizonte")
        fig.add_trace(go.Scatter(
            x=d["horizonte"], y=d["mape"], mode="lines+markers", name=nombre,
            line=dict(color=COLORES_MODELO[modelo], width=2.5 if modelo == "ridge_var" else 2,
                      dash="dot" if modelo == "baseline" else None),
            hovertemplate=nombre + ": %{y:.1f}%<extra></extra>"))
    fig = _estilo(fig, "Error del total anual (MAPE) según qué tan lejos se proyecta", 400, "%")
    fig.update_xaxes(title=f"Años adelante (0 = el año en curso; 3 = como {ANIO_FINAL})", dtick=1)
    return fig


def figura_sesgo(reciente):
    r = reciente[(reciente["variable"] == "litros") & (reciente["horizonte"] >= 1)]
    fig = go.Figure()
    for periodo, trazo in [("2017-2022", "dot"), ("2023-2025", "solid")]:
        for modelo in ["baseline", "tendencia_larga", "ventana_reciente", "ridge_var"]:
            d = r[(r["periodo"] == periodo) & (r["modelo"] == modelo)].sort_values("horizonte")
            fig.add_trace(go.Scatter(
                x=d["horizonte"], y=d["sesgo_pct"], mode="lines+markers",
                name=f"{NOMBRES_MODELO[modelo]}, años {periodo}",
                line=dict(color=COLORES_MODELO[modelo], dash=trazo, width=2),
                hovertemplate=f"{NOMBRES_MODELO[modelo]} ({periodo}): %{{y:+.1f}}%<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=TEXTO_2, width=1))
    fig = _estilo(fig, "Sesgo: cuánto se pasó (+) o se quedó corto (−) cada modelo", 420, "%")
    fig.update_yaxes(rangemode="normal")
    fig.update_xaxes(title="Años adelante", dtick=1)
    return fig


def figura_cobertura(conformal):
    c = conformal[(conformal["variable"] == "litros") & (conformal["modelo"] != "tendencia_reciente")]
    fig = go.Figure()
    for nivel, color in [(80, "#f47230"), (95, "#257de0")]:
        d = c[c["nivel_pct"] == nivel]
        fig.add_trace(go.Scatter(
            x=[f"{NOMBRES_MODELO[m]} · h{h}" for m, h in zip(d["modelo"], d["horizonte"])],
            y=d["cobertura_pct"], mode="markers", name=f"Intervalo al {nivel}%",
            marker=dict(color=color, size=8),
            hovertemplate=f"Nominal {nivel}%: " + "%{y:.1f}%<extra></extra>"))
        fig.add_hline(y=nivel, line=dict(color=color, dash="dash", width=1))
    fig = _estilo(fig, "Cobertura observada de los intervalos (las líneas son la cobertura nominal)", 420, "%")
    fig.update_yaxes(range=[60, 100])
    fig.update_xaxes(showticklabels=False, title="Cada punto: un modelo y un horizonte")
    return fig


# --- helpers ------------------------------------------------------------------------------

def num(x, dec=1):
    return f"{x:,.{dec}f}"


def valor(df, **filtros):
    d = df
    for k, v in filtros.items():
        d = d[d[k] == v]
    return float(d.iloc[0]) if isinstance(d, pd.Series) else d


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
    panel = cargar_panel()
    real = anual(panel)
    proy = pd.read_csv(REPORTES / "e_ron_proyecciones.csv")
    horizonte = pd.read_csv(REPORTES / "e_ron_validacion_horizonte.csv")
    reciente = pd.read_csv(REPORTES / "e_ron_validacion_reciente.csv")
    por_serie = pd.read_csv(REPORTES / "e_ron_validacion_resumen.csv")
    conformal = pd.read_csv(REPORTES / "e_ron_conformal.csv")
    coherencia = pd.read_csv(REPORTES / "e_ron_coherencia.csv")
    tendencias = pd.read_csv(REPORTES / "e_ron_tendencias.csv")
    conformal_series = pd.read_csv(REPORTES / "e_ron_conformal_series.csv")
    otros = pd.read_csv(REPORTES / "e_ron_otros_modelos.csv").set_index(["modelo", "horizonte"])
    print("Corriendo las pruebas automáticas (≈2 min)…")
    pruebas = correr_pruebas()


    # Números que cita el texto (todos salen de los archivos).
    vs_base = pd.read_csv(REPORTES / "e_ron_validacion_vs_baseline.csv")
    central, central_usd = central_de(proy), central_de(proy, "venta_usd")
    nombre_central = NOMBRES_MODELO[central]
    hl = horizonte[horizonte["variable"] == "litros"].set_index(["modelo", "horizonte"])
    mape = lambda m, h: hl.loc[(m, h), "mape"]  # noqa: E731
    vb = vs_base[vs_base["variable"] == "litros"].set_index(["periodo", "modelo", "horizonte"])
    mej = lambda p, m, h: vb.loc[(p, m, h)]  # noqa: E731
    TODOS, D2020 = "todos los cortes", "cortes de 2020 en adelante"
    rec = reciente[reciente["variable"] == "litros"].set_index(["periodo", "modelo", "horizonte"])
    pf = proy[(proy["variable"] == "litros") & (proy["anio"] == ANIO_FINAL)].set_index(["serie", "escenario"])
    cambio = lambda s, e: pf.loc[(s, e), "cambio_vs_2025_pct"]  # noqa: E731
    # Dólares: la variable principal del contrato (como en Ramsés).
    pf_usd = proy[(proy["variable"] == "venta_usd") & (proy["anio"] == ANIO_FINAL)].set_index(["serie", "escenario"])
    cambio_usd = lambda s, e: pf_usd.loc[(s, e), "cambio_vs_2025_pct"]  # noqa: E731
    nombre_central_usd = NOMBRES_MODELO[central_usd]
    precio = anual(panel, "venta_usd")["Ron"] / anual(panel, "litros")["Ron"]
    precio_19_25 = (precio.loc[2025] / precio.loc[2019] - 1) * 100
    cl = conformal[(conformal["variable"] == "litros") & (conformal["modelo"] == central)]
    cob80, cob95 = cl[cl["nivel_pct"] == 80]["cobertura_pct"], cl[cl["nivel_pct"] == 95]["cobertura_pct"]
    q_c = cl[cl["nivel_pct"] == 80].set_index("horizonte")["q_relativo_pct"]
    cohf = coherencia[coherencia["anio"] == ANIO_FINAL].set_index(["revision", "escenario"])["diferencia_pct"]
    minis = panel["litros"][SERIE_MINIS]
    tend = tendencias.pivot(index="serie", columns="escenario", values="tendencia_anual_pct")
    malibu = proy[(proy["variable"] == "litros") & (proy["serie"] == "Malibu")
                  & (proy["escenario"] == "tendencia_larga")].set_index("anio")["valor"]
    total = len(pruebas)
    pasan = int((pruebas["estado"] == "Pasa").sum())
    propias = pruebas[pruebas["archivo"] == "test_e_proyecciones_ron"]
    cumple = otros.reset_index()
    cumplen_clase = sorted(cumple.loc[cumple["cumple_regla"] == True, "modelo"].unique())  # noqa: E712
    # Solo los 15 de comparación (los modelos principales ya se discuten aparte).
    otros_cumplen = [NOMBRES_CLASE[m][0] for m in cumplen_clase if m not in NOMBRES_MODELO]

    # Tablas.
    principales = [m for m in NOMBRES_MODELO if m != "tendencia_reciente"]
    t_hor = (horizonte[horizonte["variable"] == "litros"]
             .pivot(index="horizonte", columns="modelo", values="mape")[principales])
    t_hor.columns = [NOMBRES_MODELO[c] for c in t_hor.columns]
    t_hor = t_hor.reset_index().rename(columns={"horizonte": "Años adelante"})
    t_vb = vs_base[(vs_base["variable"] == "litros") & (vs_base["horizonte"] >= 1)].copy()
    t_vb["txt"] = (t_vb["mejora_pts"].map("{:+.1f}".format) + " ± "
                   + t_vb["mejora_de"].map("{:.1f}".format) + " (" + t_vb["n_cortes"].astype(str)
                   + " cortes, gana en " + t_vb["cortes_que_gana_pct"].map("{:.0f}".format) + "%)")
    t_vb = t_vb.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt",
                            aggfunc="first")
    t_vb = t_vb[[m for m in NOMBRES_MODELO if m in t_vb.columns]]
    t_vb.columns = [NOMBRES_MODELO[c] for c in t_vb.columns]
    t_vb = t_vb.reset_index().rename(columns={"periodo": "Cortes", "horizonte": "Años adelante"})
    ps = por_serie[(por_serie["variable"] == "litros") & (por_serie["horizonte"] == 3)
                   & por_serie["modelo"].isin(["baseline", "tendencia_larga", central])]
    ps = ps.pivot(index="serie", columns="modelo", values="mape").reindex(SERIES)
    ps.columns = [NOMBRES_MODELO[c] for c in ps.columns]
    ps = ps.reset_index().rename(columns={"serie": "Serie"})
    t_tend = tend.reindex(SERIES)[["tendencia_larga", "tendencia_reciente", "ventana_reciente"]].reset_index()
    t_tend.columns = ["Serie", "Ridge desde 2012 (% por año)",
                      "Ridge con quiebre: pendiente desde 2022 (% por año)",
                      "Ridge, últimos 5 años (% por año)"]
    filas_otros = []
    for m, (nombre, nb) in NOMBRES_CLASE.items():
        fila = {"Modelo": nombre, "Del curso": nb}
        for h in [1, 3]:
            o = otros.loc[(m, h)]
            fila[f"MAPE {h} año{'s' if h > 1 else ''} %"] = o["mape"]
            for etiqueta, col in [("todos los cortes", "todos"), ("desde 2020", "desde_2020")]:
                fila[f"Mejora {h}a, {etiqueta}"] = (
                    "—" if m == "baseline" else f"{o[f'mejora_{col}']:+.1f} ± {o[f'de_{col}']:.1f}")
        fila["¿Cumple la regla?"] = ("—" if m == "baseline"
                                     else ("sí" if m in cumplen_clase else "no"))
        filas_otros.append(fila)
    t_otros = pd.DataFrame(filas_otros)
    mo = lambda m, h: otros.loc[(m, h), "mape"]  # noqa: E731
    cs = conformal_series[(conformal_series["variable"] == "litros")
                          & (conformal_series["modelo"] == central)].set_index("serie").reindex(SERIES)
    t_cs = pd.DataFrame({
        "Serie": SERIES, "Factor de la serie": cs["factor"].to_numpy(),
        "Cobertura 80%, ancho común": cs["cobertura_comun_80_pct"].to_numpy(),
        "Cobertura 80%, solo errores de la serie (Ramsés)": cs["cobertura_ramses_80_pct"].to_numpy(),
        "Cobertura 80%, normalizado (oficial)": cs["cobertura_80_pct"].to_numpy(),
        "Cobertura 95%, normalizado (oficial)": cs["cobertura_95_pct"].to_numpy()})
    cs12 = cs.drop(index=SERIE_MINIS)
    filas_f = []
    for s in SERIES:
        f = pf.loc[(s, central)]
        fila = {"Serie": s, "2025 real (mil L)": real.loc[2025, s] / 1e3,
                f"Central {ANIO_FINAL} (mil L)": f["valor"] / 1e3,
                "Central cambio %": f["cambio_vs_2025_pct"],
                "Central IC 80%": f"{f['li_80'] / 1e3:,.0f}–{f['ls_80'] / 1e3:,.0f}"}
        for e, corto in [("tendencia_larga", "Escenario larga"),
                         ("tendencia_reciente", "Escenario reciente")]:
            fila[f"{corto} cambio %"] = pf.loc[(s, e), "cambio_vs_2025_pct"]
        filas_f.append(fila)
    t_final = pd.DataFrame(filas_f)
    t_coh = coherencia[(coherencia["anio"] == ANIO_FINAL) & coherencia["escenario"].isin(
        [central, "tendencia_larga", "tendencia_reciente"])].copy()
    t_coh["revision"] = t_coh["revision"].map({
        "lineas_vs_ron": "Suma de las 4 líneas vs. ron",
        "bacardi_lineas_x_parte": "Bacardi por líneas × su parte vs. Bacardi directo"})
    t_coh["escenario"] = t_coh["escenario"].map(NOMBRES_MODELO)
    t_coh = t_coh[["revision", "escenario", "directo", "de_abajo_hacia_arriba", "diferencia_pct"]]
    t_coh.columns = ["Revisión", "Modelo", "Proyección directa (L)", "Armada por partes (L)",
                     "Diferencia %"]
    # Investigación: cambio 2021 → 2025 en Iowa (de nuestros datos) para comparar con EE. UU.
    cambio_iowa = lambda s: (real.loc[2025, s] / real.loc[2021, s] - 1) * 100  # noqa: E731
    t_iowa = pd.DataFrame({"Serie (Iowa, litros)": ["Ron", "Ron blanco", "Ron especiado",
                                                     "Ron saborizado", "Ron oro / añejo", "Bacardi"]})
    t_iowa["2021 (mil L)"] = [real.loc[2021, s] / 1e3 for s in t_iowa.iloc[:, 0]]
    t_iowa["2025 (mil L)"] = [real.loc[2025, s] / 1e3 for s in t_iowa.iloc[:, 0]]
    t_iowa["Cambio 2021 → 2025 %"] = [cambio_iowa(s) for s in t_iowa.iloc[:, 0]]

    graficas_series = []
    for grupo, series_grupo in GRUPOS.items():
        figs = "".join(
            f"<div>{figura(s, real, proy).to_html(full_html=False, include_plotlyjs=False)}</div>"
            for s in series_grupo)
        graficas_series.append(f"<div class='rejilla'>{figs}</div>")

    def fig(f):
        return f.to_html(full_html=False, include_plotlyjs=False)

    leyenda = " &nbsp; ".join(
        [f'<span style="color:{AZUL}">━━</span> Real']
        + [f'<span style="color:{c}">{"┈┈" if t == "dot" else "━━"}</span> {n}'
           for _, n, c, t in lineas(proy).values()]
        + ['<span style="color:#bbb">██</span> Intervalo al 80% de la central'])
    m1 = mej(D2020, central, 1)
    vb_usd = vs_base[vs_base["variable"] == "venta_usd"].set_index(["periodo", "modelo", "horizonte"])
    m1_usd = vb_usd.loc[(D2020, central_usd, 1)]
    cumplen_l = [NOMBRES_MODELO[m] for m in cumplen_regla(vs_base, "litros")]
    cumplen_u = [NOMBRES_MODELO[m] for m in cumplen_regla(vs_base, "venta_usd")]
    # ridge_var: Ridge deja los rezagos casi en cero; su intercepto es el crecimiento promedio.
    sistema = [s for s in SERIES if s != SERIE_MINIS]
    coef_rv = ramses.coeficientes_ridge_var(panel["litros"][sistema], panel.index.max())
    crec_rv = (np.exp(coef_rv["intercepto"]) - 1) * 100
    rezago_max = coef_rv[[c for c in coef_rv.columns if c.startswith("g12_")]].abs().max().max()
    A = ANIO_FINAL

    html_doc = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3 (ron): resultados y pruebas de las proyecciones a {A}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1150px;margin:2rem auto;padding:0 1.2rem;line-height:1.6}}
h1{{margin-bottom:0.2rem}} h2{{margin-top:2.6rem;border-bottom:2px solid #eee;padding-bottom:0.3rem}} h3{{margin-top:1.8rem}}
.sub{{color:#666;margin-top:0}}
.tabla{{border-collapse:collapse;font-size:0.84rem;margin:0.8rem 0}}
.tabla th,.tabla td{{padding:5px 10px;border-bottom:1px solid #e6e6e6;text-align:right;vertical-align:top}}
.tabla th{{color:#666;font-weight:600}} .tabla td:first-child,.tabla th:first-child{{text-align:left}}
.tabla.texto td{{text-align:left}} .ok{{color:#1a7f37;font-weight:700}} .mal{{color:#c62828;font-weight:700}}
.nota{{color:#666;font-size:0.88rem}} .leyenda{{font-size:0.85rem;color:#444}}
.rejilla{{display:grid;grid-template-columns:repeat(auto-fit,minmax(500px,1fr));gap:0.5rem}}
.caja{{background:#f6f8fa;border-left:4px solid #257de0;padding:0.7rem 1.1rem;margin:1rem 0}}
.aviso{{background:#fff6ef;border-left:4px solid #f47230;padding:0.7rem 1.1rem;margin:1rem 0}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:0.8rem;margin:1rem 0}}
.kpi{{border:1px solid #e6e6e6;border-radius:6px;padding:0.7rem 1rem}} .kpi b{{font-size:1.5rem;display:block}}
code{{background:#f3f3f3;padding:0 4px;border-radius:3px;font-size:0.9em}}
nav a{{margin-right:1rem;font-size:0.9rem}}
</style></head><body>

<h1>Proyecciones del ron en Iowa a {A}: resultados y pruebas</h1>
<p class="sub">Parte 3 del proyecto, sección del ron: el ron y sus cuatro líneas, sus formatos, y Bacardi,
Captain Morgan y Malibu. Homologada con la parte del mercado, el tequila, el whisky y el vodka
(<code>src/e_proyecciones/</code>): mismo horizonte, misma validación, misma regla para la central y mismas
columnas de salida. Generado por <code>src/e_proyecciones_ron/informe.py</code>; todos los números salen de
<code>data/</code> y <code>reports/</code>.</p>
<nav><a href="#resumen">Resumen</a><a href="#que">Qué se estima</a><a href="#modelos">Modelos</a><a href="#resultados">Resultados</a>
<a href="#investigacion">Investigación</a><a href="#pruebas">Pruebas</a><a href="#automaticas">Pruebas automáticas</a><a href="#descartado">Lo que se descartó</a><a href="#limites">Limitaciones</a><a href="#referencias">Referencias</a></nav>

<h2 id="resumen">1. Resumen</h2>
<div class="kpis">
<div class="kpi">Ron total en {A} vs. 2025<b>{cambio('Ron', central):+.0f}%</b><span class="nota">central ({nombre_central}); escenarios {cambio('Ron', 'tendencia_larga'):+.0f}% (larga) y {cambio('Ron', 'tendencia_reciente'):+.0f}% (reciente)</span></div>
<div class="kpi">Bacardi en {A} vs. 2025<b>{cambio('Bacardi', central):+.0f}%</b><span class="nota">{num(pf.loc[('Bacardi', central), 'valor'] / 1e3, 0)} mil L (IC 80%: {num(pf.loc[('Bacardi', central), 'li_80'] / 1e3, 0)} a {num(pf.loc[('Bacardi', central), 'ls_80'] / 1e3, 0)})</span></div>
<div class="kpi">Error a 3 años, central vs. baseline<b>{num(mape(central, 3))}% vs. {num(mape('baseline', 3))}%</b><span class="nota">MAPE del total anual en la validación</span></div>
<div class="kpi">Ron en dólares, {A} vs. 2025<b>{cambio_usd('Ron', central_usd):+.0f}%</b><span class="nota">central en dólares ({nombre_central_usd}); Bacardi {cambio_usd('Bacardi', central_usd):+.0f}%, {num(pf_usd.loc[('Bacardi', central_usd), 'valor'] / 1e6, 1)} millones (IC 80%: {num(pf_usd.loc[('Bacardi', central_usd), 'li_80'] / 1e6, 1)} a {num(pf_usd.loc[('Bacardi', central_usd), 'ls_80'] / 1e6, 1)})</span></div>
<div class="kpi">Pruebas automáticas<b>{pasan} de {total}</b><span class="nota">pasan (todo el repo)</span></div>
</div>
<ul>
<li><b>En litros, la central es la {nombre_central}</b>, elegida con la regla común con la parte de Ramsés: un
modelo reemplaza al baseline (repetir los últimos 12 meses) solo si le gana en promedio en todos los horizontes de 1
a 3 años, con todos los cortes y con los de 2020 en adelante. En litros, en el mercado, el tequila, el whisky y el
vodka ninguno la cumple; en el ron, sí. Con ella el ron cae {abs(cambio('Ron', central)):.0f}% de 2025 a {A} y Bacardi
{abs(cambio('Bacardi', central)):.0f}%; con el baseline caerían {abs(cambio('Ron', 'baseline')):.1f}% y
{abs(cambio('Bacardi', 'baseline')):.1f}%.</li>
<li><b>Su ventaja sobre el baseline:</b> con cortes desde 2020 mejora {m1['mejora_pts']:+.1f} ±
{m1['mejora_de']:.1f} puntos de MAPE a 1 año ({int(m1['n_cortes'])} cortes; gana en {m1['cortes_que_gana_pct']:.0f}% de
ellos), y {mej(D2020, central, 2)['mejora_pts']:+.1f} y {mej(D2020, central, 3)['mejora_pts']:+.1f} a 2 y 3 años. En
litros cumplen la regla: {', '.join(cumplen_l)}; la central es la de mayor mejora promedio.</li>
<li><b>Qué hace la {nombre_central}.</b> Modela el crecimiento interanual de cada serie con el crecimiento de hace
12 meses de las 12 series (la idea de un VAR), más pandemia y calendario. Ridge deja esos rezagos casi en cero
(coeficiente máximo {rezago_max:.2f}, estandarizado), así que en la práctica la proyección <b>crece al ritmo
interanual promedio desde 2014</b>: {crec_rv['Ron']:+.1f}% al año en el ron y {crec_rv['Bacardi']:+.1f}% en Bacardi.
No sigue la caída acelerada de 2021–2025 (ver §4.4 y §5.4).</li>
<li><b>En dólares</b> (la variable principal de la tabla de salida, como en la parte de Ramsés) la regla elige el
<b>{nombre_central_usd}</b>, el mismo modelo que la central en dólares de Ramsés; lo cumple por poco (a 1 año, desde
2020: {m1_usd['mejora_pts']:+.1f} ± {m1_usd['mejora_de']:.1f} puntos). Con él el ron cambia
{cambio_usd('Ron', central_usd):+.1f}% de 2025 a {A} y Bacardi {cambio_usd('Bacardi', central_usd):+.1f}%.</li>
<li><b>Por qué dólares y litros dan cifras distintas.</b> Por dos razones:
<ul>
<li><b>Precio:</b> con el mismo modelo, los dólares caen menos que los litros. Con el baseline, el ron cambia
{cambio_usd('Ron', 'baseline'):+.1f}% en dólares y {cambio('Ron', 'baseline'):+.1f}% en litros; con la {nombre_central},
{cambio_usd('Ron', central):+.1f}% y {cambio('Ron', central):+.1f}%. El precio por litro del ron subió {precio_19_25:.1f}% de
2019 a 2025 (de {num(precio.loc[2019], 2)} a {num(precio.loc[2025], 2)} dólares por litro).</li>
<li><b>Modelo:</b> en dólares la central es el ensamble, que crece a la mitad del ritmo del ridge_var.</li>
</ul></li>
<li><b>Criterio de la central: el modelo que mejor predice cada serie, no el mismo modelo en todas las partes</b>
(decisión de Miranda, 12 de diciembre). Por eso se probaron como candidatos los 5 modelos de la parte de Ramsés,
con su código (<code>modelos_ramses.py</code>); se definieron con otras series, así que para el ron son una prueba
fuera de muestra. La regla eligió su <code>ridge_var</code> en litros y su <code>ensamble</code> en dólares; su
<code>ridge_tendencia</code> y su <code>gbm_var</code> no la cumplen. En la parte de Ramsés la central en litros es
el baseline; en el ron, el <code>ridge_var</code>: las dos aplican la misma regla a sus propias series.</li>
<li><b>Bacardi cae porque su línea principal, el ron blanco, cae</b> ({cambio('Ron blanco', central):+.0f}% en la
central).</li>
<li><b>Escenarios</b> (sin intervalo, como en Ramsés): si el ron regresa a su tendencia de 2012–2026, cambia
{cambio('Ron', 'tendencia_larga'):+.0f}% (larga); si sigue la pendiente de después de 2022, cambia
{cambio('Ron', 'tendencia_reciente'):+.0f}% (reciente).</li>
<li><b>Se probaron los modelos de regresión del curso</b> (§5.3). De esos 15, la regla la cumple:
{', '.join(otros_cumplen) or 'ninguno'}. No se usa como central porque salió de comparar 15 modelos más, y
entre tantos alguno gana por suerte (Ramsés tampoco elige la central entre los de comparación).</li>
<li><b>Hay que leerlos con cautela:</b> en 2023–2025 todos los modelos se pasaron. El riesgo está hacia abajo.</li>
</ul>

<h2 id="que">2. Qué se estima</h2>
<div class="caja">Los <b>litros que se venderán cada año de 2026 a {A}</b> en 13 series del ron de Iowa: una
central con intervalo (al 80% y al 95%) y dos escenarios. Es el mismo horizonte que la parte de Ramsés: el
cierre de 2026 y 3 años más (antes este trabajo llegaba a 2030; a 4 años solo había 6 cortes para validar).
Los dólares, la variable principal del contrato en la parte de Ramsés, también van en la salida y en la
tabla 4.2 (en dólares la central es {NOMBRES_MODELO[central_usd]}). 2026 es el año en curso: enero–octubre son reales y noviembre–diciembre se
estiman.</div>
<table class="tabla texto"><thead><tr><th>Grupo</th><th>Series</th></tr></thead><tbody>
<tr><td>Ron</td><td>Todo el ron</td></tr>
<tr><td>Líneas</td><td>Blanco, especiado, saborizado, oro / añejo</td></tr>
<tr><td>Formatos</td><td>Mini (≤100 ml), 200–375 ml, 750 ml, 1 L, 1.75 L o más</td></tr>
<tr><td>Marcas</td><td>Bacardi, Captain Morgan, Malibu</td></tr></tbody></table>
<p><b>Datos:</b> <code>data/iowa_mensual_marca.parquet</code>, ventas del estado de Iowa a las tiendas
(<i>sell-in</i>), de enero de 2012 a octubre de 2026: {len(panel)} meses por serie. Se modela por mes y luego se
suman los meses de cada año, como Ramsés. Mismas definiciones que el EDA.</p>
<p><b>Salida:</b> <code>data/proyecciones_2029_ron.parquet</code>, con las columnas de
<code>data/proyecciones_2029.parquet</code> de Ramsés (<code>serie, anio, variable, escenario, modelo, valor,
li_80, ls_80</code>) más <code>grupo, li_95, ls_95</code>, con <code>variable</code> = <code>venta_usd</code> (la
principal, como en Ramsés) y <code>litros</code>. Las dos tablas se pueden juntar.</p>

<h2 id="modelos">3. Modelos</h2>
<p>Los seis modelos propios usan <b>solo variables temporales</b>: cada mes se predice con su calendario, sin
rezagos de la propia serie ni modelos de series de tiempo. Además se prueban los dos modelos de la parte de
Ramsés que ganan la regla (al final de la tabla), que sí usan el crecimiento de hace 12 meses. Las variables de
los modelos propios son:</p>
<table class="tabla texto"><thead><tr><th>Variable</th><th>Qué capta</th></tr></thead><tbody>
<tr><td>Tendencia (años desde 2012)</td><td>El cambio de largo plazo; en logaritmo, su coeficiente es un % por año.</td></tr>
<tr><td>Quiebre: años desde enero de 2022 (0 antes)</td><td>Solo en el escenario reciente: la pendiente de después de la pandemia (el <code>t_post</code> de Ramsés).</td></tr>
<tr><td>Mes del año (11 indicadoras)</td><td>La estacionalidad: diciembre vende más que enero.</td></tr>
<tr><td>Días hábiles y festivos</td><td>Un mes con más días de surtido vende más.</td></tr>
<tr><td>Pandemia (mar 2020 – dic 2021)</td><td>El salto de 2020–2021; vale 0 en el futuro. Misma definición que Ramsés.</td></tr>
<tr><td>Registro de minis (desde ago 2019)</td><td>Solo en minis: el cambio en cómo se registraban (ver §5.1).</td></tr></tbody></table>
<p>Todos los modelos predicen el <b>logaritmo de los litros</b>, así la tendencia es un % constante y la
proyección nunca es negativa. Se comparan ocho (No Free Lunch: se elige comparando):</p>
<table class="tabla texto"><thead><tr><th>Modelo</th><th>Cómo funciona</th><th>Papel</th><th>Del curso</th></tr></thead><tbody>
<tr><td>Baseline</td><td>Cada mes futuro vale lo mismo que en los últimos 12 meses. Idéntico al <code>ingenuo</code> de Ramsés (se comprobó con su código).</td><td>Vara mínima</td><td>Notebook 01</td></tr>
<tr><td>Regresión lineal</td><td>Mínimos cuadrados con las variables de arriba.</td><td>Comparación</td><td>Notebook 02</td></tr>
<tr><td>Ridge desde 2012</td><td>Regresión con penalización α·Σβ², escalamiento dentro de un Pipeline y α elegido con validación cruzada temporal. Entrena con todo desde 2012.</td><td>Escenario larga</td><td>Notebooks 04, 05, 09</td></tr>
<tr><td>Ridge, últimos 5 años</td><td>La misma Ridge, entrenada solo con los últimos 60 meses (en la proyección final: nov 2021 – oct 2026).</td><td>Comparación (era la central antes de probar los modelos de Ramsés)</td><td>Notebooks 04, 05, 09</td></tr>
<tr><td>Ridge con quiebre en 2022</td><td>La Ridge desde 2012 con una segunda pendiente desde enero de 2022. Es la definición del escenario reciente de Ramsés. Solo se valida con cortes de 2023 y 2024.</td><td>Escenario reciente</td><td>Notebooks 04, 05, 09</td></tr>
<tr><td>Ridge + Gradient Boosting</td><td>La Ridge da la tendencia; el boosting aprende lo que queda en los residuos solo con calendario.</td><td>Comparación</td><td>Notebooks 06, 08, 16</td></tr>
<tr><td>Ridge sobre crecimientos (<code>ridge_var</code>, de Ramsés)</td><td>Ridge sobre el crecimiento interanual de cada serie con los crecimientos de hace 12 meses de las 12 series, la pandemia y el cambio en días hábiles; se proyecta año por año. Código de Ramsés sin cambios. Los minis se proyectan solos, con los meses desde su cambio de registro.</td><td><b>Central en litros</b> (por la regla)</td><td>Notebooks 04, 05, 09</td></tr>
<tr><td>Ensamble (de Ramsés)</td><td>El promedio mes a mes del baseline y el <code>ridge_var</code>.</td><td><b>Central en dólares</b> (por la regla)</td><td>Notebook 16 (ensambles)</td></tr>
</tbody></table>
<p class="nota">Diferencia con Ramsés: sus escenarios usan el <code>ridge_var</code> (sin y con régimen posterior a
2022); aquí siguen siendo la Ridge con tendencia, desde 2012 y con quiebre en 2022. El método completo está en
<code>src/e_proyecciones_ron/METODO.md</code>.</p>

<h2 id="resultados">4. Resultados</h2>
<h3>4.1 Proyecciones por serie</h3>
<p class="leyenda">{leyenda}</p>
<h4>El ron y sus cuatro líneas</h4>{graficas_series[0]}{graficas_series[1]}
<h4>Los formatos del ron</h4>{graficas_series[2]}
<h4>Bacardi, Captain Morgan y Malibu</h4>{graficas_series[3]}

<h3>4.2 Tabla de {A}</h3>
<p class="nota"><b>En dólares</b> (millones de dólares corrientes), la variable principal del contrato, como en
la parte de Ramsés. Central en dólares: {NOMBRES_MODELO[central_usd]} (la regla se aplica por variable). Los
dólares mezclan volumen y precio. Cambio contra 2025 real; IC 80% de la central.</p>
{tabla_html(tabla_final(proy, variable="venta_usd"))}
<p class="nota"><b>En litros</b> (miles de litros). Cambio contra 2025 real. IC 80% = intervalo conformal al 80% de la central; los
escenarios no llevan intervalo. El intervalo de los minis es aproximado.</p>
{tabla_html(t_final)}

<h3>4.3 La tendencia que estimó cada Ridge</h3>
<p>El coeficiente de la tendencia, convertido a % por año, ya descontados el mes, los días hábiles, los festivos y
la pandemia. Con la pendiente posterior a 2022 y con los últimos 5 años casi todas las series caen; con la
tendencia desde 2012, el saborizado, los formatos chicos, el 1.75 L y Malibu crecen, porque pesan sus años de
crecimiento de 2012 a 2021.</p>
{tabla_html(t_tend)}

<h3 id="investigacion">4.4 Investigación: ¿lo que pasa en Iowa pasa en todo Estados Unidos?</h3>
<p>Iowa es un estado de control: el estado es el único mayorista y publica cada venta. Eso permite medir con
detalle algo que en el resto del país solo se ve en estimaciones de la industria. Comparamos lo que muestran
nuestros datos con fuentes externas:</p>
{tabla_html(t_iowa)}
<table class="tabla texto"><thead><tr><th>Lo que dicen fuentes externas (EE. UU.)</th><th>Lo que muestran los datos de Iowa</th></tr></thead><tbody>
<tr><td>El volumen de ron en EE. UU. cayó de ~23 a 18.2 millones de cajas entre 2021 y 2025: <b>−20.9%</b>
(Impact Databank, citado por Vinetur [1]).</td>
<td>El ron en Iowa cayó <b>{cambio_iowa('Ron'):.1f}%</b> entre 2021 y 2025: prácticamente la misma caída. No es
un fenómeno local.</td></tr>
<tr><td>La caída viene sobre todo del <b>ron blanco</b> de alto volumen, en venta para llevar
(<i>off-premise</i>), según ejecutivos de la industria [1].</td>
<td>El ron blanco cayó <b>{cambio_iowa('Ron blanco'):.1f}%</b>, y estos datos son justamente venta a tiendas
(<i>off-premise</i>). Bacardi, que es mayormente blanco, cayó {cambio_iowa('Bacardi'):.1f}%.</td></tr>
<tr><td>El ron añejo aguanta un poco mejor que el blanco (−6.1% contra −7% en el último año, según Southern
Glazer's [1]); en bares, el ron ligero pierde participación y el dorado y el oscuro ganan (NielsenIQ [2]).</td>
<td>En Iowa no se ve ese refugio: el oro / añejo cayó {cambio_iowa('Ron oro / añejo'):.1f}%, tanto o más que el
blanco.</td></tr>
<tr><td>En bares y restaurantes, el ron bajó a 8.8% de las ventas de destilados, con volumen −6.8%; solo
crecen los niveles ultra y lujo, todavía chicos (NielsenIQ, 52 semanas a sep. 2025 [2]).</td>
<td>Nuestros datos no incluyen bares, así que no se puede comparar directo; es una limitación del proyecto.</td></tr>
<tr><td>Todo el mercado de destilados se enfrió en 2025: ingresos −2.2% (36.4 mil millones de dólares), mientras
los cocteles listos para tomar (RTD) con destilado crecieron 16.4%, y el tequila/mezcal bajó 4.1% en ingresos
(DISCUS [3]).</td>
<td>Es el mismo ambiente en el que el ron en Iowa acelera su caída: parte del consumo se mueve a otros formatos y
categorías.</td></tr>
</tbody></table>
<div class="caja"><b>Qué significa para las proyecciones.</b> Que Iowa caiga lo mismo que todo el país después
de 2021 sugiere que la caída reciente es un cambio del mercado de EE. UU. y no un accidente de Iowa. Lo
respalda mejor el escenario reciente. La central (la {nombre_central}, que crece al ritmo promedio desde 2014)
cae menos: si la caída de 2021–2025 sigue, la central se queda corta. El escenario largo, que supone que el ron
regresa a su tendencia de 2012–2026, es el menos respaldado.</div>

<h2 id="pruebas">5. Pruebas realizadas</h2>

<h3>5.1 Revisión de los datos</h3>
<ul>
<li><b>Sin huecos:</b> las 13 series tienen los {len(panel)} meses, sin faltantes ni ceros. Si faltara uno, el código
se detiene: no se interpola.</li>
<li><b>Las líneas suman el ron:</b> blanco + especiado + saborizado + oro / añejo = ron total, en cada año.</li>
<li><b>Cifra de control:</b> Bacardi vendió {num(real.loc[2025, 'Bacardi'] / 1e3, 0)} mil litros en 2025, igual
que el EDA.</li>
<li><b>El corte de los minis:</b> los minis pasan de {num(minis['2019-07-01'], 0)} L en julio de 2019 a
{num(minis['2019-08-01'], 0)} L en agosto y se quedan en ese nivel. Es el cambio en cómo se registraban
(<code>HANDOFF.md</code> §4, trampa 3), no venta perdida. <b>El EDA dice que los litros de minis sí son
comparables; esta gráfica muestra que no.</b> Se corrige con la variable de registro.</li>
</ul>
{fig(figura_minis(panel))}

<h3>5.2 Validación en la misma posición que la proyección</h3>
<div class="caja"><b>Cómo se hizo</b> (igual que Ramsés). Se repitió en el pasado la misma situación de la
proyección real. Para cada octubre de 2017 a 2024 se entrenó cada modelo <b>solo con los datos hasta ese mes</b>
(incluida la elección de sus parámetros) y se proyectó hasta 2025. Después se comparó el total de cada año con lo
que de verdad se vendió. "Años adelante" 0 es el año del corte (10 meses reales + 2 proyectados, como 2026); 3 es
la distancia de {A}. Son 8 cortes a 0 y 1 año, 7 a 2 años y 6 a 3 años; la Ridge con quiebre en 2022 solo tiene
los cortes de 2023 y 2024.</div>
{fig(figura_horizonte(horizonte))}
{tabla_html(t_hor)}
<p class="nota">MAPE % del total anual, litros, 12 series sin minis.</p>
<h4>Mejora contra el baseline y la regla de la central</h4>
<p>Las 12 series no son independientes: el ron contiene a sus líneas, formatos y marcas, y sus errores se mueven
juntos. Como en Ramsés, en cada corte se promedia el error de las 12 series y la dispersión se mide entre cortes.
La regla, fijada de antemano en su parte, pide que el modelo mejore en promedio en los horizontes 1, 2 y 3, con
todos los cortes y con los de 2020 en adelante.</p>
{tabla_html(t_vb)}
<p class="nota">Puntos de MAPE (positivo = menos error que el baseline), promedio ± desviación entre cortes.</p>
<div class="aviso"><b>Qué dice la tabla.</b> Mejoran en los seis casilleros: {', '.join(cumplen_l)}. La de mayor
mejora promedio es la {nombre_central}: es la central. La Ridge desde 2012 y la regresión lineal tienen ventaja a 2 y
3 años, pero a 1 año empatan o pierden ({mej(D2020, 'tendencia_larga', 1)['mejora_pts']:+.1f} con cortes desde 2020).
La ventaja de la central a 1 año ({m1['mejora_pts']:+.1f} ± {m1['mejora_de']:.1f}) es chica frente a su dispersión. A
diferencia del mercado, en el ron los cortes de 2020 y 2021 castigan al baseline, que repite años de la pandemia;
parte de la ventaja de los modelos a 2–3 años viene de ahí.</div>

<h3>5.3 Los demás modelos del curso</h3>
<p>Se probaron los modelos de regresión del temario, los mismos que compara Ramsés salvo LightGBM (no está
instalado en esta máquina; HistGradientBoosting y GBM cubren el boosting), con la misma validación, las mismas
variables temporales y el logaritmo de los litros (<code>modelos_clase.py</code> y <code>otros_modelos.py</code>).
Ramsés los corre sobre crecimientos con rezagos; aquí, sobre niveles con variables temporales:
<b>directos</b> (reciben también la tendencia) y <b>sobre los residuos</b> de la Ridge. La red neuronal es
<code>MLPRegressor</code> de scikit-learn, porque TensorFlow no está en el entorno del equipo. Los hiperparámetros
se eligieron con validación cruzada temporal, solo con los meses de entrenamiento.</p>
{tabla_html(t_otros)}
<p class="nota">MAPE % del total anual, 12 series sin minis. Mejora = MAPE del baseline − MAPE del modelo, en
puntos, promedio ± desviación entre cortes.</p>
<ul>
<li><b>Lineal, Ridge, Lasso y Elastic Net dan casi lo mismo</b> ({num(mo('lineal', 3))}%,
{num(mo('tendencia_larga', 3))}%, {num(mo('lasso', 3))}% y {num(mo('elastic_net', 3))}% a 3 años): con 16 variables y
más de 100 meses, la penalización casi no cambia nada.</li>
<li><b>PCR</b> ({num(mo('pcr', 3))}% a 3 años) también cumple la regla. No se usa como central: salió de comparar 15
modelos más, y entre tantos alguno gana por suerte.</li>
<li><b>Árboles, Random Forest, Extra Trees, Gradient Boosting, SVR y KNN directos no extrapolan</b>: lejos de los
datos vistos repiten lo del final del entrenamiento o regresan a la media ({num(mo('random_forest', 3))}%,
{num(mo('extra_trees', 3))}%, {num(mo('gbm', 3))}%, {num(mo('svr', 3))}% y {num(mo('knn', 3))}% a 3 años, contra
{num(mo('baseline', 3))}% del baseline). Es lo mismo que encontró Ramsés.</li>
<li><b>La tendencia² empeora</b> ({num(mo('polinomial', 3))}% a 3 años): la curva del pasado se extrapola de más.</li>
<li><b>La red neuronal directa es la peor</b> ({num(mo('mlp', 1))}% a 1 año), como en Ramsés.</li>
<li><b>Sobre los residuos, todos dan lo mismo que la Ridge sola</b>: en el residuo no queda patrón de calendario.</li>
</ul>

<h3>5.4 Años antiguos contra años recientes</h3>
<p>El promedio esconde algo importante. Al separar por el año que se proyectaba:</p>
{fig(figura_sesgo(reciente))}
<div class="aviso"><b>En 2023–2025 todos los modelos se pasaron.</b> A 3 años, la central sobreestimó
{num(rec.loc[('2023-2025', central, 3), 'sesgo_pct'])}%, la Ridge desde 2012
{num(rec.loc[('2023-2025', 'tendencia_larga', 3), 'sesgo_pct'])}% y el baseline
{num(rec.loc[('2023-2025', 'baseline', 3), 'sesgo_pct'])}%; en 2017–2022 el sesgo había sido
{num(rec.loc[('2017-2022', central, 3), 'sesgo_pct'])}%, {num(rec.loc[('2017-2022', 'tendencia_larga', 3), 'sesgo_pct'])}% y
{num(rec.loc[('2017-2022', 'baseline', 3), 'sesgo_pct'])}%. La caída del ron se aceleró después de 2021 y ningún modelo
entrenado antes la anticipa.</div>

<h3>5.5 Error por serie a 3 años</h3>
<p class="nota">MAPE % del total anual a 3 años adelante. Minis: solo cortes desde 2020.</p>
{tabla_html(ps)}

<h3>5.6 Intervalo conformal de la central y su cobertura</h3>
<div class="caja"><b>Cómo se hizo</b> (Split Conformal normalizado, notebook 18). Para la central y cada horizonte
se tomaron los errores de la validación, |log(proyectado) − log(real)|. Cada serie tiene un <b>factor</b>: su
error medio entre el error medio de las 12 series. Los errores se dividen entre el factor, se calcula su cuantil
con la corrección de muestra finita y el intervalo es proyección × exp(±cuantil × factor). Como en Ramsés, el
cuantil no baja con el horizonte. Para una serie de factor 1, el intervalo al 80% es ±{num(q_c.loc[0])}% en 2026 y
±{num(q_c.loc[3])}% en {A}.
<br><b>Cómo se probó.</b> Se calibró dejando fuera un corte a la vez (factores y cuantil recalculados sin él) y se
midió cuántas veces el valor real del corte excluido cayó dentro.</div>
{fig(figura_cobertura(conformal))}
<p><b>Resultado:</b> los intervalos al 80% de la central contuvieron el valor real entre {num(cob80.min())}% y
{num(cob80.max())}% de las veces según el horizonte, y los de 95% entre {num(cob95.min())}% y {num(cob95.max())}%.</p>
<p><b>Comparación con el método de Ramsés.</b> Ramsés calcula el cuantil de cada serie solo con sus propios errores
(6 a 8 por horizonte): con tan pocos, el cuantil al 80% es el error máximo y el del 95% no existe. Con las series del
ron, su método cubre por serie entre {num(cs12['cobertura_ramses_80_pct'].min(), 0)}% y
{num(cs12['cobertura_ramses_80_pct'].max(), 0)}% al 80%: intervalos más anchos de lo necesario. El normalizado queda
entre {num(cs12['cobertura_80_pct'].min(), 0)}% y {num(cs12['cobertura_80_pct'].max(), 0)}%, más cerca de lo nominal, y da
el 95%. Con un ancho común para todas, la cobertura global es buena pero la de las series volátiles no (Malibu
{num(cs.loc['Malibu', 'cobertura_comun_80_pct'], 0)}%). Los dos métodos parten de la misma idea, un ancho propio por
serie; aquí se pueden juntar las 12 series porque son muchas.</p>
{tabla_html(t_cs)}
<p class="nota">Central, todos los horizontes. Minis: fuera de la calibración; su intervalo es aproximado.</p>
<p>Advertencia: una serie con tendencia no cumple del todo el supuesto de intercambiabilidad, así que la
cobertura es aproximada; además los años recientes se sobreestimaron.</p>

<h3>5.7 Coherencia entre series</h3>
<ul>
<li><b>Las líneas deben sumar el ron.</b> Se proyectan por separado, así que no está garantizado. En {A} la
suma de las cuatro líneas difiere de la proyección directa del ron en
{num(cohf.loc[('lineas_vs_ron', central)])}% en la central,
{num(cohf.loc[('lineas_vs_ron', 'tendencia_larga')])}% en el escenario largo y
{num(cohf.loc[('lineas_vs_ron', 'tendencia_reciente')])}% en el reciente.</li>
<li><b>Bacardi armado por líneas.</b> Litros proyectados de cada línea × la parte de Bacardi en esa línea en los
últimos 12 meses (supuesto: se mantiene), contra la proyección directa de Bacardi. Difieren
{num(cohf.loc[('bacardi_lineas_x_parte', central)])}% en la central,
{num(cohf.loc[('bacardi_lineas_x_parte', 'tendencia_larga')])}% en el escenario largo y
{num(cohf.loc[('bacardi_lineas_x_parte', 'tendencia_reciente')])}% en el reciente: la caída de Bacardi se explica
casi toda por la caída de sus líneas, como encontró el EDA.</li>
</ul>
{tabla_html(t_coh)}

<h2 id="automaticas">6. Pruebas automáticas</h2>
<p>Están en <code>tests/test_e_proyecciones_ron.py</code> y se corren con <code>pytest</code>. Este informe las
corrió al generarse: <b>{int((propias['estado'] == 'Pasa').sum())} de {len(propias)}</b> pruebas de esta parte y
<b>{pasan} de {total}</b> en todo el repo pasan.</p>
{tabla_pruebas(pruebas)}

<h2 id="descartado">7. Lo que se probó y se descartó</h2>
<ul>
<li><b>VAR propio.</b> Se probó un VAR por grupo de series y se quitó. En su lugar se probaron los modelos de
Ramsés con su código; su <code>ridge_var</code> (la idea del VAR con Ridge) ganó la regla en litros y es la central.
Los escenarios siguen siendo la Ridge con tendencia.</li>
<li><b>Los otros modelos de Ramsés.</b> Su <code>ridge_tendencia</code> y su <code>gbm_var</code> no cumplen la
regla con el ron (<code>reports/e_ron_modelos_ramses.csv</code>).</li>
<li><b>Horizonte a 2030.</b> Se recortó a {A} para igualar la parte de Ramsés: a 4 años solo había 6 cortes.</li>
<li><b>Árboles, Random Forest, Extra Trees, Gradient Boosting, SVR, KNN y red neuronal.</b> Se probaron (§5.3) y
ninguno mejora a la Ridge.</li>
<li><b>Validación cruzada aleatoria (KFold).</b> No aplica: barajar meses mete el futuro en el entrenamiento.</li>
<li><b>Fecha del corte de los minis.</b> Primero se supuso enero de 2020; la serie mensual mostró que el
cambio fue en agosto de 2019 y se corrigió.</li>
</ul>

<h2 id="limites">8. Limitaciones</h2>
<ul>
<li>Son ventas del estado a las tiendas (<i>sell-in</i>), no al consumidor, y solo de Iowa.</li>
<li>Los modelos solo saben de calendario y, el <code>ridge_var</code>, del crecimiento de hace 12 meses: no de
precios, lanzamientos ni campañas.</li>
<li>La ventaja de la central sobre el baseline a 1 año es chica frente a su dispersión: la central es la proyección
con menos error en la validación, no una certeza. Y crece al ritmo promedio desde 2014, más lento que la caída de
2021–2025.</li>
<li>El escenario largo supone que la caída desde 2022 es pasajera: por eso proyecta un rebote de Malibu, de
{num(malibu.loc[2026] / 1e3, 0)} mil L en 2026 a {num(malibu.loc[2027] / 1e3, 0)} mil L en 2027, que los años
recientes no muestran.</li>
<li>Hay pocos cortes de validación (6 a 8; 2 para el quiebre de 2022) y la pandemia cae en medio. El quiebre de
2022 se fija a mano, como en Ramsés.</li>
<li>El intervalo de los minis es aproximado y son 0.2% de los litros del ron.</li>
</ul>
<h2 id="referencias">9. Referencias</h2>
<ol>
<li>Vinetur (23 de septiembre de 2026). <i>U.S. rum sales fell 20.9% since 2021, shedding 4.8 million cases</i>.
Datos de Impact Databank y Southern Glazer's.
<a href="https://www.vinetur.com/en/20260923107630/us-rum-sales-fell-209-since-2021-shedding-48-million-cases.html">vinetur.com</a></li>
<li>NielsenIQ (11 de marzo de 2026). <i>Rum in the US: where growth still lives and how to capture it</i>.
<a href="https://nielseniq.com/global/en/insights/analysis/2026/rum-in-the-us-where-growth-still-lives-and-how-to-capture-it/">nielseniq.com</a></li>
<li>Distilled Spirits Council of the United States, DISCUS (5 de febrero de 2026). <i>Annual Economic Briefing
2025</i>. <a href="https://distilledspirits.org/news/distilled-spirits-council-annual-economic-briefing-2025/">distilledspirits.org</a></li>
<li>Iowa Alcoholic Beverages Division. <i>Iowa Liquor Sales</i>, vía Iowa Data Hub (fuente de los datos del proyecto).</li>
<li>Material del curso: notebooks 01–09, 11, 13, 16, 17 y 18, y notas 2.10, 4.5, 4.7 y 4.8 (<code>clase/</code>).</li>
</ol>
<p class="nota">Para reproducir: <code>python src/e_proyecciones_ron/validacion.py</code> →
<code>proyeccion.py</code> → <code>otros_modelos.py</code> → <code>modelos_ramses.py</code> → <code>graficas.py</code> → <code>informe.py</code>, desde la raíz del repo.</p>
</body></html>"""
    SALIDA.write_text(html_doc, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}  ({pasan} de {total} pruebas pasan)")
