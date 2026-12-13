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

import pandas as pd
import plotly.graph_objects as go

from graficas import AZUL, ESCENARIOS, REJILLA, TEXTO, TEXTO_2, figura, tabla_html
from series import GRUPOS, SERIE_MINIS, SERIES, anual, cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
SALIDA = REPORTES / "e_ron_informe.html"
NOMBRES_MODELO = {
    "baseline": "Baseline (repetir el último año)",
    "lineal": "Regresión lineal",
    "tendencia_larga": "Ridge, tendencia larga",
    "tendencia_reciente": "Ridge, tendencia reciente",
    "ridge_boosting": "Ridge + Gradient Boosting",
}
NOMBRES_CLASE = {
    "baseline": ("Baseline (repetir el último año)", "Notebook 01"),
    "lineal": ("Regresión lineal", "Notebook 02"),
    "tendencia_larga": ("Ridge, tendencia larga", "Notebooks 04, 05, 09"),
    "tendencia_reciente": ("Ridge, tendencia reciente", "Notebooks 04, 05, 09"),
    "polinomial": ("Ridge con tendencia²", "Notebooks 03, 05"),
    "lasso": ("Lasso", "Notebook 04"),
    "knn": ("KNN", "Notebook 06"),
    "arbol": ("Árbol de regresión", "Notebook 08"),
    "random_forest": ("Random Forest", "Notebook 16"),
    "gbm": ("Gradient Boosting", "Notebook 16"),
    "mlp": ("Red neuronal (MLP)", "Notebook 17"),
    "ridge_boosting": ("Ridge + Gradient Boosting en residuos", "Notebook 16"),
    "ridge_rf": ("Ridge + Random Forest en residuos", "Notebook 16"),
    "ridge_arbol": ("Ridge + árbol en residuos", "Notebook 08"),
    "ridge_knn": ("Ridge + KNN en residuos", "Notebook 06"),
    "ridge_mlp": ("Ridge + MLP en residuos", "Notebook 17"),
}
COLORES_MODELO = {"baseline": "#999999", "lineal": "#257de0", "tendencia_larga": "#f47230",
                  "tendencia_reciente": "#8a3ffc", "ridge_boosting": "#1a9e77"}
PRUEBAS = {  # qué revisa cada prueba automática de tests/test_e_proyecciones_ron.py
    "test_series_completas_y_cordura": (
        "Datos completos y cifras de control",
        "Hay 178 meses sin huecos, las 13 series están en el orden esperado, las cuatro líneas "
        "suman exactamente el ron y los litros de Bacardi en 2025 son 329 mil, la misma cifra "
        "que el bloque B y el EDA."),
    "test_corte_de_minis": (
        "Cambio de registro de los minis",
        "Los litros de minis de julio de 2019 son más de 5 veces los de agosto de 2019, y la "
        "variable registro_minis vale 0 en julio y 1 en agosto."),
    "test_sin_fuga_temporal": (
        "Sin fuga de información del futuro",
        "Se multiplican por 10 todos los datos posteriores a octubre de 2019 y se vuelve a "
        "proyectar desde ese origen. Si el modelo usara algo del futuro, la proyección "
        "cambiaría; debe quedar idéntica. Se corre una vez por modelo."),
    "test_solo_variables_temporales": (
        "Solo variables temporales",
        "Las variables de los modelos son tendencia, días hábiles, festivos, pandemia y mes del "
        "año (más registro_minis en minis): ni rezagos ni valores de la propia serie. El "
        "boosting no recibe la tendencia, así que no tiene que extrapolarla."),
    "test_cuantil_conforme": (
        "Cuantil conforme",
        "El cuantil de los intervalos usa la misma fórmula del notebook 18 y nunca queda por "
        "debajo del cuantil teórico."),
    "test_intervalo_por_serie": (
        "Intervalo con ancho por serie",
        "Con datos inventados de dos series, una con el triple de error que la otra, el factor "
        "de cada una es su error entre el promedio (0.5 y 1.5), el cuantil normalizado es el "
        "mismo y cada serie queda cubierta con su propio ancho."),
    "test_contrato_proyecciones": (
        "Contrato del archivo de salida",
        "data/proyecciones_2030_ron.parquet tiene las columnas de la parte de Ramsés (más grupo "
        "y el 95%), los años 2026–2030, las 13 series y la central (ingenuo) y los escenarios "
        "larga y reciente (ridge_tendencia), sin vacíos. Cada intervalo al 95% contiene al de "
        "80%, que contiene a la proyección; la central es plana de 2027 a 2030 y el intervalo "
        "de Malibu es más ancho que el del ron."),
    "test_modelos_clase_sin_fuga": (
        "Modelos del curso sin fuga de información",
        "Lo mismo que la prueba de fuga, para cada uno de los 11 modelos de comparación "
        "(polinomial, Lasso, KNN, árbol, Random Forest, GBM, MLP y los 4 sobre residuos), con "
        "Bacardi para que sea rápido."),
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


def figura_horizonte(horizonte):
    h = horizonte[horizonte["variable"] == "litros"]
    fig = go.Figure()
    for modelo, nombre in NOMBRES_MODELO.items():
        d = h[h["modelo"] == modelo].sort_values("horizonte")
        fig.add_trace(go.Scatter(
            x=d["horizonte"], y=d["mape"], mode="lines+markers", name=nombre,
            line=dict(color=COLORES_MODELO[modelo], width=2.5 if modelo == "tendencia_larga" else 2,
                      dash="dot" if modelo == "baseline" else None),
            hovertemplate=nombre + ": %{y:.1f}%<extra></extra>"))
    fig = _estilo(fig, "Error del total anual (MAPE) según qué tan lejos se proyecta", 400, "%")
    fig.update_xaxes(title="Años adelante (0 = el año en curso; 4 = como 2030)", dtick=1)
    return fig


def figura_sesgo(reciente):
    r = reciente[(reciente["variable"] == "litros") & (reciente["horizonte"] >= 1)]
    fig = go.Figure()
    for periodo, trazo in [("2017-2022", "dot"), ("2023-2025", "solid")]:
        for modelo in ["baseline", "tendencia_larga", "tendencia_reciente"]:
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
    c = conformal[conformal["variable"] == "litros"]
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
    hl = horizonte[horizonte["variable"] == "litros"].set_index(["modelo", "horizonte"])
    mape = lambda m, h: hl.loc[(m, h), "mape"]  # noqa: E731
    rec = reciente[reciente["variable"] == "litros"].set_index(["periodo", "modelo", "horizonte"])
    p30 = proy[(proy["variable"] == "litros") & (proy["anio"] == 2030)].set_index(["serie", "escenario"])
    cambio = lambda s, e: p30.loc[(s, e), "cambio_vs_2025_pct"]  # noqa: E731
    cl = conformal[conformal["variable"] == "litros"]
    cob80, cob95 = cl[cl["nivel_pct"] == 80]["cobertura_pct"], cl[cl["nivel_pct"] == 95]["cobertura_pct"]
    q_larga = cl[(cl["modelo"] == "tendencia_larga") & (cl["nivel_pct"] == 80)].set_index("horizonte")["q_relativo_pct"]
    coh30 = coherencia[coherencia["anio"] == 2030].set_index(["revision", "escenario"])["diferencia_pct"]
    minis = panel["litros"][SERIE_MINIS]
    tend = tendencias.pivot(index="serie", columns="escenario", values="tendencia_anual_pct")
    malibu = proy[(proy["variable"] == "litros") & (proy["serie"] == "Malibu")
                  & (proy["escenario"] == "tendencia_larga")].set_index("anio")["valor"]
    total = len(pruebas)
    pasan = int((pruebas["estado"] == "Pasa").sum())
    propias = pruebas[pruebas["archivo"] == "test_e_proyecciones_ron"]

    # Tablas.
    t_hor = (horizonte[horizonte["variable"] == "litros"]
             .pivot(index="horizonte", columns="modelo", values="mape")[list(NOMBRES_MODELO)])
    t_hor.columns = [NOMBRES_MODELO[c] for c in t_hor.columns]
    t_hor = t_hor.reset_index().rename(columns={"horizonte": "Años adelante"})
    t_mejora = (horizonte[(horizonte["variable"] == "litros") & (horizonte["modelo"] != "baseline")]
                [["modelo", "horizonte", "mejora_vs_baseline_pct", "gana_al_baseline_pct", "n"]].copy())
    t_mejora["modelo"] = t_mejora["modelo"].map(NOMBRES_MODELO)
    t_mejora.columns = ["Modelo", "Años adelante", "Menos error que el baseline %",
                        "Le gana al baseline (% de casos)", "Casos"]
    ps = por_serie[(por_serie["variable"] == "litros") & (por_serie["horizonte"] == 4)
                   & por_serie["modelo"].isin(["baseline", "tendencia_larga", "tendencia_reciente"])]
    ps = ps.pivot(index="serie", columns="modelo", values="mape").reindex(SERIES)
    ps.columns = [NOMBRES_MODELO[c] for c in ps.columns]
    ps = ps.reset_index().rename(columns={"serie": "Serie"})
    t_tend = tend.reindex(SERIES)[["tendencia_larga", "tendencia_reciente"]].reset_index()
    t_tend.columns = ["Serie", "Tendencia larga (% por año)", "Tendencia reciente (% por año)"]
    filas_otros = []
    for m, (nombre, nb) in NOMBRES_CLASE.items():
        fila = {"Modelo": nombre, "Del curso": nb}
        for h in [1, 4]:
            o = otros.loc[(m, h)]
            fila[f"MAPE {h} año{'s' if h > 1 else ''} %"] = o["mape"]
            fila[f"Mejora {h}a, todos los cortes"] = f"{o['mejora_todos']:+.1f} ± {o['de_todos']:.1f}"
            fila[f"Mejora {h}a, sin 2019–2021"] = f"{o['mejora_sin_pandemia']:+.1f} ± {o['de_sin_pandemia']:.1f}"
        filas_otros.append(fila)
    t_otros = pd.DataFrame(filas_otros)
    mo = lambda m, h: otros.loc[(m, h), "mape"]  # noqa: E731
    cs = conformal_series[(conformal_series["variable"] == "litros")
                          & (conformal_series["modelo"] == "tendencia_larga")].set_index("serie").reindex(SERIES)
    t_cs = pd.DataFrame({"Serie": SERIES, "Factor de la serie": cs["factor"].to_numpy(),
                         "Cobertura 80%, ancho común": cs["cobertura_comun_80_pct"].to_numpy(),
                         "Cobertura 80%, ancho por serie": cs["cobertura_80_pct"].to_numpy(),
                         "Cobertura 95%, ancho común": cs["cobertura_comun_95_pct"].to_numpy(),
                         "Cobertura 95%, ancho por serie": cs["cobertura_95_pct"].to_numpy()})
    cs12 = cs.drop(index=SERIE_MINIS)
    filas30 = []
    for s in SERIES:
        fila = {"Serie": s, "2025 real (mil L)": real.loc[2025, s] / 1e3}
        for e, corto in [("baseline", "Central"), ("tendencia_larga", "T. larga"),
                         ("tendencia_reciente", "T. reciente")]:
            f = p30.loc[(s, e)]
            fila[f"{corto} 2030 (mil L)"] = f["valor"] / 1e3
            fila[f"{corto} cambio %"] = f["cambio_vs_2025_pct"]
            fila[f"{corto} IC 80%"] = f"{f['li_80'] / 1e3:,.0f}–{f['ls_80'] / 1e3:,.0f}"
        filas30.append(fila)
    t30 = pd.DataFrame(filas30)
    t_coh = coherencia[coherencia["anio"] == 2030].copy()
    t_coh["revision"] = t_coh["revision"].map({"lineas_vs_ron": "Suma de las 4 líneas vs. ron",
                                               "bacardi_lineas_x_parte": "Bacardi por líneas × su parte vs. Bacardi directo"})
    t_coh["escenario"] = t_coh["escenario"].map(NOMBRES_MODELO)
    t_coh = t_coh[["revision", "escenario", "directo", "de_abajo_hacia_arriba", "diferencia_pct"]]
    # Investigación: cambio 2021 → 2025 en Iowa (de nuestros datos) para comparar con EE. UU.
    cambio_iowa = lambda s: (real.loc[2025, s] / real.loc[2021, s] - 1) * 100  # noqa: E731
    t_iowa = pd.DataFrame({"Serie (Iowa, litros)": ["Ron", "Ron blanco", "Ron especiado",
                                                     "Ron saborizado", "Ron oro / añejo", "Bacardi"]})
    t_iowa["2021 (mil L)"] = [real.loc[2021, s] / 1e3 for s in t_iowa.iloc[:, 0]]
    t_iowa["2025 (mil L)"] = [real.loc[2025, s] / 1e3 for s in t_iowa.iloc[:, 0]]
    t_iowa["Cambio 2021 → 2025 %"] = [cambio_iowa(s) for s in t_iowa.iloc[:, 0]]
    t_coh.columns = ["Revisión", "Modelo", "Proyección directa (L)", "Armada por partes (L)", "Diferencia %"]

    graficas_series, primera = [], True
    for grupo, series_grupo in GRUPOS.items():
        figs = "".join(f"<div>{figura(s, real, proy).to_html(full_html=False, include_plotlyjs=False)}</div>"
                       for s in series_grupo)
        graficas_series.append(f"<div class='rejilla'>{figs}</div>")

    def fig(f):
        return f.to_html(full_html=False, include_plotlyjs=False)

    leyenda = " &nbsp; ".join(
        [f'<span style="color:{AZUL}">━━</span> Real']
        + [f'<span style="color:{c}">{"┈┈" if t == "dot" else "━━"}</span> {n}' for n, c, t in ESCENARIOS.values()]
        + ['<span style="color:#bbb">██</span> Rango de la central y los 2 escenarios con su intervalo al 80%'])

    html_doc = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3 (ron): resultados y pruebas de las proyecciones a 2030</title>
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

<h1>Proyecciones del ron en Iowa a 2030: resultados y pruebas</h1>
<p class="sub">Parte 3 del proyecto, sección del ron: el ron y sus cuatro líneas, sus formatos, y Bacardi,
Captain Morgan y Malibu. Generado por <code>src/e_proyecciones_ron/informe.py</code>; todos los números salen de
<code>data/</code> y <code>reports/</code>.</p>
<nav><a href="#resumen">Resumen</a><a href="#que">Qué se estima</a><a href="#modelos">Modelos</a><a href="#resultados">Resultados</a>
<a href="#investigacion">Investigación</a><a href="#pruebas">Pruebas</a><a href="#automaticas">Pruebas automáticas</a><a href="#descartado">Lo que se descartó</a><a href="#limites">Limitaciones</a><a href="#referencias">Referencias</a></nav>

<h2 id="resumen">1. Resumen</h2>
<div class="kpis">
<div class="kpi">Ron total en 2030 vs. 2025<b>{cambio('Ron', 'tendencia_larga'):+.0f}% a {cambio('Ron', 'tendencia_reciente'):+.0f}%</b><span class="nota">tendencia larga a tendencia reciente</span></div>
<div class="kpi">Bacardi en 2030 vs. 2025<b>{cambio('Bacardi', 'tendencia_larga'):+.0f}% a {cambio('Bacardi', 'tendencia_reciente'):+.0f}%</b><span class="nota">{num(p30.loc[('Bacardi', 'tendencia_reciente'), 'valor'] / 1e3, 0)} a {num(p30.loc[('Bacardi', 'tendencia_larga'), 'valor'] / 1e3, 0)} mil litros</span></div>
<div class="kpi">Error a 4 años, mejor modelo vs. baseline<b>{num(mape('tendencia_larga', 4))}% vs. {num(mape('baseline', 4))}%</b><span class="nota">MAPE del total anual en la validación</span></div>
<div class="kpi">Pruebas automáticas<b>{pasan} de {total}</b><span class="nota">pasan (todo el repo)</span></div>
</div>
<ul>
<li><b>El ron sigue cayendo en los dos escenarios.</b> Si regresa a su tendencia de 2012–2025, cae poco
({cambio('Ron', 'tendencia_larga'):+.0f}% en 2030); si sigue la tendencia de después de la pandemia, cae
{abs(cambio('Ron', 'tendencia_reciente')):.0f}%.</li>
<li><b>Bacardi cae en los dos escenarios</b> ({cambio('Bacardi', 'tendencia_larga'):+.0f}% y
{cambio('Bacardi', 'tendencia_reciente'):+.0f}%), porque su línea principal, el ron blanco, es la que más cae
({cambio('Ron blanco', 'tendencia_larga'):+.0f}% y {cambio('Ron blanco', 'tendencia_reciente'):+.0f}%).</li>
<li><b>La proyección central es el baseline</b> (repetir los últimos 12 meses): Bacardi queda en
{num(p30.loc[('Bacardi', 'baseline'), 'valor'] / 1e3, 0)} mil L por año ({cambio('Bacardi', 'baseline'):+.0f}% contra 2025).
Es el mismo criterio que la parte del mercado, el tequila, el whisky y el vodka: ningún modelo le gana en
todos los horizontes. A 2–4 años la Ridge tiene menos error, pero esa ventaja sale sobre todo de los cortes de
2019–2021, cuando el baseline repetía años de la pandemia (§5.2). La central es plana a propósito: es el último
año observado, no un pronóstico de que el ron se detiene; la tendencia larga y la reciente son los escenarios.</li>
<li><b>Se probaron los modelos de regresión del curso</b> (polinomial, Lasso, KNN, árbol, Random Forest,
Gradient Boosting, red neuronal y combinaciones con la Ridge): ninguno mejora a la Ridge (§5.3).</li>
<li><b>Hay que leerlos con cautela:</b> en 2023–2025 todos los modelos se pasaron. El riesgo de las proyecciones está hacia abajo.</li>
</ul>

<h2 id="que">2. Qué se estima</h2>
<div class="caja">Los <b>litros que se venderán cada año de 2026 a 2030</b> en 13 series del ron de Iowa, con un
intervalo para cada año (al 80% y al 95%). Los dólares van como segunda vista en
<code>reports/e_ron_proyecciones.csv</code>. 2026 es el año en curso: enero–octubre son reales y
noviembre–diciembre se estiman.</div>
<table class="tabla texto"><thead><tr><th>Grupo</th><th>Series</th></tr></thead><tbody>
<tr><td>Ron</td><td>Todo el ron</td></tr>
<tr><td>Líneas</td><td>Blanco, especiado, saborizado, oro / añejo</td></tr>
<tr><td>Formatos</td><td>Mini (≤100 ml), 200–375 ml, 750 ml, 1 L, 1.75 L o más</td></tr>
<tr><td>Marcas</td><td>Bacardi, Captain Morgan, Malibu</td></tr></tbody></table>
<p><b>Datos:</b> <code>data/iowa_mensual_marca.parquet</code>, ventas del estado de Iowa a las tiendas
(<i>sell-in</i>), de enero de 2012 a octubre de 2026: {len(panel)} meses por serie. Se modela por mes (más
datos que 14 años) y luego se suman los meses de cada año. Mismas definiciones que el EDA y el bloque B.</p>

<h2 id="modelos">3. Modelos</h2>
<p>Decisión del equipo: <b>solo variables temporales</b>. Cada mes se predice con su calendario, sin rezagos de
la propia serie ni modelos de series de tiempo. Las variables son:</p>
<table class="tabla texto"><thead><tr><th>Variable</th><th>Qué capta</th></tr></thead><tbody>
<tr><td>Tendencia (años desde 2012)</td><td>El cambio de largo plazo; en logaritmo, su coeficiente es un % por año.</td></tr>
<tr><td>Mes del año (11 indicadoras)</td><td>La estacionalidad: diciembre vende más que enero.</td></tr>
<tr><td>Días hábiles y festivos</td><td>Un mes con más días de surtido vende más.</td></tr>
<tr><td>Pandemia (mar 2020 – dic 2021)</td><td>El salto de 2020–2021; vale 0 en el futuro.</td></tr>
<tr><td>Registro de minis (desde ago 2019)</td><td>Solo en minis: el cambio en cómo se registraban (ver §5.1).</td></tr></tbody></table>
<p>Todos los modelos predicen el <b>logaritmo de los litros</b>, así la tendencia es un % constante y la
proyección nunca es negativa. Se comparan cinco (No Free Lunch: se elige comparando):</p>
<table class="tabla texto"><thead><tr><th>Modelo</th><th>Cómo funciona</th><th>Del curso</th></tr></thead><tbody>
<tr><td>Baseline</td><td>Cada mes futuro vale lo mismo que en los últimos 12 meses. Es la vara mínima.</td><td>Notebook 01</td></tr>
<tr><td>Regresión lineal</td><td>Mínimos cuadrados con las variables de arriba.</td><td>Notebook 02</td></tr>
<tr><td>Ridge, tendencia larga</td><td>Regresión con penalización α·Σβ², escalamiento dentro de un Pipeline y α elegido con validación cruzada temporal. Entrena con todo desde 2012.</td><td>Notebooks 04, 05, 09</td></tr>
<tr><td>Ridge, tendencia reciente</td><td>El mismo modelo, entrenado solo con los últimos 5 años (nov 2021 – oct 2026: después de la pandemia).</td><td>Notebooks 04, 05, 09</td></tr>
<tr><td>Ridge + Gradient Boosting</td><td>La Ridge da la tendencia; el boosting aprende lo que queda en los residuos solo con calendario. Los árboles no extrapolan, así que no se les pide proyectar la tendencia.</td><td>Notebooks 06, 08, 16</td></tr>
</tbody></table>
<p>Además se probaron los demás modelos de regresión del curso como comparación (§5.3). La <b>central</b> es el
baseline y los <b>escenarios</b> son la Ridge con tendencia larga y con tendencia reciente (§5.2).</p>
<p class="nota">El método completo, con ecuaciones, está en <code>src/e_proyecciones_ron/METODO.md</code>.</p>

<h2 id="resultados">4. Resultados</h2>
<h3>4.1 Proyecciones por serie</h3>
<p class="leyenda">{leyenda}</p>
<h4>El ron y sus cuatro líneas</h4>{graficas_series[0]}{graficas_series[1]}
<h4>Los formatos del ron</h4>{graficas_series[2]}
<h4>Bacardi, Captain Morgan y Malibu</h4>{graficas_series[3]}

<h3>4.2 Tabla de 2030</h3>
<p class="nota">Miles de litros. Cambio contra 2025 real. IC 80% = intervalo conformal al 80%.
El intervalo de los minis es aproximado.</p>
{tabla_html(t30)}

<h3>4.3 La tendencia que estimó cada escenario</h3>
<p>El coeficiente de la tendencia de la Ridge, convertido a % por año, ya descontados el mes, los días hábiles,
los festivos y la pandemia. Con la tendencia reciente <b>todas las series caen</b>; con la larga, el saborizado,
los formatos chicos, el 1.75 L y Malibu crecen, porque pesan sus años de crecimiento de 2012 a 2021.</p>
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
de 2021 sugiere que la caída reciente es un cambio del mercado de EE. UU. y no un accidente de Iowa. Eso hace
más creíble el escenario de <b>tendencia reciente</b> que el de tendencia larga, que supone que el ron regresa a
su tendencia de 2012–2025: si se aleja de la central, lo más probable es que sea hacia abajo.</div>

<h2 id="pruebas">5. Pruebas realizadas</h2>

<h3>5.1 Revisión de los datos</h3>
<ul>
<li><b>Sin huecos:</b> las 13 series tienen los {len(panel)} meses, sin faltantes ni ceros. Si faltara uno, el código
se detiene: no se interpola.</li>
<li><b>Las líneas suman el ron:</b> blanco + especiado + saborizado + oro / añejo = ron total, en cada año.</li>
<li><b>Cifra de control:</b> Bacardi vendió {num(real.loc[2025, 'Bacardi'] / 1e3, 0)} mil litros en 2025, igual
que el bloque B y el EDA.</li>
<li><b>El corte de los minis:</b> los minis pasan de {num(minis['2019-07-01'], 0)} L en julio de 2019 a
{num(minis['2019-08-01'], 0)} L en agosto y se quedan en ese nivel. Es el cambio en cómo se registraban
(<code>HANDOFF.md</code> §4, trampa 3), no venta perdida. <b>El EDA dice que los litros de minis sí son
comparables; esta gráfica muestra que no.</b> Se corrige con la variable de registro.</li>
</ul>
{fig(figura_minis(panel))}

<h3>5.2 Validación temporal al mismo horizonte</h3>
<div class="caja"><b>Cómo se hizo.</b> Se repitió en el pasado la misma situación de la proyección real. Para
cada octubre de 2016 a 2024 se entrenó cada modelo <b>solo con los datos hasta ese mes</b> (incluida la
elección de sus parámetros) y se proyectó hasta 2025. Después se comparó el total de cada año con lo que de
verdad se vendió. "Años adelante" 0 es el año del origen (10 meses reales + 2 proyectados, como 2026);
4 es la distancia de 2030. Son {int(hl.loc[('baseline', 1), 'n'])} casos a 1 año y
{int(hl.loc[('baseline', 4), 'n'])} a 4 años (12 series sin minis × los orígenes disponibles).</div>
{fig(figura_horizonte(horizonte))}
{tabla_html(t_hor)}
<p class="nota">MAPE % del total anual, litros.</p>
<p><b>Lectura:</b></p>
<ul>
<li>A 1 año todos los modelos se equivocan alrededor de {num(mape('baseline', 1))}%, igual que el baseline: para el año
siguiente, repetir el último año es casi tan bueno como cualquier modelo.</li>
<li>A 4 años el baseline se equivoca {num(mape('baseline', 4))}% y los modelos con tendencia larga
{num(mape('tendencia_larga', 4))}%: ahí sí aporta modelar la tendencia.</li>
<li>La regresión lineal, la Ridge y la Ridge + boosting dan casi lo mismo
({num(mape('lineal', 4))}%, {num(mape('tendencia_larga', 4))}% y {num(mape('ridge_boosting', 4))}% a 4 años).
Con pocas variables y muchos meses, la penalización casi no mueve los coeficientes, y en los residuos no
queda patrón de calendario para los árboles. Se reporta la Ridge porque su tendencia se lee directo como %.</li>
</ul>
<h4>Mejora contra el baseline</h4>
{tabla_html(t_mejora)}
<div class="aviso"><b>Por qué la central es el baseline.</b> Los casos de arriba no son independientes: el ron
contiene a sus líneas, formatos y marcas, y sus errores se mueven juntos. Con el corte como unidad (se promedia
el error de las 12 series en cada corte), la Ridge con tendencia larga mejora al baseline
{otros.loc[('tendencia_larga', 4), 'mejora_todos']:+.1f} ± {otros.loc[('tendencia_larga', 4), 'de_todos']:.1f} puntos
de MAPE a 4 años ({int(otros.loc[('tendencia_larga', 4), 'cortes_todos'])} cortes). Sin los cortes de 2019–2021, en los
que el baseline repite años de la pandemia, la mejora baja a
{otros.loc[('tendencia_larga', 4), 'mejora_sin_pandemia']:+.1f} ± {otros.loc[('tendencia_larga', 4), 'de_sin_pandemia']:.1f}
({int(otros.loc[('tendencia_larga', 4), 'cortes_sin_pandemia'])} cortes), y a 1 año es
{otros.loc[('tendencia_larga', 1), 'mejora_sin_pandemia']:+.1f}. La proyección final parte de un año normal
(octubre de 2026), así que la comparación que importa es la de sin pandemia: la dispersión es mayor que la
mejora. Con la regla de la parte del mercado (un modelo reemplaza al baseline solo si mejora en todos los
horizontes), ninguno lo reemplaza.</div>

<h3>5.3 Los demás modelos del curso</h3>
<p>Se probaron los modelos de regresión del temario con la misma validación, las mismas variables temporales y
el logaritmo de los litros (<code>src/e_proyecciones_ron/modelos_clase.py</code> y <code>otros_modelos.py</code>).
Se usan de dos formas: <b>directos</b> (reciben también la tendencia) y <b>sobre los residuos</b> de la Ridge
(la Ridge pone la tendencia y el segundo modelo aprende lo que queda, solo con calendario). La red neuronal se
hizo con <code>MLPRegressor</code> de scikit-learn, la misma red densa del notebook 17, porque TensorFlow no está
en el entorno del equipo. Los hiperparámetros se eligieron con validación cruzada temporal, solo con los meses
de entrenamiento.</p>
{tabla_html(t_otros)}
<p class="nota">MAPE % del total anual, 12 series sin minis. Mejora = MAPE del baseline − MAPE del modelo, en
puntos, promedio ± desviación entre cortes (positivo = mejor que el baseline).</p>
<ul>
<li><b>Lineal, Ridge y Lasso dan lo mismo</b> ({num(mo('lineal', 4))}%, {num(mo('tendencia_larga', 4))}% y
{num(mo('lasso', 4))}% a 4 años): con 16 variables y más de 100 meses, la penalización casi no cambia nada.</li>
<li><b>Los árboles, Random Forest, Gradient Boosting y KNN directos no extrapolan</b>: para 2030 repiten lo que
vieron al final del entrenamiento, así que se comportan como el baseline o peor ({num(mo('random_forest', 4))}%,
{num(mo('gbm', 4))}%, {num(mo('arbol', 4))}% y {num(mo('knn', 4))}% a 4 años, contra {num(mo('baseline', 4))}% del baseline).</li>
<li><b>La tendencia² empeora a 4 años</b> ({num(mo('polinomial', 4))}%): la curva que ajusta en el pasado se
extrapola de más (sobreajuste, notebook 03).</li>
<li><b>La red neuronal directa es la peor</b> ({num(mo('mlp', 1))}% a 1 año): con 100 a 170 meses no es estable y
extrapola mal la tendencia. Solo se probó una arquitectura chica con 3 valores de regularización.</li>
<li><b>Sobre los residuos, todos dan lo mismo que la Ridge sola</b> ({num(mo('ridge_rf', 4))}% a
{num(mo('ridge_mlp', 4))}% a 4 años): en el residuo no queda patrón de calendario que aprender.</li>
</ul>

<h3>5.4 Años antiguos contra años recientes</h3>
<p>El promedio esconde algo importante. Al separar por el año que se proyectaba:</p>
{fig(figura_sesgo(reciente))}
<div class="aviso"><b>En 2023–2025 todos los modelos se pasaron.</b> A 4 años, la Ridge con tendencia larga
sobreestimó {num(rec.loc[('2023-2025', 'tendencia_larga', 4), 'sesgo_pct'])}% y el baseline
{num(rec.loc[('2023-2025', 'baseline', 4), 'sesgo_pct'])}%, cuando en 2017–2022 se habían quedado cortos
({num(rec.loc[('2017-2022', 'tendencia_larga', 4), 'sesgo_pct'])}% y
{num(rec.loc[('2017-2022', 'baseline', 4), 'sesgo_pct'])}%). La caída del ron se aceleró después de 2021 y
ningún modelo entrenado antes la anticipa. La tendencia reciente salió peor en esos cortes porque sus
ventanas de 5 años contenían el auge de 2020–2021; en la proyección final su ventana ya es toda posterior a la
pandemia, así que esta validación no la puede juzgar del todo. Por eso se reportan los dos escenarios.</div>

<h3>5.5 Error por serie a 4 años</h3>
<p class="nota">MAPE % del total anual a 4 años adelante. Las series que más se equivocan son las que cambiaron
de dirección o de ritmo (saborizado, Malibu, oro / añejo, 750 ml). Minis: solo orígenes desde 2020.</p>
{tabla_html(ps)}

<h3>5.6 Intervalos conformales y su cobertura</h3>
<div class="caja"><b>Cómo se hicieron</b> (Split Conformal normalizado, notebook 18). Para cada modelo y cada
horizonte se tomaron los errores relativos de la validación, |log(proyectado) − log(real)|. Cada serie tiene un
<b>factor</b>: su error medio entre el error medio de las 12 series. Los errores se dividen entre el factor, se
calcula su cuantil con la corrección de muestra finita y el intervalo es proyección × exp(±cuantil × factor).
Se abre con el horizonte y con la volatilidad de la serie: con la tendencia larga, para una serie de factor 1,
el intervalo al 80% es ±{num(q_larga.loc[0])}% en 2026 y ±{num(q_larga.loc[4])}% en 2030.
<br><b>Cómo se probaron.</b> Se calibró dejando fuera un origen a la vez (factores y cuantil recalculados sin
él) y se midió cuántas veces el valor real del origen excluido cayó dentro.</div>
{fig(figura_cobertura(conformal))}
<p><b>Resultado:</b> los intervalos al 80% contuvieron el valor real entre {num(cob80.min())}% y
{num(cob80.max())}% de las veces, y los de 95% entre {num(cob95.min())}% y {num(cob95.max())}%: muy cerca de lo
nominal.</p>
<p><b>Por qué un ancho por serie.</b> Con un ancho común, la cobertura global ya era la nominal, pero la de cada
serie no: con la tendencia larga, Malibu quedaba cubierta en {num(cs.loc['Malibu', 'cobertura_comun_80_pct'], 0)}% de
los casos al 80% y el ron total en {num(cs.loc['Ron', 'cobertura_comun_80_pct'], 0)}%. Con el factor, Malibu sube a
{num(cs.loc['Malibu', 'cobertura_80_pct'], 0)}% y las 12 series quedan entre
{num(cs12['cobertura_80_pct'].min(), 0)}% y {num(cs12['cobertura_80_pct'].max(), 0)}%. Es lo mismo que encontró la
parte del mercado con el tequila. Un cuantil propio de cada serie no sirve: con 6 errores a 4 años sería el error
máximo.</p>
{tabla_html(t_cs)}
<p class="nota">Tendencia larga, todos los horizontes. Minis: factor con sus orígenes desde 2020 y fuera de la
calibración; su intervalo es aproximado.</p>
<p>Advertencia: una serie con tendencia no cumple del todo el supuesto de intercambiabilidad, así que la
cobertura es aproximada; además los años recientes se sobreestimaron.</p>

<h3>5.7 Coherencia entre series</h3>
<ul>
<li><b>Las líneas deben sumar el ron.</b> Se proyectan por separado, así que no está garantizado. En 2030 la
suma de las cuatro líneas difiere de la proyección directa del ron en
{num(coh30.loc[('lineas_vs_ron', 'tendencia_larga')])}% con la tendencia larga y
{num(coh30.loc[('lineas_vs_ron', 'tendencia_reciente')])}% con la reciente.</li>
<li><b>Bacardi armado por líneas.</b> Litros proyectados de cada línea × la parte de Bacardi en esa línea en los
últimos 12 meses (supuesto: se mantiene), contra la proyección directa de Bacardi. Difieren
{num(coh30.loc[('bacardi_lineas_x_parte', 'tendencia_larga')])}% y
{num(coh30.loc[('bacardi_lineas_x_parte', 'tendencia_reciente')])}%. Que coincidan confirma lo que
encontró el EDA: la caída de Bacardi se explica por la caída de sus líneas.</li>
</ul>
{tabla_html(t_coh)}

<h2 id="automaticas">6. Pruebas automáticas</h2>
<p>Están en <code>tests/test_e_proyecciones_ron.py</code> y se corren con <code>pytest</code>. Este informe las
corrió al generarse: <b>{int((propias['estado'] == 'Pasa').sum())} de {len(propias)}</b> pruebas de esta parte y
<b>{pasan} de {total}</b> en todo el repo (bloques B, C y esta parte) pasan.</p>
{tabla_pruebas(pruebas)}

<h2 id="descartado">7. Lo que se probó y se descartó</h2>
<ul>
<li><b>VAR (vector autorregresivo).</b> Se probó un VAR por grupo de series (líneas, formatos, marcas). Se
quitó por decisión del equipo: el proyecto usa solo variables temporales, sin modelos autorregresivos. Al
probarlo, además, el VAR de formatos se volvía inestable por el corte de los minis.</li>
<li><b>Árboles, Random Forest, Gradient Boosting, KNN y red neuronal.</b> Se probaron (§5.3) y ninguno mejora a la
Ridge: los directos no extrapolan la tendencia y, sobre los residuos, no encuentran nada que la Ridge no tenga.</li>
<li><b>Validación cruzada aleatoria (KFold).</b> No aplica: barajar meses mete el futuro en el entrenamiento.
Se usó validación temporal en todo, incluida la elección de parámetros.</li>
<li><b>Fecha del corte de los minis.</b> Primero se supuso enero de 2020; la serie mensual mostró que el
cambio fue en agosto de 2019 y se corrigió.</li>
</ul>

<h2 id="limites">8. Limitaciones</h2>
<ul>
<li>Son ventas del estado a las tiendas (<i>sell-in</i>), no al consumidor, y solo de Iowa.</li>
<li>Los modelos solo saben de calendario: no de precios, lanzamientos ni campañas. Proyectan "si sigue la
tendencia".</li>
<li>La tendencia larga supone que la caída desde 2022 es pasajera: por eso proyecta un rebote de Malibu, de
{num(malibu.loc[2026] / 1e3, 0)} mil L en 2026 a {num(malibu.loc[2027] / 1e3, 0)} mil L en 2027, que los años
recientes no muestran. La reciente supone que la caída sigue.</li>
<li>Hay pocos orígenes de validación (6 a 9) y la pandemia cae en medio.</li>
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
<li>Material del curso: notebooks 01–09, 16, 17 y 18, y notas 2.10, 4.5, 4.7 y 4.8 (<code>clase/</code>).</li>
</ol>
<p class="nota">Para reproducir: <code>python src/e_proyecciones_ron/validacion.py</code> →
<code>proyeccion.py</code> → <code>otros_modelos.py</code> → <code>graficas.py</code> → <code>informe.py</code>, desde la raíz del repo.</p>
</body></html>"""
    SALIDA.write_text(html_doc, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}  ({pasan} de {total} pruebas pasan)")
