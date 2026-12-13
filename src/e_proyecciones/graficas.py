"""Parte 3. Reporte de las proyecciones a 2029 -> reports/e_proyecciones.html.

La variable principal es la venta en dólares (venta_usd); los litros van como anexo.
Lee los CSV de reports/ que dejan validacion.py, proyeccion.py y comparar_modelos.py
(con sufijo _venta_usd y _litros). No ajusta nada: todos los textos con números se
calculan aquí de esos archivos (y de data/cpi_fred.csv para la nota de inflación).
Uso: python src/e_proyecciones/graficas.py  (después de los otros tres)
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from series import ULTIMO_ANIO_COMPLETO, sufijo
from validacion import HORIZONTE_MAX, elegir_central

RAIZ = Path(__file__).resolve().parents[2]
REP = RAIZ / "reports"
SALIDA = REP / "e_proyecciones.html"
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
COLOR_MODELO = {"ingenuo": "#666666", "ridge_tendencia": AQUA, "ridge_var": "#f2a600",
                "gbm_var": "#ee7fac", "ensamble": AZUL}
NOMBRE_MODELO = {"ingenuo": "Baseline: repetir el último año",
                 "ridge_tendencia": "Ridge con tendencia",
                 "ridge_var": "Ridge sobre crecimientos (idea de VAR)",
                 "gbm_var": "Gradient boosting sobre crecimientos",
                 "ensamble": "Promedio baseline + Ridge crecimientos"}
NOMBRE_CENTRAL = {"ingenuo": "repetir los últimos 12 meses",
                  "ensamble": "promedio del baseline y del Ridge sobre crecimientos"}
NOMBRES_CM = {"ingenuo": "Baseline: repetir el último año", "knn_niveles": "KNN en niveles",
              "regresion_lineal": "Regresión lineal", "pcr": "PCA + regresión", "ridge": "Ridge",
              "lasso": "Lasso", "elastic_net": "Elastic Net", "knn": "KNN en crecimientos",
              "hist_gbm": "HistGradientBoosting", "lightgbm": "LightGBM", "arbol": "Árbol de regresión",
              "extra_trees": "Extra Trees", "svr": "SVR (RBF)", "random_forest": "Random Forest",
              "mlp": "Red neuronal (MLP)"}
TITULO_SERIE = {"mercado": "Mercado total", "tequila": "Tequila / mezcal",
                "whisky": "Whisky", "vodka": "Vodka"}
SERIES = list(TITULO_SERIE)
# Escala de cada variable para gráficas y tablas.
UNIDAD = {"venta_usd": dict(div=1e6, eje="millones de dólares", corto="M USD"),
          "litros": dict(div=1e3, eje="miles de litros", corto="mil L")}
H, AF, ANIO_BASE = HORIZONTE_MAX, 2029, ULTIMO_ANIO_COMPLETO
ESTILO = dict(template="plotly_white", font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"))


def rgba(hexa, a):
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def nombre_central(modelo):
    return NOMBRE_CENTRAL.get(modelo, NOMBRE_MODELO[modelo].lower())


def leer(variable):
    """Todos los archivos de una variable, más el modelo central que sale de la regla."""
    s = sufijo(variable)
    d = {"anual": pd.read_csv(REP / f"e_proyecciones_anual{s}.csv"),
         "resumen": pd.read_csv(REP / f"e_validacion_resumen{s}.csv"),
         "detalle": pd.read_csv(REP / f"e_validacion_detalle{s}.csv"),
         "comp": pd.read_csv(REP / f"e_validacion_vs_baseline{s}.csv"),
         "q": pd.read_csv(REP / f"e_cuantiles_conformales{s}.csv"),
         "coef": pd.read_csv(REP / f"e_coeficientes_var{s}.csv", index_col=0),
         "cm": pd.read_csv(REP / f"e_comparacion_modelos{s}.csv")}
    d["central"] = elegir_central(d["comp"])
    a = d["anual"]
    d["base"] = a[(a["escenario"] == "real") & (a["anio"] == ANIO_BASE)].set_index("serie")["valor"]
    d["cen"] = a[a["escenario"] == "central"].set_index(["serie", "anio"])
    d["esc"] = a[(a["anio"] == AF) & a["escenario"].isin(["larga", "reciente"])].set_index(["escenario", "serie"])["valor"]
    return d


def cambio(d, v, s):
    return (v / d["base"][s] - 1) * 100


def figura_proyecciones(d, variable):
    u = UNIDAD[variable]
    div, corto = u["div"], u["corto"]
    etiqueta_central = "Central: " + nombre_central(d["central"])
    fig = make_subplots(rows=2, cols=2, subplot_titles=[TITULO_SERIE[s] for s in SERIES],
                        vertical_spacing=0.13, horizontal_spacing=0.08)
    for i, serie in enumerate(SERIES):
        fila, col = i // 2 + 1, i % 2 + 1
        a = d["anual"][d["anual"]["serie"] == serie]
        real = a[a["escenario"] == "real"].sort_values("anio")
        ultimo = real.iloc[-1]
        x0, y0 = [ultimo["anio"]], [ultimo["valor"] / div]
        c = a[a["escenario"] == "central"].sort_values("anio")
        x = x0 + c["anio"].tolist()
        fig.add_trace(go.Scatter(x=x, y=y0 + (c["ls_80"] / div).tolist(), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), fila, col)
        fig.add_trace(go.Scatter(x=x, y=y0 + (c["li_80"] / div).tolist(), mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor=rgba(TEXTO_2, 0.15), name="Intervalo 80% de la central",
                                 showlegend=i == 0, hoverinfo="skip"), fila, col)
        fig.add_trace(go.Scatter(x=x, y=y0 + (c["valor"] / div).tolist(), mode="lines+markers",
                                 line=dict(color=TEXTO_2, width=2), marker=dict(size=8),
                                 name=etiqueta_central, showlegend=i == 0,
                                 hovertemplate=f"Central: %{{y:,.1f}} {corto}<extra></extra>"), fila, col)
        for esc, color, nombre in [("larga", AZUL, "Escenario: ritmo 2012–2026"),
                                   ("reciente", NARANJA, "Escenario: ritmo desde 2022")]:
            p = a[a["escenario"] == esc].sort_values("anio")
            fig.add_trace(go.Scatter(x=x0 + p["anio"].tolist(), y=y0 + (p["valor"] / div).tolist(),
                                     mode="lines+markers", line=dict(color=color, width=2, dash="dash"),
                                     marker=dict(size=8), name=nombre, showlegend=i == 0,
                                     hovertemplate=nombre + f": %{{y:,.1f}} {corto}<extra></extra>"), fila, col)
        fig.add_trace(go.Scatter(x=real["anio"], y=real["valor"] / div, mode="lines+markers",
                                 line=dict(color=TEXTO, width=2), marker=dict(size=8),
                                 name="Real (años completos)", showlegend=i == 0,
                                 hovertemplate=f"Real: %{{y:,.1f}} {corto}<extra></extra>"), fila, col)
        fig.update_yaxes(title_text=u["eje"] if col == 1 else None, tickformat=",.0f",
                         gridcolor=REJILLA, rangemode="tozero", row=fila, col=col)
        fig.update_xaxes(gridcolor=REJILLA, dtick=2, row=fila, col=col)
    fig.update_layout(**ESTILO, height=760, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.08), margin=dict(l=60, r=20, t=50, b=40))
    return fig


def figura_mejora(comp):
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True,
                        subplot_titles=["Todos los cortes (2017–2024)", "Cortes de 2020 en adelante"])
    for j, periodo in enumerate(["todos los cortes", "cortes de 2020 en adelante"]):
        c = comp[comp["periodo"] == periodo]
        for modelo, color in COLOR_MODELO.items():
            if modelo == "ingenuo":
                continue
            m = c[c["modelo"] == modelo].sort_values("horizonte")
            fig.add_trace(go.Scatter(x=m["horizonte"], y=m["mejora_pts"], mode="lines+markers",
                                     line=dict(color=color, width=2), marker=dict(size=8),
                                     name=NOMBRE_MODELO[modelo], showlegend=j == 0, legendgroup=modelo,
                                     hovertemplate=NOMBRE_MODELO[modelo] + ": %{y:+.1f} pts<extra></extra>"),
                          1, j + 1)
        fig.add_hline(y=0, line=dict(color=TEXTO_2, width=1), row=1, col=j + 1)
        fig.update_xaxes(title_text="años adelante", dtick=1, gridcolor=REJILLA, row=1, col=j + 1)
    fig.update_yaxes(title_text="puntos de MAPE (+ = mejor que el baseline)", gridcolor=REJILLA, row=1, col=1)
    fig.update_layout(**ESTILO, height=400, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.3), margin=dict(l=60, r=20, t=50, b=40))
    return fig


def tabla(df, decimales=1):
    return df.to_html(index=False, border=0, classes="tabla", na_rep="—",
                      float_format=lambda x: f"{x:,.{decimales}f}")


def tablas(d, variable):
    """Las tablas del reporte para una variable (en su escala)."""
    div, corto = UNIDAD[variable]["div"], UNIDAD[variable]["corto"]
    cen, esc, base = d["cen"], d["esc"], d["base"]
    t = {}
    filas = []
    for s in SERIES:
        fila = {"Serie": TITULO_SERIE[s], f"{ANIO_BASE} real": base[s] / div}
        for anio in range(ANIO_BASE + 1, AF + 1):
            fila[f"Central {anio}"] = cen.loc[(s, anio), "valor"] / div
        fila[f"{AF}: límite inf. 80%"] = cen.loc[(s, AF), "li_80"] / div
        fila[f"{AF}: límite sup. 80%"] = cen.loc[(s, AF), "ls_80"] / div
        fila[f"Escenario ritmo 2012–2026, {AF}"] = esc[("larga", s)] / div
        fila[f"Escenario ritmo desde 2022, {AF}"] = esc[("reciente", s)] / div
        filas.append(fila)
    t["proy"] = pd.DataFrame(filas)
    t["cambio"] = pd.DataFrame([{"Serie": TITULO_SERIE[s],
                                 "Central": cambio(d, cen.loc[(s, AF), "valor"], s),
                                 "Límite inf. 80%": cambio(d, cen.loc[(s, AF), "li_80"], s),
                                 "Límite sup. 80%": cambio(d, cen.loc[(s, AF), "ls_80"], s),
                                 "Ritmo 2012–2026": cambio(d, esc[("larga", s)], s),
                                 "Ritmo desde 2022": cambio(d, esc[("reciente", s)], s)} for s in SERIES])

    r = d["resumen"][d["resumen"]["serie"] == "(las 4)"]
    for nombre, col in [("mape", "mape"), ("sesgo", "sesgo_pct")]:
        x = r.pivot_table(index=["escenario", "horizonte"], columns="modelo", values=col).reset_index()
        x = x[["escenario", "horizonte"] + list(COLOR_MODELO)]
        x.columns = ["Escenario", "Años adelante"] + [NOMBRE_MODELO[m] for m in COLOR_MODELO]
        t[nombre] = x

    comp = d["comp"]
    x = comp.assign(txt=comp["mejora_pts"].map("{:+.1f}".format) + " ± "
                    + comp["mejora_de"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
                    + " (" + comp["n_cortes"].astype(str) + ")")
    x = x.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt", aggfunc="first").reset_index()
    x = x[["periodo", "horizonte"] + [m for m in COLOR_MODELO if m != "ingenuo"]]
    x.columns = ["Cortes", "Años adelante"] + [NOMBRE_MODELO[m] for m in COLOR_MODELO if m != "ingenuo"]
    t["mejora"] = x

    cols = [f"mape_h{h}" for h in range(1, H + 1)] + [f"mape_desde2020_h{h}" for h in range(1, H + 1)]
    x = d["cm"][["modelo"] + cols + ["cumple_regla"]].copy()
    es_base = x["modelo"] == "ingenuo"
    x["modelo"] = x["modelo"].map(NOMBRES_CM)
    x["cumple_regla"] = ["—" if b else ("sí" if c else "no") for b, c in zip(es_base, x["cumple_regla"])]
    x.columns = (["Modelo"] + [f"{h} año(s)" for h in range(1, H + 1)]
                 + [f"{h} año(s), cortes desde 2020" for h in range(1, H + 1)] + ["¿Cumple la regla?"])
    t["temario"] = x

    q = d["q"]
    x = q.pivot_table(index="horizonte", columns="serie", values="ancho_pct").reset_index()
    x = x[["horizonte"] + SERIES]
    x.columns = ["Años adelante"] + [f"{TITULO_SERIE[s]} (±%)" for s in SERIES]
    x.insert(1, "Cortes (n)", q.groupby("horizonte")["n_cortes"].first().to_numpy())
    t["conformal"] = x

    x = d["coef"].copy()
    x.index.name = "Ecuación (crecimiento de…)"
    t["coef"] = x.reset_index()
    t["corto"] = corto
    return t


def textos(d):
    """Números que se citan en el texto, calculados de los archivos."""
    comp, central = d["comp"], d["central"]
    x = {}
    c = comp[comp["horizonte"] >= 1]
    x["post_max"] = c[c["periodo"] == "cortes de 2020 en adelante"]["mejora_pts"].max()
    ok = c.groupby("modelo")["mejora_pts"].min() > 0
    x["cumplen"] = list(ok[ok].index)
    if central != "ingenuo":
        m = c[c["modelo"] == central]
        x["todos"] = m[m["periodo"] == "todos los cortes"].set_index("horizonte")
        x["post"] = m[m["periodo"] == "cortes de 2020 en adelante"].set_index("horizonte")
    else:
        x["mejor"] = comp[(comp["periodo"] == "todos los cortes") & (comp["horizonte"] == H)].sort_values("mejora_pts").iloc[-1]
    r = d["resumen"]
    x["sesgo"] = r[(r["serie"] == "(las 4)") & (r["escenario"] == "larga")
                   & (r["modelo"] == central)].set_index("horizonte")["sesgo_pct"]
    det = d["detalle"]
    errs = det[(det["escenario"] == "larga") & (det["modelo"] == central)].pivot_table(
        index=["anio_corte", "horizonte"], columns="serie", values="error_pct")
    x["corr_mw"] = errs.corr().loc["mercado", "whisky"]
    x["q"] = d["q"][d["q"]["horizonte"] == H].set_index("serie")["ancho_pct"]
    x["n_temario"] = len(d["cm"]) - 1
    x["temario_cumplen"] = [NOMBRES_CM[m] for m in d["cm"].loc[d["cm"]["cumple_regla"].astype(bool), "modelo"]]
    return x


def contexto_precios(usd, lit):
    """Precio por litro del mercado e inflación (CPI), para leer los dólares corrientes."""
    real_u = usd["anual"][usd["anual"]["escenario"] == "real"].set_index(["serie", "anio"])["valor"]
    real_l = lit["anual"][lit["anual"]["escenario"] == "real"].set_index(["serie", "anio"])["valor"]
    precio = (real_u / real_l).loc["mercado"]
    cpi = pd.read_csv(RAIZ / "data" / "cpi_fred.csv", parse_dates=["observation_date"])
    cpi = cpi.groupby(cpi["observation_date"].dt.year)["CPIAUCSL"].mean()
    a0 = 2019
    return {"a0": a0, "p0": precio[a0], "p1": precio[ANIO_BASE],
            "dp": (precio[ANIO_BASE] / precio[a0] - 1) * 100,
            "dcpi": (cpi[ANIO_BASE] / cpi[a0] - 1) * 100,
            "du": (real_u.loc[("mercado", ANIO_BASE)] / real_u.loc[("mercado", a0)] - 1) * 100,
            "dl": (real_l.loc[("mercado", ANIO_BASE)] / real_l.loc[("mercado", a0)] - 1) * 100,
            "dreal": (real_u.loc[("mercado", ANIO_BASE)] / real_u.loc[("mercado", a0)]
                      / (cpi[ANIO_BASE] / cpi[a0]) - 1) * 100}


def lista_escenarios(d):
    e = d["esc"]
    return ", ".join(f"{TITULO_SERIE[s].lower()} {cambio(d, e[('larga', s)], s):+.1f}% / "
                     f"{cambio(d, e[('reciente', s)], s):+.1f}%" for s in SERIES)


def lista_central(d, corto, div):
    cen = d["cen"]
    return "; ".join(f"{TITULO_SERIE[s].lower()} {cen.loc[(s, AF), 'valor'] / div:,.1f} {corto} "
                     f"({cambio(d, cen.loc[(s, AF), 'valor'], s):+.1f}%; 80%: {cen.loc[(s, AF), 'li_80'] / div:,.1f}–"
                     f"{cen.loc[(s, AF), 'ls_80'] / div:,.1f})" for s in SERIES)


if __name__ == "__main__":
    usd, lit = leer("venta_usd"), leer("litros")
    tu, tl = tablas(usd, "venta_usd"), tablas(lit, "litros")
    xu, xl = textos(usd), textos(lit)
    pr = contexto_precios(usd, lit)
    rezagos = [c for c in usd["coef"].columns if c.startswith("g12_")]

    if usd["central"] != "ingenuo":
        horiz = ", ".join(f"{xu['todos'].loc[h, 'mejora_pts']:+.1f}" for h in range(1, H + 1))
        horiz_post = ", ".join(f"{xu['post'].loc[h, 'mejora_pts']:+.1f}" for h in range(1, H + 1))
        gana = ", ".join(f"{xu['todos'].loc[h, 'cortes_que_gana_pct']:.0f}%" for h in range(1, H + 1))
        texto_central = (
            f"<li><b>Modelo central: {nombre_central(usd['central'])}.</b> "
            + ("Es el único de los cinco que cumple la regla" if len(xu["cumplen"]) == 1 else
               f"Cumplen la regla {len(xu['cumplen'])} de los cinco ({', '.join(NOMBRE_MODELO[m].lower() for m in xu['cumplen'])}) y es el de mayor mejora promedio; la regla")
            + f" fijada antes de elegir (ganarle en promedio al baseline a 1, 2 y 3 años, con todos los cortes y con los de "
            f"2020 en adelante). Mejora en puntos de MAPE a 1, 2 y 3 años: {horiz} con todos los cortes (gana en {gana} "
            f"de los cortes) y {horiz_post} con los cortes de 2020 en adelante. <b>La ventaja reciente es chica</b>: el "
            f"modelo vale porque no pierde contra el baseline y le gana claramente en los cortes viejos. Su sesgo es "
            f"{xu['sesgo'].loc[H]:+.1f}% a {H} años: tiende a quedarse corto.</li>")
    else:
        texto_central = ("<li><b>Modelo central: repetir los últimos 12 meses.</b> Ningún modelo cumple la regla "
                         "para reemplazar al baseline.</li>")
    texto_litros = (f"En litros ningún modelo cumple la regla (con cortes de 2020 en adelante la mejor mejora a 1–3 años es "
                    f"{xl['post_max']:+.1f} puntos), así que su central es repetir el último año"
                    if lit["central"] == "ingenuo" else
                    f"En litros la central es el {nombre_central(lit['central'])}")
    temario_u = ("ninguno la cumple" if not xu["temario_cumplen"]
                 else "la cumplen: " + ", ".join(xu["temario_cumplen"]))

    graf1 = figura_proyecciones(usd, "venta_usd").to_html(full_html=False, include_plotlyjs="cdn")
    graf2 = figura_mejora(usd["comp"]).to_html(full_html=False, include_plotlyjs=False)
    graf3 = figura_proyecciones(lit, "litros").to_html(full_html=False, include_plotlyjs=False)

    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3: proyecciones a 2029 (mercado, tequila, whisky, vodka)</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1150px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.82rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 9px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666;vertical-align:bottom}}.nota{{color:#666;font-size:0.9rem}}h2{{margin-top:2.2rem}}
.anexo{{border-top:3px solid #e6e6e6;margin-top:3rem}}</style></head><body>
<h1>Parte 3: proyecciones a 2029 del mercado, tequila, whisky y vodka (venta en dólares)</h1>
<p>La variable que se proyecta es la <b>venta en dólares corrientes</b> (lo que las tiendas le pagan al estado), porque
es la que cuenta para el caso de negocio. Los litros quedan como vista alternativa en el anexo. Se probaron modelos de
aprendizaje de máquina con variables temporales (sin ARIMA ni suavizamiento exponencial) contra el baseline de repetir el
último año, con validación temporal a 0–3 años. El horizonte es el cierre de 2026 y los 3 años siguientes (2027–2029).
La metodología completa está en <code>src/e_proyecciones/README.md</code>.</p>

<h2>1. Resumen</h2>
<ul>
{texto_central}
<li><b>Proyección central en {AF}</b> (millones de dólares, cambio contra {ANIO_BASE} e intervalo conformal al 80%):
{lista_central(usd, 'M', 1e6)}. El intervalo se calcula para cada serie con sus propios errores; a {H} años mide
±{xu['q']['mercado']:.0f}% en el mercado, ±{xu['q']['whisky']:.0f}% en el whisky, ±{xu['q']['vodka']:.0f}% en el vodka y
±{xu['q']['tequila']:.0f}% en el tequila, la serie más difícil.</li>
<li><b>Dólares corrientes, no reales.</b> El crecimiento en dólares mezcla volumen y precio: de {pr['a0']} a {ANIO_BASE} el
mercado cambió {pr['du']:+.1f}% en dólares y {pr['dl']:+.1f}% en litros, porque el precio promedio por litro pasó de
{pr['p0']:.2f} a {pr['p1']:.2f} dólares ({pr['dp']:+.1f}%; la inflación general, CPI, fue {pr['dcpi']:+.1f}%). Descontando la inflación, el mercado cambió {pr['dreal']:+.1f}%. Que la central crezca en dólares no quiere decir que se
vendan más litros. {texto_litros}; ver el anexo.</li>
<li><b>Dos escenarios, sin intervalo</b> (dicen "qué pasa si", no "qué es lo más probable"): crecer al ritmo promedio de
2012–2026 o al ritmo desde 2022, ambos con el Ridge sobre crecimientos. En {AF}, contra {ANIO_BASE}: {lista_escenarios(usd)}.
El de ritmo reciente casi no se pudo validar (2 cortes).</li>
<li><b>Las cuatro series no son cuatro datos independientes:</b> el mercado contiene a las otras tres y sus errores se mueven
juntos (correlación mercado–whisky: {xu['corr_mw']:.2f}). La validación se resume con el corte como unidad: 8 cortes a 1 año y
6 a 3 años. También se probaron los {xu['n_temario']} modelos de regresión del temario (sección 3): {temario_u}.</li>
</ul>

<h2>2. Proyecciones</h2>
<p class="nota">Figura 1. Venta anual en dólares corrientes, real (2012–{ANIO_BASE}), proyección central
({nombre_central(usd['central'])}) con su intervalo conformal al 80% y los dos escenarios. 2026 suma enero–octubre reales y
noviembre–diciembre proyectados. Cada panel tiene su propia escala.</p>
{graf1}
<p class="nota">Tabla 1. Proyección central y escenarios (millones de dólares corrientes).</p>
{tabla(tu['proy'])}
<p class="nota">Tabla 2. {AF} contra {ANIO_BASE} (%).</p>
{tabla(tu['cambio'])}

<h2>3. Validación</h2>
<p>Origen móvil anual en la misma posición que la proyección real: para cada año de corte T se entrena con los meses hasta
<b>octubre</b> de T y se proyectan el cierre de T (horizonte 0) y los años T+1 a T+3 ya conocidos (hasta {ANIO_BASE}). Así, 2026
se valida como horizonte 0 y 2027–2029 como horizontes 1 a 3. Cortes: octubre de 2017 a 2024 (escenario de ritmo reciente:
2023 y 2024). El error es el del total anual en dólares.</p>
<p class="nota">Figura 2. Mejora contra el baseline (APE del baseline − APE del modelo, promedio de las 4 series en cada
corte, promediado entre cortes). Arriba de cero, el modelo se equivoca menos que repetir el último año.</p>
{graf2}
<p class="nota">Tabla 3. MAPE (%) del total anual en dólares, las 4 series juntas.</p>
{tabla(tu['mape'], 2)}
<p class="nota">Tabla 4. Sesgo medio (%) del total anual en dólares (negativo = el modelo se queda corto).</p>
{tabla(tu['sesgo'], 2)}
<p class="nota">Tabla 5. Mejora contra el baseline en puntos de MAPE: promedio ± desviación estándar entre cortes (número de cortes).</p>
{tabla(tu['mejora'])}
<p>Además se probaron todos los modelos de regresión del temario con las mismas variables y los mismos cortes
(<code>comparar_modelos.py</code>), modelando el crecimiento interanual en un panel con las 4 series.</p>
<p class="nota">Tabla 6. Los modelos de regresión del temario (dólares): MAPE (%) del total anual y si cumplen la regla para
reemplazar al baseline.</p>
{tabla(tu['temario'], 2)}

<h2>4. Intervalos conformales por serie</h2>
<p>Para cada serie y horizonte se usan los errores del modelo central en esa serie, e = |log(real / proyectado)|, uno por
corte, y se toma el cuantil de orden ⌈(n+1)·0.8⌉/n (notebook 18 del curso). Con 6 a 8 cortes, ese cuantil es el error máximo
observado. El intervalo es proyectado × [e<sup>−q</sup>, e<sup>q</sup>] y q no baja con el horizonte. Cada año proyectado usa
los errores de su propio horizonte (2026: 0, 2027: 1, …, {AF}: {H}). Es aproximado: con un cambio de tendencia los errores
pasados no son intercambiables con los futuros, y con 6 a 8 cortes el intervalo es poco preciso.</p>
<p class="nota">Tabla 7. Ancho del intervalo al 80% por serie (dólares).</p>
{tabla(tu['conformal'])}

<h2>5. El modelo sobre crecimientos: la idea del VAR y lo que quedó</h2>
<p>El crecimiento interanual de cada serie se explica con el crecimiento de hace 12 meses de las cuatro series (como un VAR
en el rezago estacional), más el cambio por pandemia y por días hábiles, estimado con Ridge. La validación interna eligió alfas
de {usd['coef']['alfa'].min():.3g} a {usd['coef']['alfa'].max():.3g} y dejó los rezagos casi en cero (el más grande mide
{usd['coef'][rezagos].abs().max().max():.3f} en unidades estandarizadas). <b>En la práctica el modelo es "crecer al ritmo
promedio de la historia" (el intercepto: {', '.join(f"{TITULO_SERIE[s].lower()} {usd['coef'].loc[s, 'intercepto'] * 100:.1f}%" for s in SERIES)}
al año, en log) más pandemia y calendario</b>, y el promedio con el baseline es "crecer a la mitad de ese ritmo". Con 14 años,
el crecimiento de una categoría no anticipa el de otra.</p>
<p class="nota">Tabla 8. Coeficientes del Ridge sobre crecimientos en dólares (variables estandarizadas; no son efectos causales).</p>
{tabla(tu['coef'], 4)}

<div class="anexo">
<h2>Anexo: la misma proyección en litros</h2>
<p>Mismos modelos, cortes, regla e intervalos, con litros (<code>litros_calc</code>) en lugar de dólares. En litros el mercado
crecía hasta 2019 y desde 2022 cae, así que cualquier tendencia aprendida del pasado proyecta de más. {texto_litros}.
Central en {AF} (miles de litros): {lista_central(lit, 'mil L', 1e3)}. Escenarios en {AF} contra {ANIO_BASE}:
{lista_escenarios(lit)}. Modelos del temario en litros: {"ninguno cumple la regla" if not xl['temario_cumplen'] else "cumplen: " + ", ".join(xl['temario_cumplen'])}.</p>
<p class="nota">Figura A1. Litros anuales reales, central ({nombre_central(lit['central'])}) con intervalo al 80% y escenarios.</p>
{graf3}
<p class="nota">Tabla A1. Proyección central y escenarios (miles de litros).</p>
{tabla(tl['proy'])}
<p class="nota">Tabla A2. {AF} contra {ANIO_BASE} (%), litros.</p>
{tabla(tl['cambio'])}
<p class="nota">Tabla A3. MAPE (%) del total anual en litros, las 4 series juntas.</p>
{tabla(tl['mape'], 2)}
<p class="nota">Tabla A4. Mejora contra el baseline en litros (puntos de MAPE; promedio ± desviación entre cortes, número de cortes).</p>
{tabla(tl['mejora'])}
<p class="nota">Tabla A5. Modelos del temario en litros.</p>
{tabla(tl['temario'], 2)}
<p class="nota">Tabla A6. Ancho del intervalo al 80% por serie (litros).</p>
{tabla(tl['conformal'])}
</div>
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
