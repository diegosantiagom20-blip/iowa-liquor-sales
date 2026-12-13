"""Parte 3. Reporte de las proyecciones a 2030 -> reports/e_proyecciones.html.

Lee los CSV de reports/ que dejan validacion.py y proyeccion.py. No ajusta nada.
Todos los textos con números se calculan aquí de esos archivos.
Uso: python src/e_proyecciones/graficas.py  (después de validacion.py y proyeccion.py)
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from validacion import elegir_central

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
TITULO_SERIE = {"mercado": "Mercado total", "tequila": "Tequila / mezcal",
                "whisky": "Whisky", "vodka": "Vodka"}
SERIES = list(TITULO_SERIE)
ESTILO = dict(template="plotly_white", font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"))


def rgba(hexa, a):
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def figura_proyecciones(anual):
    fig = make_subplots(rows=2, cols=2, subplot_titles=[TITULO_SERIE[s] for s in SERIES],
                        vertical_spacing=0.13, horizontal_spacing=0.08)
    for i, serie in enumerate(SERIES):
        fila, col = i // 2 + 1, i % 2 + 1
        a = anual[anual["serie"] == serie]
        real = a[a["escenario"] == "real"].sort_values("anio")
        u = real.iloc[-1]
        x0, y0 = [u["anio"]], [u["valor"] / 1e3]
        c = a[a["escenario"] == "central"].sort_values("anio")
        x = x0 + c["anio"].tolist()
        fig.add_trace(go.Scatter(x=x, y=y0 + (c["ls_80"] / 1e3).tolist(), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False), fila, col)
        fig.add_trace(go.Scatter(x=x, y=y0 + (c["li_80"] / 1e3).tolist(), mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor=rgba(TEXTO_2, 0.15), name="Intervalo 80% de la central",
                                 showlegend=i == 0, hoverinfo="skip"), fila, col)
        fig.add_trace(go.Scatter(x=x, y=y0 + (c["valor"] / 1e3).tolist(), mode="lines+markers",
                                 line=dict(color=TEXTO_2, width=2), marker=dict(size=8),
                                 name="Central: repetir los últimos 12 meses", showlegend=i == 0,
                                 hovertemplate="Central: %{y:,.0f} mil L<extra></extra>"), fila, col)
        for esc, color, nombre in [("larga", AZUL, "Escenario: ritmo 2012–2026"),
                                   ("reciente", NARANJA, "Escenario: ritmo desde 2022")]:
            p = a[a["escenario"] == esc].sort_values("anio")
            fig.add_trace(go.Scatter(x=x0 + p["anio"].tolist(), y=y0 + (p["valor"] / 1e3).tolist(),
                                     mode="lines+markers", line=dict(color=color, width=2, dash="dash"),
                                     marker=dict(size=8), name=nombre, showlegend=i == 0,
                                     hovertemplate=nombre + ": %{y:,.0f} mil L<extra></extra>"), fila, col)
        fig.add_trace(go.Scatter(x=real["anio"], y=real["valor"] / 1e3, mode="lines+markers",
                                 line=dict(color=TEXTO, width=2), marker=dict(size=8),
                                 name="Real (años completos)", showlegend=i == 0,
                                 hovertemplate="Real: %{y:,.0f} mil L<extra></extra>"), fila, col)
        fig.update_yaxes(title_text="miles de litros" if col == 1 else None, tickformat=",.0f",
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


if __name__ == "__main__":
    anual = pd.read_csv(REP / "e_proyecciones_anual.csv")
    resumen = pd.read_csv(REP / "e_validacion_resumen.csv")
    detalle = pd.read_csv(REP / "e_validacion_detalle.csv")
    comp = pd.read_csv(REP / "e_validacion_vs_baseline.csv")
    comp_usd = pd.read_csv(REP / "e_validacion_vs_baseline_venta_usd.csv")
    q = pd.read_csv(REP / "e_cuantiles_conformales.csv")
    coef = pd.read_csv(REP / "e_coeficientes_var.csv", index_col=0)
    central = elegir_central(comp)
    central_usd = elegir_central(comp_usd)

    base = anual[(anual["escenario"] == "real") & (anual["anio"] == 2025)].set_index("serie")["valor"]

    # --- números del texto
    def mejora(periodo, modelo, h, df=comp):
        r = df[(df["periodo"] == periodo) & (df["modelo"] == modelo) & (df["horizonte"] == h)].iloc[0]
        return r
    e5 = mejora("todos los cortes", "ensamble", 5)
    gana_post = comp[(comp["periodo"] == "cortes de 2020 en adelante")].groupby("modelo")["mejora_pts"].max()
    d = detalle[(detalle["escenario"] == "larga") & (detalle["modelo"] == "ingenuo")]
    errs = detalle[detalle["escenario"] == "larga"].pivot_table(
        index=["modelo", "anio_corte", "horizonte"], columns="serie", values="error_pct")
    corr_mw = errs.loc["ensamble"].corr().loc["mercado", "whisky"]
    mape_s5 = d[d["horizonte"] == 5].assign(a=lambda x: x["error_pct"].abs()).groupby("serie")["a"].mean()
    q5 = q[q["horizonte"] == 5].set_index("serie")["ancho_pct"]
    cen = anual[anual["escenario"] == "central"].set_index(["serie", "anio"])
    esc30 = anual[(anual["anio"] == 2030) & anual["escenario"].isin(["larga", "reciente"])].set_index(["escenario", "serie"])["valor"]
    cambio = lambda v, s: (v / base[s] - 1) * 100  # noqa: E731

    # --- tablas
    t1 = []
    for s in SERIES:
        fila = {"Serie": TITULO_SERIE[s], "2025 real": base[s] / 1e3}
        for anio in [2026, 2027, 2030]:
            r = cen.loc[(s, anio)]
            fila[f"Central {anio}"] = r["valor"] / 1e3
        r = cen.loc[(s, 2030)]
        fila["2030: límite inf. 80%"] = r["li_80"] / 1e3
        fila["2030: límite sup. 80%"] = r["ls_80"] / 1e3
        fila["Escenario ritmo 2012–2026, 2030"] = esc30[("larga", s)] / 1e3
        fila["Escenario ritmo desde 2022, 2030"] = esc30[("reciente", s)] / 1e3
        t1.append(fila)
    t1 = pd.DataFrame(t1)
    t1b = pd.DataFrame([{"Serie": TITULO_SERIE[s],
                         "Central": cambio(cen.loc[(s, 2030), "valor"], s),
                         "Límite inf. 80%": cambio(cen.loc[(s, 2030), "li_80"], s),
                         "Límite sup. 80%": cambio(cen.loc[(s, 2030), "ls_80"], s),
                         "Ritmo 2012–2026": cambio(esc30[("larga", s)], s),
                         "Ritmo desde 2022": cambio(esc30[("reciente", s)], s)} for s in SERIES])

    r = resumen[(resumen["serie"] == "(las 4)")]
    t2 = r.pivot_table(index=["escenario", "horizonte"], columns="modelo", values="mape").reset_index()
    t2 = t2[["escenario", "horizonte"] + list(COLOR_MODELO)]
    t2.columns = ["Escenario", "Años adelante"] + [NOMBRE_MODELO[m] for m in COLOR_MODELO]

    t3 = comp.assign(txt=comp["mejora_pts"].map("{:+.1f}".format) + " ± "
                     + comp["mejora_de"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
                     + " (" + comp["n_cortes"].astype(str) + ")")
    t3 = t3.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt", aggfunc="first").reset_index()
    t3 = t3[["periodo", "horizonte"] + [m for m in COLOR_MODELO if m != "ingenuo"]]
    t3.columns = ["Cortes", "Años adelante"] + [NOMBRE_MODELO[m] for m in COLOR_MODELO if m != "ingenuo"]

    t4 = q.pivot_table(index="horizonte", columns="serie", values="ancho_pct").reset_index()
    t4 = t4[["horizonte"] + SERIES]
    t4.columns = ["Años adelante"] + [f"{TITULO_SERIE[s]} (±%)" for s in SERIES]
    t4.insert(1, "Cortes (n)", q.groupby("horizonte")["n_cortes"].first().to_numpy())

    t5 = coef.copy()
    t5.index.name = "Ecuación (crecimiento de…)"
    t5 = t5.reset_index()
    rezagos = [c for c in coef.columns if c.startswith("g12_")]

    graf1 = figura_proyecciones(anual).to_html(full_html=False, include_plotlyjs="cdn")
    graf2 = figura_mejora(comp).to_html(full_html=False, include_plotlyjs=False)

    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3: proyecciones a 2030 (mercado, tequila, whisky, vodka)</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1150px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.82rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 9px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666;vertical-align:bottom}}.nota{{color:#666;font-size:0.9rem}}h2{{margin-top:2.2rem}}</style></head><body>
<h1>Parte 3: proyecciones a 2030 del mercado, tequila, whisky y vodka (litros)</h1>
<p>Se probaron modelos de aprendizaje de máquina con variables temporales (sin ARIMA ni suavizamiento exponencial)
contra el baseline de repetir el último año, con validación temporal a 1–5 años. La metodología completa está en
<code>src/e_proyecciones/README.md</code>.</p>

<h2>1. Resumen</h2>
<ul>
<li><b>Ningún modelo le gana claramente a repetir el último año.</b> El mejor, el promedio del baseline y del Ridge sobre
crecimientos, mejora a 5 años {e5['mejora_pts']:+.1f} puntos de MAPE en promedio, con una desviación de {e5['mejora_de']:.1f}
entre {e5['n_cortes']:.0f} cortes. Esa ventaja sale solo de los cortes de 2017–2019: con cortes de 2020 en adelante
ningún modelo le gana al baseline en ningún horizonte (la mejor mejora es de {gana_post.max():+.1f} puntos).</li>
<li><b>Por qué:</b> el mercado crecía hasta 2019 y desde 2022 cae en litros. Cualquier tendencia aprendida del pasado proyecta
de más; repetir el último año también se equivoca, pero menos.</li>
<li><b>Proyección central: repetir los últimos 12 meses</b> (noviembre de 2025 a octubre de 2026), con un intervalo
conformal al 80% calculado para cada serie con sus propios errores. A 5 años es de
±{q5['mercado']:.0f}% para el mercado, ±{q5['whisky']:.0f}% para el whisky, ±{q5['vodka']:.0f}% para el vodka y
±{q5['tequila']:.0f}% para el tequila, que es la serie más difícil (MAPE del baseline a 5 años: {mape_s5['tequila']:.1f}%).
La regla para cambiar el baseline por un modelo se fijó antes de elegir; en dólares tampoco la cumple ninguno
(central en dólares: {NOMBRE_MODELO[central_usd].lower()}).</li>
<li><b>Dos escenarios, sin intervalo</b> (dicen "qué pasa si", no "qué es lo más probable"): crecer al ritmo promedio de
2012–2026 o al ritmo desde 2022. En 2030: mercado {cambio(esc30[('larga', 'mercado')], 'mercado'):+.1f}% / {cambio(esc30[('reciente', 'mercado')], 'mercado'):+.1f}%,
tequila {cambio(esc30[('larga', 'tequila')], 'tequila'):+.1f}% / {cambio(esc30[('reciente', 'tequila')], 'tequila'):+.1f}%,
whisky {cambio(esc30[('larga', 'whisky')], 'whisky'):+.1f}% / {cambio(esc30[('reciente', 'whisky')], 'whisky'):+.1f}%,
vodka {cambio(esc30[('larga', 'vodka')], 'vodka'):+.1f}% / {cambio(esc30[('reciente', 'vodka')], 'vodka'):+.1f}%, contra 2025.
El de ritmo largo no es creíble como central: el mercado lleva cuatro años cayendo. El de ritmo reciente casi no se pudo
validar (2 cortes, y ahí pierde contra el baseline).</li>
<li><b>Las cuatro series no son cuatro datos independientes:</b> el mercado contiene a las otras tres y sus errores se mueven
juntos (correlación mercado–whisky: {corr_mw:.2f}). La validación se resume con el corte como unidad: 8 cortes a 1 año y
4 a 5 años.</li>
</ul>

<h2>2. Proyecciones</h2>
<p class="nota">Figura 1. Litros anuales reales (2012–2025), proyección central (repetir los últimos 12 meses) con su
intervalo conformal al 80% y los dos escenarios. 2026 suma enero–octubre reales y noviembre–diciembre proyectados.
Cada panel tiene su propia escala.</p>
{graf1}
<p class="nota">Tabla 1. Proyección central y escenarios (miles de litros).</p>
{tabla(t1)}
<p class="nota">Tabla 2. 2030 contra 2025 (%).</p>
{tabla(t1b)}

<h2>3. Validación</h2>
<p>Origen móvil anual: para cada año de corte T se entrena con los meses hasta diciembre de T y se proyectan los años
T+1 a T+5 ya conocidos (hasta 2025). Cortes: 2017 a 2024 (escenario de ritmo reciente: 2023 y 2024). El error es el del
total anual.</p>
<p class="nota">Figura 2. Mejora contra el baseline (APE del baseline − APE del modelo, promedio de las 4 series en cada
corte, promediado entre cortes). Arriba de cero, el modelo se equivoca menos que repetir el último año.</p>
{graf2}
<p class="nota">Tabla 3. MAPE (%) del total anual, las 4 series juntas.</p>
{tabla(t2, 2)}
<p class="nota">Tabla 4. Mejora contra el baseline en puntos de MAPE: promedio ± desviación estándar entre cortes (número de cortes).</p>
{tabla(t3)}

<h2>4. Intervalos conformales por serie</h2>
<p>Para cada serie y horizonte se usan los errores del baseline en esa serie, e = |log(real / proyectado)|, uno por corte,
y se toma el cuantil de orden ⌈(n+1)·0.8⌉/n (notebook 18 del curso). Con 5 cortes (4 años adelante) o 4 cortes (5 años)
eso es el error máximo observado. El intervalo es proyectado × [e<sup>−q</sup>, e<sup>q</sup>] y q no baja con el horizonte. 2027 usa el
horizonte 2 porque el último año completo es 2025. Es aproximado: con un cambio de tendencia los errores pasados no son
intercambiables con los futuros, y con 4 cortes el intervalo es poco preciso.</p>
<p class="nota">Tabla 5. Ancho del intervalo al 80% por serie.</p>
{tabla(t4)}

<h2>5. El modelo sobre crecimientos: la idea del VAR y lo que quedó</h2>
<p>El crecimiento interanual de cada serie se explica con el crecimiento de hace 12 meses de las cuatro series (como un VAR
en el rezago estacional), más el cambio por pandemia y por días hábiles, estimado con Ridge. La validación interna eligió alfas
de {coef['alfa'].min():g} a {coef['alfa'].max():g} y dejó los rezagos casi en cero (el más grande mide
{coef[rezagos].abs().max().max():.3f} en unidades estandarizadas). <b>En la práctica el modelo es "crecer al ritmo promedio
de la historia" más pandemia y calendario</b>, y el promedio con el baseline es "crecer a la mitad de ese ritmo". Con 14 años,
el crecimiento de una categoría no anticipa el de otra. Por eso este modelo solo se usa para los escenarios.</p>
<p class="nota">Tabla 6. Coeficientes del Ridge sobre crecimientos (variables estandarizadas; no son efectos causales).</p>
{tabla(t5, 4)}
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
