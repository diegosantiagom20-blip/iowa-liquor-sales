"""Parte 3. Reporte de las proyecciones a 2030 -> reports/e_proyecciones.html.

Lee los CSV de reports/ que dejan validacion.py y proyeccion.py. No ajusta nada.
Todos los textos con números se calculan aquí de esos archivos.
Uso: python src/e_proyecciones/graficas.py  (después de validacion.py y proyeccion.py)
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from validacion import elegir_modelo

RAIZ = Path(__file__).resolve().parents[2]
REP = RAIZ / "reports"
SALIDA = REP / "e_proyecciones.html"
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
AZUL, NARANJA = "#257de0", "#f47230"
COLOR_MODELO = {"ingenuo": "#666666", "ridge_tendencia": "#00b894", "ridge_var": "#f2a600",
                "gbm_var": "#ee7fac", "ensamble": AZUL}
NOMBRE_MODELO = {"ingenuo": "Baseline: repetir el último año", "ridge_tendencia": "Ridge con tendencia",
                 "ridge_var": "Ridge tipo VAR (crecimientos)", "gbm_var": "Gradient boosting tipo VAR",
                 "ensamble": "Ensamble (baseline + Ridge VAR)"}
TITULO_SERIE = {"mercado": "Mercado total", "tequila": "Tequila / mezcal",
                "whisky": "Whisky", "vodka": "Vodka"}
SERIES = list(TITULO_SERIE)


def rgba(hexa, a):
    h = hexa.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def figura_proyecciones(anual, elegido):
    fig = make_subplots(rows=2, cols=2, subplot_titles=[TITULO_SERIE[s] for s in SERIES],
                        vertical_spacing=0.13, horizontal_spacing=0.08)
    for i, serie in enumerate(SERIES):
        fila, col = i // 2 + 1, i % 2 + 1
        a = anual[anual["serie"] == serie]
        real = a[a["modelo"] == "real"].sort_values("anio")
        ultimo = real.iloc[-1]
        for esc, color, nombre in [("larga", AZUL, "Tendencia larga"), ("reciente", NARANJA, "Tendencia reciente")]:
            p = a[(a["modelo"] == elegido) & (a["escenario"] == esc)].sort_values("anio")
            # La proyección arranca en el último año real para que la línea no tenga hueco.
            x = [ultimo["anio"]] + p["anio"].tolist()
            fig.add_trace(go.Scatter(x=x, y=[ultimo["valor"] / 1e3] + (p["ls_80"] / 1e3).tolist(),
                                     mode="lines", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False), fila, col)
            fig.add_trace(go.Scatter(x=x, y=[ultimo["valor"] / 1e3] + (p["li_80"] / 1e3).tolist(),
                                     mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=rgba(color, 0.13), name=f"Intervalo 80% ({nombre.lower()})",
                                     legendgroup=esc + "i", showlegend=i == 0, hoverinfo="skip"),
                          fila, col)
            fig.add_trace(go.Scatter(x=x, y=[ultimo["valor"] / 1e3] + (p["valor"] / 1e3).tolist(),
                                     mode="lines+markers", line=dict(color=color, width=2),
                                     marker=dict(size=8), name=nombre, legendgroup=esc,
                                     showlegend=i == 0,
                                     hovertemplate=nombre + ": %{y:,.0f} mil L<extra></extra>"),
                          fila, col)
        b = a[(a["modelo"] == "ingenuo") & (a["escenario"] == "larga") & (a["anio"] >= 2027)]
        fig.add_trace(go.Scatter(x=[ultimo["anio"]] + b["anio"].tolist(),
                                 y=[ultimo["valor"] / 1e3] + (b["valor"] / 1e3).tolist(),
                                 mode="lines", line=dict(color=TEXTO_2, width=2, dash="dot"),
                                 name="Baseline: repetir 2025", showlegend=i == 0,
                                 hovertemplate="Baseline: %{y:,.0f} mil L<extra></extra>"), fila, col)
        fig.add_trace(go.Scatter(x=real["anio"], y=real["valor"] / 1e3, mode="lines+markers",
                                 line=dict(color=TEXTO, width=2), marker=dict(size=8),
                                 name="Real (años completos)", showlegend=i == 0,
                                 hovertemplate="Real: %{y:,.0f} mil L<extra></extra>"), fila, col)
        fig.update_yaxes(title_text="miles de litros" if col == 1 else None, tickformat=",.0f",
                         gridcolor=REJILLA, rangemode="tozero", row=fila, col=col)
        fig.update_xaxes(gridcolor=REJILLA, dtick=2, row=fila, col=col)
    fig.update_layout(template="plotly_white", height=760, hovermode="x unified",
                      font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"),
                      legend=dict(orientation="h", y=-0.08), margin=dict(l=60, r=20, t=50, b=40))
    return fig


def figura_errores(resumen):
    r = resumen[(resumen["serie"] == "(las 4)") & (resumen["escenario"] == "larga")]
    fig = go.Figure()
    for modelo, color in COLOR_MODELO.items():
        m = r[r["modelo"] == modelo].sort_values("horizonte")
        estilo = dict(color=color, width=2, dash="dot" if modelo == "ingenuo" else "solid")
        fig.add_trace(go.Scatter(x=m["horizonte"], y=m["mape"], mode="lines+markers",
                                 line=estilo, marker=dict(size=8), name=NOMBRE_MODELO[modelo],
                                 hovertemplate=NOMBRE_MODELO[modelo] + ": %{y:.1f}%<extra></extra>"))
    fig.update_layout(template="plotly_white", height=380, hovermode="x unified",
                      title=dict(text="Error del total anual por horizonte (MAPE, las 4 series juntas)",
                                 font=dict(color=TEXTO, size=15)),
                      font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"),
                      xaxis=dict(title="años adelante", dtick=1, gridcolor=REJILLA),
                      yaxis=dict(title="MAPE (%)", rangemode="tozero", gridcolor=REJILLA),
                      legend=dict(orientation="h", y=-0.25), margin=dict(l=60, r=20, t=50, b=40))
    return fig


def tabla(df, decimales=1):
    return df.to_html(index=False, border=0, classes="tabla",
                      float_format=lambda x: f"{x:,.{decimales}f}")


if __name__ == "__main__":
    anual = pd.read_csv(REP / "e_proyecciones_anual.csv")
    resumen = pd.read_csv(REP / "e_validacion_resumen.csv")
    detalle = pd.read_csv(REP / "e_validacion_detalle.csv")
    q = pd.read_csv(REP / "e_cuantiles_conformales.csv")
    coef = pd.read_csv(REP / "e_coeficientes_var.csv", index_col=0)
    elegido = elegir_modelo(resumen)

    # Tabla 1: MAPE y mejora por horizonte
    r = resumen[(resumen["serie"] == "(las 4)")]
    t1 = r.pivot_table(index=["escenario", "horizonte"], columns="modelo", values="mape").reset_index()
    t1 = t1[["escenario", "horizonte"] + list(COLOR_MODELO)]
    t1.columns = ["Escenario", "Años adelante"] + [NOMBRE_MODELO[m] for m in COLOR_MODELO]
    n_cortes = r[r["modelo"] == "ingenuo"].set_index(["escenario", "horizonte"])["n"]

    # Tabla 2: ¿en qué cortes gana el elegido?
    d = detalle[detalle["escenario"] == "larga"].pivot_table(
        index=["serie", "anio_corte", "horizonte"], columns="modelo", values="error_pct").reset_index()
    d["gana"] = d[elegido].abs() < d["ingenuo"].abs()
    t2 = d.groupby("anio_corte").agg(casos=("gana", "size"), gana_pct=("gana", "mean"),
                                     sesgo_elegido=(elegido, "mean"), sesgo_ingenuo=("ingenuo", "mean")).reset_index()
    t2["gana_pct"] *= 100
    t2.columns = ["Año de corte", "Casos (serie × horizonte)", f"% de casos en que {elegido} le gana al baseline",
                  f"Sesgo medio de {elegido} (%)", "Sesgo medio del baseline (%)"]
    gana_antes = d[d["anio_corte"] <= 2019]["gana"].mean() * 100
    gana_despues = d[d["anio_corte"] >= 2020]["gana"].mean() * 100
    sesgo_despues = d[d["anio_corte"] >= 2020][elegido].mean()

    # Tabla 3: proyecciones 2030
    p = anual[(anual["modelo"] == elegido) & (anual["anio"].isin([2026, 2027, 2030]))].copy()
    base = anual[(anual["modelo"] == "real") & (anual["anio"] == 2025)].set_index("serie")["valor"]
    p["cambio"] = (p["valor"] / p["serie"].map(base) - 1) * 100
    t3 = p.assign(valor=p["valor"] / 1e3, li_80=p["li_80"] / 1e3, ls_80=p["ls_80"] / 1e3)[
        ["serie", "escenario", "anio", "valor", "li_80", "ls_80", "cambio"]].sort_values(["serie", "escenario", "anio"])
    t3.columns = ["Serie", "Escenario", "Año", "Miles de litros", "Límite inf. 80%", "Límite sup. 80%",
                  "Cambio contra 2025 (%)"]
    t3["Año"] = t3["Año"].astype(str)

    # Tabla 4: coeficientes del VAR
    t4 = coef.copy()
    t4.index.name = "Ecuación (crecimiento de…)"
    t4 = t4.reset_index()

    t_q = q.assign(ancho_pct=q["ancho_pct"])[["horizonte", "n", "q", "ancho_pct"]]
    t_q.columns = ["Años adelante", "Errores usados (n)", "q (log)", "± % del intervalo"]

    m30 = anual[(anual["modelo"] == elegido) & (anual["anio"] == 2030)].set_index(["escenario", "serie"])["valor"]
    cambio30 = {k: (v / base[k[1]] - 1) * 100 for k, v in m30.items()}
    mape = r[(r["escenario"] == "larga")].pivot_table(index="horizonte", columns="modelo", values="mape")

    graf1 = figura_proyecciones(anual, elegido).to_html(full_html=False, include_plotlyjs="cdn")
    graf2 = figura_errores(resumen).to_html(full_html=False, include_plotlyjs=False)

    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3: proyecciones a 2030 (mercado, tequila, whisky, vodka)</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1150px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.82rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 9px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666;vertical-align:bottom}}.nota{{color:#666;font-size:0.9rem}}h2{{margin-top:2.2rem}}</style></head><body>
<h1>Parte 3: proyecciones a 2030 del mercado, tequila, whisky y vodka (litros)</h1>
<p>Proyecciones anuales con modelos de aprendizaje de máquina que usan variables temporales (sin ARIMA ni suavizamiento
exponencial). Se entrenan con los meses de enero de 2012 a octubre de 2026 y se suman por año. La metodología completa
está en <code>src/e_proyecciones/README.md</code>.</p>

<h2>1. Resumen</h2>
<ul>
<li><b>Modelo elegido: {NOMBRE_MODELO[elegido]}.</b> Tuvo el menor error promedio a 1, 3 y 5 años:
MAPE de {mape.loc[1, elegido]:.1f}%, {mape.loc[3, elegido]:.1f}% y {mape.loc[5, elegido]:.1f}%, contra
{mape.loc[1, 'ingenuo']:.1f}%, {mape.loc[3, 'ingenuo']:.1f}% y {mape.loc[5, 'ingenuo']:.1f}% de repetir el último año.</li>
<li><b>Ningún modelo solo le ganó al baseline a 3 y 5 años.</b> El ensamble (promedio del baseline y del Ridge tipo VAR) se
agregó después de ver eso, así que su ventaja es optimista.</li>
<li><b>La ventaja viene de los años antes de la pandemia.</b> Con cortes de 2017 a 2019 el ensamble le gana al baseline en
{gana_antes:.0f}% de los casos; con cortes de 2020 en adelante, en {gana_despues:.0f}%, y en esos cortes sobreestima en
promedio {sesgo_despues:+.1f}%. Desde 2022 el mercado dejó de crecer en litros, y cualquier tendencia aprendida antes
proyecta de más.</li>
<li><b>2030 contra 2025</b>, tendencia larga / reciente: mercado {cambio30[('larga', 'mercado')]:+.1f}% / {cambio30[('reciente', 'mercado')]:+.1f}%;
tequila {cambio30[('larga', 'tequila')]:+.1f}% / {cambio30[('reciente', 'tequila')]:+.1f}%;
whisky {cambio30[('larga', 'whisky')]:+.1f}% / {cambio30[('reciente', 'whisky')]:+.1f}%;
vodka {cambio30[('larga', 'vodka')]:+.1f}% / {cambio30[('reciente', 'vodka')]:+.1f}%.
El intervalo al 80% de 2030 es de ±{q['ancho_pct'].iloc[-1]:.0f}%: a 5 años la incertidumbre es más grande que la diferencia entre escenarios.</li>
<li>Como en los cortes recientes todos los modelos sobreestimaron, la tendencia reciente es la más consistente con lo
observado; no se pudo validar a 3–5 años (solo hay cortes de 2023 y 2024). Cuál escenario es el central lo decide la parte 2.</li>
</ul>

<h2>2. Proyecciones</h2>
<p class="nota">Figura 1. Litros anuales reales (2012–2025) y proyectados (2026–2030) con el {NOMBRE_MODELO[elegido].lower()},
en los dos escenarios, con su intervalo conformal al 80%. 2026 suma enero–octubre reales y noviembre–diciembre proyectados.
Cada panel tiene su propia escala.</p>
{graf1}
<p class="nota">Tabla 1. Proyección del modelo elegido en 2026, 2027 y 2030.</p>
{tabla(t3)}

<h2>3. Validación</h2>
<p>Origen móvil anual: para cada año de corte T se entrena con los meses hasta diciembre de T y se proyectan los años
T+1 a T+5 ya conocidos (hasta 2025). Cortes de la tendencia larga: 2017 a 2024
(n por horizonte, juntando las 4 series: {', '.join(f'{h} año(s): {n}' for (e, h), n in n_cortes.items() if e == 'larga')}).
Cortes de la tendencia reciente: 2023 y 2024. El error es el del total anual.</p>
{graf2}
<p class="nota">Tabla 2. MAPE (%) del total anual, las 4 series juntas.</p>
{tabla(t1, 2)}
<p class="nota">Tabla 3. ¿En qué cortes gana el modelo elegido? Sesgo = error medio con signo (positivo: proyectó de más).</p>
{tabla(t2)}

<h2>4. Intervalos conformales</h2>
<p>Con los errores de validación del modelo elegido, e = |log(real / proyectado)|, se toma por horizonte el cuantil de orden
⌈(n+1)·0.8⌉/n (notebook 18 del curso). El intervalo es proyectado × [e<sup>−q</sup>, e<sup>q</sup>], y q no baja con el
horizonte. 2027 usa el horizonte 2 porque el último año completo es 2025. Es aproximado: con tendencia y quiebres los
errores no son intercambiables.</p>
<p class="nota">Tabla 4. Cuantiles conformales al 80%.</p>
{tabla(t_q, 3)}

<h2>5. La idea del VAR: qué serie empuja a cuál</h2>
<p>En el Ridge tipo VAR, el crecimiento interanual de cada serie se explica con el crecimiento de hace 12 meses de las
cuatro series, más el cambio por la pandemia y por días hábiles. Coeficientes con todos los datos (variables
estandarizadas, así que se comparan entre sí dentro de una ecuación; no son efectos causales).</p>
<p class="nota">Tabla 5. Coeficientes del Ridge tipo VAR, escenario de tendencia larga.</p>
{tabla(t4, 4)}
<p><b>Lectura:</b> la validación interna eligió alfas de {coef['alfa'].min():g} a {coef['alfa'].max():g}, una penalización
fuerte. El rezago más grande mide {coef[[c for c in coef.columns if c.startswith('g12_')]].abs().max().max():.3f} en valor absoluto, contra
{coef['cambio_pandemia'].abs().min():.3f}–{coef['cambio_pandemia'].abs().max():.3f} del cambio por pandemia. Con 14 años de
datos, el crecimiento de un año casi no anticipa el del siguiente: el modelo queda en un crecimiento medio (el intercepto)
más la pandemia y el calendario. Por eso el ensamble, que amortigua ese crecimiento medio a la mitad, valida mejor.</p>
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
