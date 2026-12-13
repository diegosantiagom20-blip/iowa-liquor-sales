"""Reporte de la Parte 3 (ron) -> reports/e_ron_proyecciones.html.

Lee la serie real y las salidas de validacion.py y proyeccion.py. No ajusta nada.
Uso: python src/e_proyecciones_ron/graficas.py  (después de validacion.py y proyeccion.py)
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from series import GRUPOS, SERIE_MINIS, SERIES, anual, cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
SALIDA = REPORTES / "e_ron_proyecciones.html"
AZUL, TEXTO, TEXTO_2, REJILLA = "#257de0", "#191919", "#666666", "#e6e6e6"
ESCENARIOS = {  # nombre en el reporte, color, trazo
    "baseline": ("Central: repetir los últimos 12 meses (baseline)", "#191919", "dot"),
    "tendencia_larga": ("Escenario larga: Ridge desde 2012", "#f47230", "solid"),
    "tendencia_reciente": ("Escenario reciente: Ridge, últimos 5 años", "#8a3ffc", "solid"),
}
TITULOS_GRUPO = {"ron": "El ron", "linea": "Las cuatro líneas del ron",
                 "formato": "Los formatos del ron", "marca": "Bacardi, Captain Morgan y Malibu"}


def figura(serie, real, proy):
    """Litros anuales reales (2012–2025) y proyectados (2026–2030) de una serie."""
    r = real[serie].loc[:2025] / 1e3
    p = proy[(proy["serie"] == serie) & (proy["variable"] == "litros")]
    modelos = p[p["escenario"].isin(list(ESCENARIOS))]
    rango = modelos.groupby("anio").agg(li=("li_80", "min"), ls=("ls_80", "max")) / 1e3
    x_rango = [2025] + list(rango.index)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_rango, y=[r.loc[2025]] + list(rango["ls"]), mode="lines",
                             line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x_rango, y=[r.loc[2025]] + list(rango["li"]), mode="lines",
                             line=dict(width=0), fill="tonexty", fillcolor="rgba(120,120,120,0.13)",
                             name="Rango de la central y los 2 escenarios con su intervalo al 80%",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r.index, y=r, mode="lines+markers", name="Real",
                             line=dict(color=AZUL, width=2.5), marker=dict(size=5),
                             hovertemplate="Real: %{y:,.0f} mil L<extra></extra>"))
    for escenario, (nombre, color, trazo) in ESCENARIOS.items():
        e = p[p["escenario"] == escenario].sort_values("anio")
        if e.empty:
            continue
        fig.add_trace(go.Scatter(
            x=[2025] + list(e["anio"]), y=[r.loc[2025]] + list(e["valor"] / 1e3), mode="lines",
            name=nombre, line=dict(color=color, width=2, dash=trazo),
            hovertemplate=nombre.split(",")[0].split(":")[0] + ": %{y:,.0f} mil L<extra></extra>"))
    fig.update_layout(
        title=dict(text=f"{serie}: litros por año (miles)", font=dict(color=TEXTO, size=15)),
        template="plotly_white", hovermode="x unified", height=360, showlegend=False,
        font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"),
        margin=dict(l=55, r=15, t=50, b=35),
        yaxis=dict(gridcolor=REJILLA, tickformat=",.0f", rangemode="tozero"),
        xaxis=dict(gridcolor=REJILLA, dtick=2),
    )
    return fig


def leyenda():
    partes = [f'<span style="color:{AZUL}">━━</span> Real']
    for nombre, color, trazo in ESCENARIOS.values():
        linea = "┈┈" if trazo == "dot" else "━━"
        partes.append(f'<span style="color:{color}">{linea}</span> {nombre}')
    partes.append('<span style="color:#bbb">██</span> Rango de la central y los 2 escenarios con su intervalo al 80%')
    return '<p class="leyenda">' + " &nbsp; ".join(partes) + "</p>"


def tabla_html(df, decimales=1):
    return df.to_html(index=False, border=0, classes="tabla", na_rep="—",
                      float_format=lambda x: f"{x:,.{decimales}f}")


def tabla_2030(proy):
    p = proy[(proy["variable"] == "litros") & (proy["anio"] == 2030)
             & (proy["escenario"].isin(list(ESCENARIOS)))].copy()
    p["texto"] = p.apply(lambda f: f"{f['valor'] / 1e3:,.0f} ({f['cambio_vs_2025_pct']:+.0f}%)", axis=1)
    p["ic80"] = p.apply(lambda f: f"{f['li_80'] / 1e3:,.0f}–{f['ls_80'] / 1e3:,.0f}", axis=1)
    t = p.pivot(index="serie", columns="escenario", values=["texto", "ic80"]).loc[SERIES]
    real = proy[proy["variable"] == "litros"].groupby("serie")["real_2025"].first().loc[SERIES] / 1e3
    salida = pd.DataFrame({"Serie": SERIES, "2025 real": real.map("{:,.0f}".format).to_numpy()})
    for e in ESCENARIOS:
        corto = {"baseline": "Central", "tendencia_larga": "T. larga",
                 "tendencia_reciente": "T. reciente"}[e]
        salida[f"{corto}: 2030 (cambio)"] = t[("texto", e)].fillna("—").to_numpy()
        salida[f"{corto}: IC 80%"] = t[("ic80", e)].fillna("—").to_numpy()
    return salida


if __name__ == "__main__":
    panel = cargar_panel()
    real = anual(panel)
    proy = pd.read_csv(REPORTES / "e_ron_proyecciones.csv")
    horizonte = pd.read_csv(REPORTES / "e_ron_validacion_horizonte.csv")
    reciente = pd.read_csv(REPORTES / "e_ron_validacion_reciente.csv")
    por_serie = pd.read_csv(REPORTES / "e_ron_validacion_resumen.csv")
    conformal = pd.read_csv(REPORTES / "e_ron_conformal.csv")
    conformal_series = pd.read_csv(REPORTES / "e_ron_conformal_series.csv")
    coherencia = pd.read_csv(REPORTES / "e_ron_coherencia.csv")
    tendencias = pd.read_csv(REPORTES / "e_ron_tendencias.csv")

    secciones, primera = [], True
    for grupo, series in GRUPOS.items():
        figs = []
        for serie in series:
            figs.append(figura(serie, real, proy).to_html(
                full_html=False, include_plotlyjs="cdn" if primera else False))
            primera = False
        secciones.append(f"<h3>{TITULOS_GRUPO[grupo]}</h3><div class='rejilla'>"
                         + "".join(f"<div>{f}</div>" for f in figs) + "</div>")

    h = horizonte[horizonte["variable"] == "litros"][
        ["modelo", "horizonte", "mape", "mape_baseline", "mejora_vs_baseline_pct",
         "gana_al_baseline_pct", "sesgo_pct", "n"]]
    h.columns = ["Modelo", "Horizonte (años)", "MAPE %", "MAPE baseline %",
                 "Mejora vs baseline %", "Gana al baseline (% de casos)", "Sesgo %", "Casos"]
    rec = reciente[reciente["variable"] == "litros"].pivot_table(
        index=["periodo", "horizonte"], columns="modelo", values=["mape", "sesgo_pct"]).round(1)
    rec.columns = [f"{'MAPE' if a == 'mape' else 'Sesgo'} {b}" for a, b in rec.columns]
    rec = rec.reset_index().rename(columns={"periodo": "Años objetivo", "horizonte": "Horizonte"})
    ps = por_serie[(por_serie["variable"] == "litros") & (por_serie["horizonte"].isin([1, 4]))]
    ps = ps.pivot_table(index="serie", columns=["horizonte", "modelo"], values="mape").loc[SERIES]
    ps.columns = [f"h={a}: {b}" for a, b in ps.columns]
    ps = ps.reset_index().rename(columns={"serie": "Serie"})
    conf = conformal[conformal["variable"] == "litros"].pivot_table(
        index=["modelo", "horizonte"], columns="nivel_pct",
        values=["q_relativo_pct", "cobertura_pct"]).reset_index()
    conf.columns = ["Modelo", "Horizonte", "Cobertura 80 %", "Cobertura 95 %",
                    "Ancho ± 80 %", "Ancho ± 95 %"]
    cs = conformal_series[(conformal_series["variable"] == "litros")
                          & conformal_series["modelo"].isin(list(ESCENARIOS))]
    cs = cs.pivot_table(index="serie", columns="modelo",
                        values=["factor", "cobertura_80_pct", "cobertura_comun_80_pct"])
    cs = cs.reindex(SERIES).round(2)
    cs.columns = [{"factor": "Factor", "cobertura_80_pct": "Cobertura 80% por serie",
                   "cobertura_comun_80_pct": "Cobertura 80% ancho común"}[a] + f" · {b}"
                  for a, b in cs.columns]
    cs = cs.reset_index().rename(columns={"serie": "Serie"})
    tend = tendencias.pivot(index="serie", columns="escenario", values="tendencia_anual_pct").loc[SERIES]
    tend = tend.reset_index()
    tend.columns = ["Serie", "Tendencia larga (% anual)", "Tendencia reciente (% anual)"]
    coh = coherencia[coherencia["anio"] == 2030][["revision", "escenario", "directo",
                                                  "de_abajo_hacia_arriba", "diferencia_pct"]]
    coh.columns = ["Revisión", "Escenario", "Proyección directa (L)", "De abajo hacia arriba (L)",
                   "Diferencia %"]
    comp = proy[(proy["variable"] == "litros") & (proy["anio"] == 2030)].pivot_table(
        index="serie", columns="escenario", values="cambio_vs_2025_pct").loc[SERIES]
    comp = comp[["baseline", "lineal", "tendencia_larga", "ridge_boosting", "tendencia_reciente"]]
    comp.columns = ["Baseline", "Regresión lineal", "Ridge t. larga", "Ridge + boosting",
                    "Ridge t. reciente"]
    comp = comp.reset_index().rename(columns={"serie": "Serie"})

    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3: proyecciones del ron a 2030</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1200px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.82rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 9px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666}}.tabla td:first-child,.tabla th:first-child{{text-align:left}}
.nota{{color:#666;font-size:0.9rem}}.leyenda{{font-size:0.85rem;color:#444}}
.rejilla{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:0.5rem}}
.aviso{{background:#fff6ef;border-left:4px solid #f47230;padding:0.6rem 1rem;margin:1rem 0}}
code{{background:#f3f3f3;padding:0 3px}}</style></head><body>
<h1>Parte 3: proyecciones del ron a 2030</h1>
<p>El ron y sus cuatro líneas, sus formatos, y Bacardi, Captain Morgan y Malibu, en litros por año.
Solo variables temporales (tendencia, mes del año, días hábiles, festivos y pandemia), sin modelos de
series de tiempo ni rezagos: regresión lineal, Ridge y Ridge + Gradient Boosting sobre los residuos,
contra el baseline de repetir el último año. El método completo está en
<code>src/e_proyecciones_ron/METODO.md</code>.</p>

<div class="aviso"><b>Cómo leer la central y los escenarios.</b> Con el mismo criterio que la parte del
mercado, el tequila, el whisky y el vodka (<code>src/e_proyecciones/</code>), la <b>central es el
baseline</b>: repetir los últimos 12 meses (noviembre de 2025 a octubre de 2026). Ningún modelo le gana
en todos los horizontes: a 0 y 1 años empatan o pierden, y su ventaja a 2–4 años sale sobre todo de los
cortes de 2019–2021, cuando el baseline repetía años de la pandemia. La central es plana a propósito:
es el último año observado, no un pronóstico de que el ron se detiene.
Los <b>escenarios</b> son la Ridge con <b>tendencia larga</b> (desde 2012: el ron regresa a su ritmo de
2012–2026) y con <b>tendencia reciente</b> (últimos 5 años: sigue la caída de después de la pandemia).
En los años 2023–2025 <b>todos los modelos sobreestimaron</b> (9% a 14% a 2–4 años).
<br><b>Rebote:</b> en Malibu y el saborizado, que crecieron hasta 2021 y caen desde entonces, la
tendencia larga regresa a la tendencia de 2012–2021 (Malibu pasa de 257 a 295 mil L entre 2026 y
2027). Es un supuesto del modelo, no algo que muestren los años recientes.</div>

<h2>1. Proyecciones</h2>
{leyenda()}
{''.join(secciones)}
<h2>2. Tabla de 2030 (miles de litros, cambio contra 2025)</h2>
<p class="nota">IC 80% conformal. 2026 = enero–octubre reales + noviembre–diciembre proyectados.
El intervalo de los minis es aproximado (ver METODO.md).</p>
<h3>Todos los modelos: cambio % de 2030 contra 2025</h3>
<p class="nota">La regresión lineal y la Ridge + boosting usan la misma ventana que la tendencia larga y
dan casi lo mismo: con estas variables, ni la regularización ni los árboles sobre los residuos cambian
la proyección.</p>
{tabla_html(comp)}
{tabla_html(tabla_2030(proy))}

<h2>3. Validación al mismo horizonte</h2>
<p class="nota">Origen en octubre de cada año de 2016 a 2024 (como octubre de 2026 en la proyección
final), entrenando solo con datos hasta ese mes. Horizonte 0 = el año del origen (10 meses reales + 2
proyectados), 1 a 4 = los años siguientes; 2030 es el horizonte 4. Error del total anual, en las 12
series sin minis. Sesgo positivo = sobreestimó.</p>
{tabla_html(h)}
<h3>Años antiguos contra años recientes</h3>
<p class="nota">El mismo error, separado por el año que se proyectaba. En 2023–2025 todos los modelos
se quedaron arriba de lo real.</p>
{tabla_html(rec)}
<h3>Por serie (MAPE % del total anual, horizontes 1 y 4)</h3>
{tabla_html(ps)}

<h2>4. Intervalos conformales</h2>
<p class="nota">Split Conformal normalizado (notebook 18): el ancho sale de los errores de validación de
cada modelo en cada horizonte (q) y se multiplica por el factor de volatilidad de cada serie (f): su
error medio entre el error medio de las 12 series. Intervalo = proyección × exp(±q·f). El ancho de la
tabla es el de una serie con f = 1. Cobertura medida dejando fuera un origen a la vez (q y f se
recalculan sin él); la nominal es 80% y 95%.</p>
{tabla_html(conf)}
<h3>Por serie</h3>
<p class="nota">Con un ancho común para las 12 series, la cobertura global era la nominal pero las series
volátiles (Malibu, el saborizado, el 750 ml) quedaban cubiertas en mucho menos de 80% de los casos y
las estables (el ron, el especiado) casi siempre. Con el factor por serie la cobertura de cada una se
acerca a la nominal. Cobertura en todos los horizontes.</p>
{tabla_html(cs)}

<h2>5. Qué tendencia estimó cada modelo</h2>
<p class="nota">Coeficiente de la tendencia de la Ridge en log(litros), convertido a % por año
(exp(b) − 1), con mes del año, días hábiles y pandemia controlados.</p>
{tabla_html(tend)}

<h2>6. Coherencia</h2>
<p class="nota">Las cuatro líneas deben sumar el ron. Y Bacardi de abajo hacia arriba = litros
proyectados de cada línea × la parte de Bacardi en esa línea en los últimos 12 meses (supuesto: se
mantiene). Año 2030.</p>
{tabla_html(coh)}
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
