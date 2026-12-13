"""Reporte de la Parte 3 (ron) -> reports/e_ron_proyecciones.html.

Lee la serie real y las salidas de validacion.py y proyeccion.py. No ajusta nada.
Uso: python src/e_proyecciones_ron/graficas.py  (después de validacion.py y proyeccion.py)
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from series import GRUPOS, SERIE_MINIS, SERIES, anual, cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
SALIDA = REPORTES / "e_ron_proyecciones.html"
AZUL, TEXTO, TEXTO_2, REJILLA = "#257de0", "#191919", "#666666", "#e6e6e6"
ANIO_FINAL = 2029
NOMBRE_CENTRAL = {
    "baseline": "Central: repetir los últimos 12 meses (baseline)",
    "ventana_reciente": "Central: Ridge con los últimos 5 años",
    "tendencia_larga": "Central: Ridge desde 2012",
    "lineal": "Central: regresión lineal",
    "ridge_boosting": "Central: Ridge + boosting",
    "ridge_var": "Central: Ridge sobre crecimientos (ridge_var, de Ramsés)",
    "ensamble": "Central: promedio de baseline y ridge_var (ensamble, de Ramsés)",
}
ESCENARIOS = {  # nombre en el reporte, color, trazo (la central se agrega con central_de)
    "tendencia_larga": ("Escenario larga: Ridge con tendencia desde 2012", "#f47230", "solid"),
    "tendencia_reciente": ("Escenario reciente: Ridge con quiebre en 2022", "#8a3ffc", "solid"),
}


def central_de(proy, variable="litros"):
    """El modelo central que eligió la regla (columna es_central de proyeccion.py)."""
    return proy.loc[(proy["variable"] == variable) & proy["es_central"], "escenario"].iloc[0]


def lineas(proy):
    """Central (negra, punteada) y los dos escenarios, en el orden de la leyenda."""
    central = central_de(proy)
    return {"central": (central, NOMBRE_CENTRAL.get(central, f"Central: {central}"), "#191919", "dot"),
            **{e: (e, *v) for e, v in ESCENARIOS.items()}}
TITULOS_GRUPO = {"ron": "El ron", "linea": "Las cuatro líneas del ron",
                 "formato": "Los formatos del ron", "marca": "Bacardi, Captain Morgan y Malibu"}


def figura(serie, real, proy):
    """Litros anuales reales (2012–2025) y proyectados (2026–2029) de una serie. La banda es
    el intervalo al 80% de la central; los escenarios no llevan intervalo (como en Ramsés)."""
    r = real[serie].loc[:2025] / 1e3
    p = proy[(proy["serie"] == serie) & (proy["variable"] == "litros")]
    rango = (p[p["es_central"]].set_index("anio")[["li_80", "ls_80"]]
             .rename(columns={"li_80": "li", "ls_80": "ls"}) / 1e3)
    x_rango = [2025] + list(rango.index)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_rango, y=[r.loc[2025]] + list(rango["ls"]), mode="lines",
                             line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=x_rango, y=[r.loc[2025]] + list(rango["li"]), mode="lines",
                             line=dict(width=0), fill="tonexty", fillcolor="rgba(120,120,120,0.13)",
                             name="Intervalo al 80% de la central",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=r.index, y=r, mode="lines+markers", name="Real",
                             line=dict(color=AZUL, width=2.5), marker=dict(size=5),
                             hovertemplate="Real: %{y:,.0f} mil L<extra></extra>"))
    for escenario, nombre, color, trazo in lineas(proy).values():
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


def leyenda(proy):
    partes = [f'<span style="color:{AZUL}">━━</span> Real']
    for _, nombre, color, trazo in lineas(proy).values():
        linea = "┈┈" if trazo == "dot" else "━━"
        partes.append(f'<span style="color:{color}">{linea}</span> {nombre}')
    partes.append('<span style="color:#bbb">██</span> Intervalo al 80% de la central')
    return '<p class="leyenda">' + " &nbsp; ".join(partes) + "</p>"


def tabla_html(df, decimales=1):
    return df.to_html(index=False, border=0, classes="tabla", na_rep="—",
                      float_format=lambda x: f"{x:,.{decimales}f}")


def tabla_final(proy, anio=ANIO_FINAL, variable="litros"):
    """Central con su IC 80% y los dos escenarios (sin intervalo) en el último año. Litros en
    miles; dólares en millones."""
    escala, fmt = (1e3, "{:,.0f}") if variable == "litros" else (1e6, "{:,.2f}")
    p = proy[(proy["variable"] == variable) & (proy["anio"] == anio)].copy()
    p["texto"] = p.apply(lambda f: f"{fmt.format(f['valor'] / escala)} ({f['cambio_vs_2025_pct']:+.0f}%)",
                         axis=1)
    p["ic80"] = p.apply(lambda f: f"{fmt.format(f['li_80'] / escala)}–{fmt.format(f['ls_80'] / escala)}",
                        axis=1)
    t = p.pivot(index="serie", columns="escenario", values=["texto", "ic80"]).loc[SERIES]
    real = proy[proy["variable"] == variable].groupby("serie")["real_2025"].first().loc[SERIES] / escala
    salida = pd.DataFrame({"Serie": SERIES, "2025 real": real.map(fmt.format).to_numpy()})
    central = central_de(proy, variable)
    salida[f"Central: {anio} (cambio)"] = t[("texto", central)].to_numpy()
    salida["Central: IC 80%"] = t[("ic80", central)].to_numpy()
    for e, corto in [("tendencia_larga", "Escenario larga"), ("tendencia_reciente", "Escenario reciente")]:
        salida[f"{corto}: {anio} (cambio)"] = t[("texto", e)].to_numpy()
    return salida


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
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
    vs_base = pd.read_csv(REPORTES / "e_ron_validacion_vs_baseline.csv")
    central = central_de(proy)
    nombre_central = NOMBRE_CENTRAL.get(central, central).replace("Central: ", "")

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
    vb = vs_base[(vs_base["variable"] == "litros") & (vs_base["horizonte"] >= 1)].copy()
    vb["txt"] = (vb["mejora_pts"].map("{:+.1f}".format) + " ± " + vb["mejora_de"].map("{:.1f}".format)
                 + " (" + vb["n_cortes"].astype(str) + ")")
    vb = vb.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt",
                        aggfunc="first").reset_index()
    vb = vb.rename(columns={"periodo": "Cortes", "horizonte": "Horizonte"})
    rec = reciente[reciente["variable"] == "litros"].pivot_table(
        index=["periodo", "horizonte"], columns="modelo", values=["mape", "sesgo_pct"]).round(1)
    rec.columns = [f"{'MAPE' if a == 'mape' else 'Sesgo'} {b}" for a, b in rec.columns]
    rec = rec.reset_index().rename(columns={"periodo": "Años objetivo", "horizonte": "Horizonte"})
    ps = por_serie[(por_serie["variable"] == "litros") & (por_serie["horizonte"].isin([1, 3]))
                   & por_serie["modelo"].isin(["baseline", central, "tendencia_larga"])]
    ps = ps.pivot_table(index="serie", columns=["horizonte", "modelo"], values="mape").loc[SERIES]
    ps.columns = [f"h={a}: {b}" for a, b in ps.columns]
    ps = ps.reset_index().rename(columns={"serie": "Serie"})
    conf = conformal[(conformal["variable"] == "litros") & (conformal["modelo"] == central)]
    conf = conf.pivot_table(index="horizonte", columns="nivel_pct",
                            values=["q_relativo_pct", "cobertura_pct", "cobertura_comun_pct",
                                    "cobertura_ramses_pct"])
    conf.columns = [{"q_relativo_pct": "Ancho ±", "cobertura_pct": "Cobertura",
                     "cobertura_comun_pct": "Cobertura ancho común",
                     "cobertura_ramses_pct": "Cobertura método Ramsés"}[a] + f" {b}%"
                    for a, b in conf.columns]
    conf = conf.reset_index().rename(columns={"horizonte": "Horizonte"})
    cs = conformal_series[(conformal_series["variable"] == "litros")
                          & (conformal_series["modelo"] == central)].set_index("serie")
    cs = cs[["factor", "cobertura_80_pct", "cobertura_comun_80_pct", "cobertura_ramses_80_pct"]]
    cs = cs.reindex(SERIES).round(2).reset_index()
    cs.columns = ["Serie", "Factor f", "Cobertura 80%: normalizado (oficial)",
                  "Cobertura 80%: ancho común", "Cobertura 80%: solo errores de la serie (Ramsés)"]
    tend = tendencias.pivot(index="serie", columns="escenario", values="tendencia_anual_pct").loc[SERIES]
    tend = tend[["tendencia_larga", "tendencia_reciente", "ventana_reciente"]].reset_index()
    tend.columns = ["Serie", "Ridge desde 2012 (% anual)", "Ridge, pendiente desde 2022 (% anual)",
                    "Ridge últimos 5 años (% anual)"]
    coh = coherencia[(coherencia["anio"] == ANIO_FINAL)
                     & coherencia["escenario"].isin([central, *ESCENARIOS])][
        ["revision", "escenario", "directo", "de_abajo_hacia_arriba", "diferencia_pct"]]
    coh.columns = ["Revisión", "Modelo", "Proyección directa (L)", "De abajo hacia arriba (L)",
                   "Diferencia %"]
    comp = proy[(proy["variable"] == "litros") & (proy["anio"] == ANIO_FINAL)].pivot_table(
        index="serie", columns="escenario", values="cambio_vs_2025_pct").loc[SERIES]
    comp = comp[["baseline", "ridge_var", "ensamble", "ventana_reciente", "lineal",
                 "tendencia_larga", "ridge_boosting", "tendencia_reciente"]]
    comp.columns = ["Baseline", "Ridge sobre crecimientos (Ramsés)", "Ensamble (Ramsés)",
                    "Ridge últimos 5 años", "Regresión lineal", "Ridge desde 2012",
                    "Ridge + boosting", "Ridge con quiebre en 2022"]
    comp = comp.reset_index().rename(columns={"serie": "Serie"})
    central_usd = central_de(proy, "venta_usd")

    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Parte 3: proyecciones del ron a {ANIO_FINAL}</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1200px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.82rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 9px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666}}.tabla td:first-child,.tabla th:first-child{{text-align:left}}
.nota{{color:#666;font-size:0.9rem}}.leyenda{{font-size:0.85rem;color:#444}}
.rejilla{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:0.5rem}}
.aviso{{background:#fff6ef;border-left:4px solid #f47230;padding:0.6rem 1rem;margin:1rem 0}}
code{{background:#f3f3f3;padding:0 3px}}</style></head><body>
<h1>Parte 3: proyecciones del ron a {ANIO_FINAL}</h1>
<p>El ron y sus cuatro líneas, sus formatos, y Bacardi, Captain Morgan y Malibu, en litros por año, del
cierre de 2026 a {ANIO_FINAL}. Mismo horizonte, validación, regla para la central y columnas de salida que la
parte del mercado, el tequila, el whisky y el vodka (<code>src/e_proyecciones/</code>). Se comparan seis modelos
propios con variables temporales (tendencia, mes del año, días hábiles, festivos y pandemia) y dos de la parte de
Ramsés que usan el crecimiento de hace 12 meses (<code>ridge_var</code> y <code>ensamble</code>). El método completo
está en <code>src/e_proyecciones_ron/METODO.md</code>.</p>

<div class="aviso"><b>Cómo leer la central y los escenarios.</b> La central sale de la regla común con la
parte de Ramsés: un modelo reemplaza al baseline (repetir los últimos 12 meses) solo si le gana en
promedio en todos los horizontes de 1 a 3 años, con todos los cortes y con los de 2020 en adelante; entre los
que la cumplen, gana el de mayor mejora. En litros es la <b>{nombre_central}</b> (en dólares, la central es
<b>{central_usd}</b>). En la práctica crece al ritmo interanual promedio desde 2014, más lento que la caída de
2021–2025. Su ventaja a 1 año es chica (tabla 3.2): la central es la proyección con menos error en la
validación, no una certeza.
Los <b>escenarios</b> no llevan intervalo: dicen "qué pasa si". <b>Larga</b>: la Ridge con tendencia desde
2012 (el ron regresa a su ritmo de 2012–2026). <b>Reciente</b>: la misma Ridge con un quiebre de pendiente
en enero de 2022, como el escenario reciente de Ramsés. En los años 2023–2025 todos los modelos
sobreestimaron (tabla 3.3).</div>

<h2>1. Proyecciones</h2>
{leyenda(proy)}
{''.join(secciones)}
<h2>2. Tabla de {ANIO_FINAL} en dólares (millones de dólares corrientes, cambio contra 2025)</h2>
<p class="nota">La variable principal del contrato, como en la parte de Ramsés. Central en dólares:
<b>{central_usd}</b> (la regla se aplica por variable). Los dólares mezclan volumen y precio. IC 80%
conformal, solo de la central. 2026 = enero–octubre reales + noviembre–diciembre proyectados.</p>
{tabla_html(tabla_final(proy, variable="venta_usd"))}
<h3>La misma tabla en litros (miles de litros, cambio contra 2025)</h3>
<p class="nota">El intervalo de los minis es aproximado (ver METODO.md).</p>
{tabla_html(tabla_final(proy))}
<h3>Todos los modelos: cambio % de {ANIO_FINAL} contra 2025</h3>
<p class="nota">La regresión lineal y la Ridge + boosting usan la misma ventana que la Ridge desde 2012 y
dan casi lo mismo: con estas variables, ni la regularización ni los árboles sobre los residuos cambian la
proyección.</p>
{tabla_html(comp)}

<h2>3. Validación en la misma posición que la proyección</h2>
<p class="nota">Corte en octubre de cada año de 2017 a 2024 (como octubre de 2026 en la proyección real),
entrenando solo con datos hasta ese mes. Horizonte 0 = el año del corte (10 meses reales + 2 proyectados),
1 a 3 = los años siguientes; {ANIO_FINAL} es el horizonte 3. La Ridge con quiebre en 2022 solo se valida con
cortes de 2023 y 2024. Error del total anual, en las 12 series sin minis. Sesgo positivo = sobreestimó.</p>
<h3>3.1 MAPE por horizonte</h3>
{tabla_html(h)}
<h3>3.2 Mejora contra el baseline, con el corte como unidad</h3>
<p class="nota">Puntos de MAPE (positivo = mejor que el baseline): promedio ± desviación entre cortes
(número de cortes). En cada corte se promedia el error de las 12 series, porque no son independientes.</p>
{tabla_html(vb)}
<h3>3.3 Años antiguos contra años recientes</h3>
<p class="nota">El mismo error, separado por el año que se proyectaba.</p>
{tabla_html(rec)}
<h3>3.4 Por serie (MAPE % del total anual, horizontes 1 y 3)</h3>
{tabla_html(ps)}

<h2>4. Intervalo conformal de la central</h2>
<p class="nota">Split Conformal normalizado (notebook 18): el ancho sale de los errores de validación de
la central en cada horizonte (q, que no baja con el horizonte, como en Ramsés) y se multiplica por el factor
de volatilidad de cada serie (f): su error medio entre el error medio de las 12 series. Intervalo =
proyección × exp(±q·f). El ancho de la tabla es el de una serie con f = 1. La cobertura se mide dejando
fuera un corte a la vez. Se compara con dos alternativas: un ancho común para todas las series, y el método
de Ramsés (por serie, solo con sus 6 a 8 errores: el cuantil al 80% es el máximo y el del 95% no existe).</p>
{tabla_html(conf)}
<h3>Por serie</h3>
{tabla_html(cs)}

<h2>5. Qué tendencia estimó cada Ridge</h2>
<p class="nota">Coeficiente de la tendencia en log(litros), convertido a % por año (exp(b) − 1), con mes
del año, días hábiles y pandemia controlados. En la Ridge con quiebre es la pendiente desde 2022.</p>
{tabla_html(tend)}

<h2>6. Coherencia</h2>
<p class="nota">Las cuatro líneas deben sumar el ron. Y Bacardi de abajo hacia arriba = litros
proyectados de cada línea × la parte de Bacardi en esa línea en los últimos 12 meses (supuesto: se
mantiene). Año {ANIO_FINAL}.</p>
{tabla_html(coh)}
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
