"""Exploración de los datos -> reports/eda_exploracion.html

Complementa a 02 (EDA general), 03 (historia del ron Bacardi) y 04 (vías en litros). A diferencia de esos,
este reporte sale SOLO de las tablas chicas de data/, así que cualquiera lo puede regenerar sin el dato completo.
Sirve para "ver los datos" antes de decidir qué pregunta contestar: un explorador de series, el ranking de marcas,
qué tan pronosticable es cada serie y cómo se comportan las tiendas.

Uso: python3 src/06_eda_exploracion.py
Lee: data/iowa_mensual_marca.parquet y data/iowa_mensual_tienda_ron.parquet

Reglas que respeta (HANDOFF §4): litros recalculados, precio = dólares / litros, las familias vienen de la tabla
(no de category_name), no se suma tiendas_activas, los años se comparan completos y toda evaluación es temporal.
"""
from pathlib import Path
import html
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROY = Path(__file__).resolve().parents[1]
DATOS, SALIDA = PROY / "data", PROY / "reports" / "eda_exploracion.html"

# Paleta del EDA (misma que 02): un color fijo por familia
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948", "#00a3b4"]
GRIS, TXT, TXT2, GRID, SURF, NEGRO = "#9b9a95", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb", "#0b0b0b"
FAMILIAS = ["Whisky", "Vodka", "Ron", "Tequila/Mezcal", "Licores", "Brandy/Cognac", "Gin", "Otros", "RTD / cocteles"]
COLOR_FAMILIA = dict(zip(FAMILIAS, C))
SEQ = ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95"]
DIV = ["#c0392b", "#e58e7f", "#f6f5f2", "#8dbdee", "#256abf"]

ANIO_BASE = 2019            # año de comparación "antes de la pandemia"
ANIOS_PRUEBA = [2023, 2024, 2025]
MARCAS_EXPLORADOR = 40      # marcas más grandes que entran al explorador
MARCAS_RON = ["Captain Morgan", "Bacardi", "Malibu", "Admiral Nelson"]
PROYECTO = "Ron Bacardi (la serie del proyecto)"

# ---------- datos ----------
m = pd.read_parquet(DATOS / "iowa_mensual_marca.parquet")
m["mes"] = pd.to_datetime(m["mes"])
m["anio"] = m.mes.dt.year
t = pd.read_parquet(DATOS / "iowa_mensual_tienda_ron.parquet")
t["mes"] = pd.to_datetime(t["mes"])
t["anio"] = t.mes.dt.year

MESES = pd.date_range(m.mes.min(), m.mes.max(), freq="MS")
meses_por_anio = pd.Series(MESES.year).value_counts()
ANIOS = sorted(meses_por_anio[meses_por_anio == 12].index)          # años completos
ANIO_FIN, ANIO_INI = ANIOS[-1], ANIOS[0]
ULTIMO_MES = MESES[-1]
es_ron_bacardi = (m.familia == "Ron") & (m.marca == "Bacardi")


def serie(df, col="venta_usd"):
    """Serie mensual completa (meses sin venta = 0) de un subconjunto de la tabla por marca."""
    return df.groupby("mes")[col].sum().reindex(MESES, fill_value=0.0)


def anual(s):
    return s.groupby(s.index.year).sum()


def dinero(x):
    signo, x = ("-" if x < 0 else ""), abs(x)
    if x >= 1e9: return f"{signo}${x / 1e9:,.2f} mil M"
    if x >= 1e6: return f"{signo}${x / 1e6:,.1f}M"
    if x >= 1e4: return f"{signo}${x / 1e3:,.0f} mil"
    return f"{signo}${x:,.0f}"


def litros_txt(x):
    return f"{x / 1e6:,.2f}M L" if abs(x) >= 1e6 else f"{x / 1e3:,.0f} mil L"


def pct(x, signo=True):
    return "s/d" if x is None or not np.isfinite(x) else (f"{x:+.0%}" if signo else f"{x:.0%}")


# ---------- 1. explorador: series por entidad, con desgloses ----------
def paquete(df, desgloses):
    """Series de una entidad: total y cada desglose pedido, en dólares y litros (enteros, para que pese poco)."""
    def par(d):
        return [serie(d, "venta_usd").round().astype(int).tolist(), serie(d, "litros").round().astype(int).tolist()]
    salida = {"total": par(df), "des": {}}
    for nombre, col, maximo in desgloses:
        orden = df[df.anio == ANIO_FIN].groupby(col).venta_usd.sum().sort_values(ascending=False)
        orden = orden[orden > 0].index.tolist()
        principales = orden[:maximo]
        partes = {str(v): par(df[df[col] == v]) for v in principales}
        resto = df[~df[col].isin(principales)]
        if len(principales) == maximo and len(resto) and resto.venta_usd.sum() > 0:
            partes["Resto"] = par(resto)
        salida["des"][nombre] = partes
    return salida


BASICOS = [("Canal", "canal", 6), ("Formato", "formato", 5)]
entidades = []          # (id, grupo, nombre, paquete)
entidades.append(("mercado", "Mercado", "Todo el mercado de destilados", paquete(m, [("Familia", "familia", 9)] + BASICOS)))
entidades.append(("proyecto", "Proyecto", PROYECTO, paquete(m[es_ron_bacardi], [("Línea de ron", "segmento_ron", 4)] + BASICOS)))
for f in FAMILIAS:
    entidades.append((f"fam:{f}", "Familias", f, paquete(m[m.familia == f], [("Marca", "marca", 8)] + BASICOS)))
for s_ in m.segmento_ron.dropna().unique():
    entidades.append((f"seg:{s_}", "Ron por línea", f"Ron {s_.lower()}", paquete(m[m.segmento_ron == s_], [("Marca", "marca", 8)] + BASICOS)))
top_marcas = m[m.anio == ANIO_FIN].groupby("marca").venta_usd.sum().nlargest(MARCAS_EXPLORADOR).index.tolist()
for marca in sorted(set(top_marcas) | set(MARCAS_RON)):
    de_marca = m[m.marca == marca]
    con_ron = [("Línea de ron", "segmento_ron", 4)] if de_marca.segmento_ron.notna().any() else []
    entidades.append((f"marca:{marca}", f"Marcas (las {MARCAS_EXPLORADOR} más grandes de {ANIO_FIN} y las de ron)", marca,
                      paquete(de_marca, con_ron + BASICOS)))
CUBO = {"meses": [f"{d:%Y-%m}" for d in MESES], "anios": [int(a) for a in ANIOS], "base": ANIO_BASE,
        "ents": [{"id": i, "grupo": g, "nombre": n} for i, g, n, _ in entidades],
        "series": {i: p for i, _, _, p in entidades}}

# ---------- 2. ranking de marcas ----------
por_marca = m[m.anio.isin(ANIOS)].groupby(["marca", "anio"])[["venta_usd", "litros"]].sum().unstack("anio").fillna(0.0)
familia_marca = m[m.anio == ANIO_FIN].groupby(["marca", "familia"]).venta_usd.sum().reset_index().sort_values("venta_usd").groupby("marca").familia.last()
usd, lit = por_marca["venta_usd"], por_marca["litros"]
rk = pd.DataFrame({"usd": usd[ANIO_FIN], "litros": lit[ANIO_FIN], "usd_base": usd[ANIO_BASE], "litros_base": lit[ANIO_BASE],
                   "usd_ini": usd[ANIO_INI]})
rk["familia"] = familia_marca
rk = rk[rk.usd > 0].sort_values("usd", ascending=False)
mercado_fin = m[m.anio == ANIO_FIN].venta_usd.sum()
rk["share"] = rk.usd / mercado_fin
rk["precio"] = rk.usd / rk.litros
rk["cambio_usd"] = (rk.usd / rk.usd_base - 1).where(rk.usd_base > 0)
rk["cambio_litros"] = (rk.litros / rk.litros_base - 1).where(rk.litros_base > 0)
rk["cambio_largo"] = (rk.usd / rk.usd_ini - 1).where(rk.usd_ini > 0)
rk["lugar"] = np.arange(1, len(rk) + 1)
TOP_TABLA = 40
filas_marca = "".join(
    f"<tr{' class=\"foco\"' if r.Index == 'Bacardi' else ''}><td class='num'>{r.lugar}</td><td>{html.escape(r.Index)}</td><td>{html.escape(str(r.familia))}</td>"
    f"<td class='num' data-v='{r.usd:.0f}'>{dinero(r.usd)}</td><td class='num' data-v='{r.share:.5f}'>{r.share:.1%}</td>"
    f"<td class='num' data-v='{r.litros:.0f}'>{litros_txt(r.litros)}</td><td class='num' data-v='{r.precio:.2f}'>${r.precio:,.2f}</td>"
    f"<td class='num' data-v='{r.cambio_usd if pd.notna(r.cambio_usd) else 99:.4f}'>{pct(r.cambio_usd) if pd.notna(r.cambio_usd) else 'nueva'}</td>"
    f"<td class='num' data-v='{r.cambio_litros if pd.notna(r.cambio_litros) else 99:.4f}'>{pct(r.cambio_litros) if pd.notna(r.cambio_litros) else 'nueva'}</td>"
    f"<td class='num' data-v='{r.cambio_largo if pd.notna(r.cambio_largo) else 99:.4f}'>{pct(r.cambio_largo) if pd.notna(r.cambio_largo) else 'nueva'}</td></tr>"
    for r in pd.concat([rk.head(TOP_TABLA), rk.loc[[x for x in ["Bacardi"] if x in rk.index and rk.lugar[x] > TOP_TABLA]]]).itertuples())

MIN_BURBUJA = 1e6
bur = rk[(rk.usd >= MIN_BURBUJA) & rk.cambio_litros.notna()].copy()
TOPE = 3.0
bur["y"] = bur.cambio_litros.clip(upper=TOPE)
figs = {}


def base(fig, alto=380, titulo=None, yfmt=None, xfmt=None):
    fig.update_layout(height=alto, margin=dict(l=8, r=8, t=12, b=8), paper_bgcolor=SURF, plot_bgcolor=SURF,
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=TXT2), meta=dict(titulo=titulo),
        hoverlabel=dict(bgcolor="white", font_color=TXT),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TXT2)))
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, tickformat=xfmt)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=yfmt)
    return fig


f = go.Figure()
for fam in FAMILIAS:
    d = bur[(bur.familia == fam) & (bur.index != "Bacardi")]
    if len(d):
        f.add_scatter(x=d.usd, y=d.y, mode="markers", name=fam, text=d.index, customdata=np.c_[d.cambio_litros, d.litros / 1e3],
            marker=dict(color=COLOR_FAMILIA[fam], size=np.sqrt(d.usd / 1e6) * 3.2 + 5, opacity=.75, line=dict(color=SURF, width=1)),
            hovertemplate="<b>%{text}</b><br>Venta: %{x:$,.3s}<br>Litros vs " + str(ANIO_BASE) + ": %{customdata[0]:+.0%}<br>%{customdata[1]:,.0f} mil L<extra></extra>")
if "Bacardi" in bur.index:
    d = bur.loc[["Bacardi"]]
    f.add_scatter(x=d.usd, y=d.y, mode="markers+text", name="Bacardi", text=["Bacardi"], textposition="top center",
        textfont=dict(color=NEGRO, size=13), marker=dict(color=NEGRO, size=np.sqrt(d.usd / 1e6) * 3.2 + 5, line=dict(color=SURF, width=1.5)),
        customdata=np.c_[d.cambio_litros, d.litros / 1e3],
        hovertemplate="<b>Bacardi</b><br>Venta: %{x:$,.3s}<br>Litros vs " + str(ANIO_BASE) + ": %{customdata[0]:+.0%}<br>%{customdata[1]:,.0f} mil L<extra></extra>")
f.add_hline(y=0, line=dict(color=GRIS, width=1, dash="dot"))
figs["burbujas"] = base(f, 480, f"Marcas de más de {dinero(MIN_BURBUJA)}: tamaño en {ANIO_FIN} contra cambio en litros desde {ANIO_BASE}", "+.0%", "$,.2s")
figs["burbujas"].update_xaxes(type="log", dtick="D2", title="Venta " + str(ANIO_FIN) + " (USD, escala logarítmica)", showgrid=True, gridcolor=GRID)
figs["burbujas"].update_yaxes(title=f"Cambio en litros {ANIO_BASE} → {ANIO_FIN}")
figs["burbujas"].update_layout(hovermode="closest")
n_crecen, n_caen = int((bur.cambio_litros > 0).sum()), int((bur.cambio_litros < 0).sum())
texto_marcas = (f"De las {len(bur)} marcas que vendieron más de {dinero(MIN_BURBUJA)} en {ANIO_FIN} y ya existían en {ANIO_BASE}, "
    f"{n_crecen} venden más litros que en {ANIO_BASE} y {n_caen} venden menos. ")
if "Bacardi" in rk.index:
    b_ = rk.loc["Bacardi"]
    peor = int((bur.cambio_litros < b_.cambio_litros).sum())
    texto_marcas += (f"Bacardi (toda la marca) es la n.º {int(b_.lugar)} del mercado con {dinero(b_.usd)}; sus litros cambiaron "
        f"{pct(b_.cambio_litros)} desde {ANIO_BASE} y solo {peor} de esas {len(bur)} marcas cayeron más.")

# ---------- 2b. dentro del ron: las mismas gráficas de categorías, pero por marca y por línea ----------
ron_a = m[(m.familia == "Ron") & m.anio.isin(ANIOS)]
N_RON = 7
marcas_ron = ron_a[ron_a.anio == ANIO_FIN].groupby("marca").venta_usd.sum().nlargest(N_RON).index.tolist()
ron_a = ron_a.assign(grupo=ron_a.marca.where(ron_a.marca.isin(marcas_ron), "Resto del ron"))
rm = ron_a.groupby(["anio", "grupo"])[["venta_usd", "litros"]].sum().reset_index()
rm["share"] = rm.venta_usd / rm.groupby("anio").venta_usd.transform("sum")
rm["share_l"] = rm.litros / rm.groupby("anio").litros.transform("sum")
color_ron = {x: c for x, c in zip([x for x in marcas_ron if x != "Bacardi"], C)}
color_ron["Bacardi"], color_ron["Resto del ron"] = NEGRO, GRIS


def lineas_ron(col, hover, titulo, yfmt):
    fig = go.Figure()
    for g in marcas_ron + ["Resto del ron"]:
        d = rm[rm.grupo == g].sort_values("anio")
        fig.add_scatter(x=d.anio, y=d[col], name=g, mode="lines+markers", hovertemplate=hover,
            line=dict(color=color_ron[g], width=3.5 if g == "Bacardi" else 2, dash="dot" if g == "Resto del ron" else None),
            marker=dict(size=8 if g == "Bacardi" else 6, line=dict(color=SURF, width=1.5)))
    base(fig, 420, titulo, yfmt); fig.update_layout(hovermode="x unified")
    return fig


figs["ron_usd"] = lineas_ron("venta_usd", "%{y:$,.3s}", "Venta anual de ron por marca (USD)", "$,.2s")
figs["ron_litros"] = lineas_ron("litros", "%{y:,.3s} L", "Litros de ron por año y marca", ",.2s")
figs["ron_share"] = lineas_ron("share", "%{y:.1%}", "Participación de cada marca en la venta de ron (USD)", ".0%")
figs["ron_share_l"] = lineas_ron("share_l", "%{y:.1%}", "Participación de cada marca en los litros de ron", ".0%")

LINEAS = [x for x in ["Especiado", "Blanco", "Saborizado", "Oro / añejo"] if x in set(m.segmento_ron.dropna())]
rl = m[(m.familia == "Ron") & m.anio.isin(ANIOS)].groupby(["anio", "segmento_ron"])[["venta_usd", "litros"]].sum().reset_index()
bl = m[es_ron_bacardi & m.anio.isin(ANIOS)].groupby(["anio", "segmento_ron"])[["venta_usd", "litros"]].sum().reset_index()


def lineas_segmento(df, titulo, alto=380):
    fig = go.Figure()
    for x, c in zip(LINEAS, [C[1], C[0], C[4], C[3]]):
        d = df[df.segmento_ron == x].sort_values("anio")
        if d.litros.sum() < 0.005 * df.litros.sum():      # líneas con menos de 0.5% de los litros: solo estorban
            continue
        fig.add_scatter(x=d.anio, y=d.litros, name=x, mode="lines+markers", line=dict(color=c, width=2), marker=dict(size=6, line=dict(color=SURF, width=1.5)),
                        hovertemplate="%{y:,.3s} L")
    base(fig, alto, titulo, ",.2s"); fig.update_layout(hovermode="x unified"); fig.update_yaxes(rangemode="tozero")
    return fig


figs["ron_lineas"] = lineas_segmento(rl, "Litros de ron por línea: todo el ron")
figs["bac_lineas"] = lineas_segmento(bl, "Litros de ron por línea: solo Bacardi")

# lo mismo para las otras marcas grandes de ron, y al revés: quién vende cada línea
ron_ml = m[(m.familia == "Ron") & m.anio.isin(ANIOS)].groupby(["anio", "marca", "segmento_ron"])[["venta_usd", "litros"]].sum().reset_index()
OTRAS_RON = [x for x in MARCAS_RON if x != "Bacardi"]
for x in OTRAS_RON:
    figs[f"lineas_{x}"] = lineas_segmento(ron_ml[ron_ml.marca == x], f"Litros de ron por línea: solo {x}", 320)
fin_ml = ron_ml[ron_ml.anio == ANIO_FIN]
OTROS_COLORES = ["#00a3b4", "#8a5a2b", "#b0489f", "#6b8e23", "#c98a00", "#5b6b8a"]
color_marca = dict(color_ron)
for x in LINEAS:
    lider = fin_ml[fin_ml.segmento_ron == x].nlargest(5, "litros").marca.tolist()
    for marca in lider:
        if marca not in color_marca:
            color_marca[marca] = OTROS_COLORES[(len(color_marca) - len(color_ron)) % len(OTROS_COLORES)]
    d = ron_ml[ron_ml.segmento_ron == x]
    d = d.assign(grupo=d.marca.where(d.marca.isin(lider), "Resto")).groupby(["anio", "grupo"]).litros.sum().reset_index()
    fig = go.Figure()
    for g in lider + ["Resto"]:
        dd = d[d.grupo == g].sort_values("anio")
        if len(dd):
            fig.add_scatter(x=dd.anio, y=dd.litros, name=g, mode="lines+markers", hovertemplate="%{y:,.3s} L",
                line=dict(color=GRIS if g == "Resto" else color_marca[g], width=3.5 if g == "Bacardi" else 2, dash="dot" if g == "Resto" else None),
                marker=dict(size=7 if g == "Bacardi" else 5, line=dict(color=SURF, width=1)))
    base(fig, 340, f"Ron {x.lower()}: litros por marca", ",.2s"); fig.update_layout(hovermode="x unified"); fig.update_yaxes(rangemode="tozero")
    figs[f"linea_{x}"] = fig

tot_linea = fin_ml.groupby("segmento_ron").litros.sum()
tot_marca = fin_ml.groupby("marca").litros.sum()
partes_marca = []
for x in MARCAS_RON:
    d = fin_ml[fin_ml.marca == x].set_index("segmento_ron").litros
    if len(d):
        partes_marca.append(f"{x} es {d.max() / d.sum():.0%} {d.idxmax().lower()}")
partes_linea = []
for x in LINEAS:
    d = fin_ml[fin_ml.segmento_ron == x].set_index("marca").litros
    bac = d.get("Bacardi", 0.0) / d.sum()
    partes_linea.append(f"{x.lower()} ({tot_linea[x] / tot_linea.sum():.0%} del ron): {d.idxmax()} {d.max() / d.sum():.0%}"
                        + ("" if d.idxmax() == "Bacardi" else f", Bacardi {bac:.1%}" if bac < 0.01 else f", Bacardi {bac:.0%}"))
# ¿la caída de Bacardi es por estar en las líneas que caen, o por perder dentro de ellas?
# Se parte el cambio en litros en tres: lo que cayó todo el ron, la mezcla de líneas y la participación dentro de cada línea.
L_ = ron_ml.groupby(["segmento_ron", "anio"]).litros.sum().unstack("anio").reindex(LINEAS)
B_ = ron_ml[ron_ml.marca == "Bacardi"].groupby(["segmento_ron", "anio"]).litros.sum().unstack("anio").reindex(LINEAS).fillna(0.0)


def partes_caida(a0, a1=ANIO_FIN):
    b0, b1 = B_[a0].sum(), B_[a1].sum()
    parejo = b0 * L_[a1].sum() / L_[a0].sum()                 # si Bacardi hubiera seguido al ron en conjunto
    por_linea = (B_[a0] * L_[a1] / L_[a0]).sum()              # si en cada línea hubiera seguido a su línea
    return dict(inicio=b0, fin=b1, ron=parejo - b0, mezcla=por_linea - parejo, dentro=b1 - por_linea)


def cascada(a0):
    d = partes_caida(a0)
    fig = go.Figure(go.Waterfall(x=[f"Bacardi {a0}", "Cayó todo<br>el ron", "Sus líneas<br>cayeron más", "Participación<br>dentro de<br>sus líneas", f"Bacardi {ANIO_FIN}"],
        measure=["absolute", "relative", "relative", "relative", "total"], y=[d["inicio"], d["ron"], d["mezcla"], d["dentro"], d["fin"]],
        text=[litros_txt(d["inicio"])] + [f"{v / 1e3:+,.0f} mil L" for v in (d["ron"], d["mezcla"], d["dentro"])] + [litros_txt(d["fin"])], textposition="outside",
        connector=dict(line=dict(color=GRID)), decreasing=dict(marker=dict(color=C[7])), increasing=dict(marker=dict(color=C[2])), totals=dict(marker=dict(color=NEGRO)),
        hovertemplate="%{x}: %{y:,.3s} L<extra></extra>"))
    base(fig, 360, f"De dónde viene el cambio en litros de ron Bacardi, {a0} → {ANIO_FIN}", ",.2s")
    fig.update_layout(showlegend=False); fig.update_yaxes(range=[0, d["inicio"] * 1.18]); fig.update_xaxes(tickangle=0)
    return fig, d


figs["cascada_ini"], cas_ini = cascada(ANIO_INI)
figs["cascada_base"], cas_base = cascada(ANIO_BASE)
sin_bac = L_ - B_
filas_lineas = "".join(
    f"<tr><td>{x}</td><td class='num'>{litros_txt(L_.loc[x, ANIO_INI])}</td><td class='num'>{litros_txt(L_.loc[x, ANIO_FIN])}</td>"
    f"<td class='num'>{pct(L_.loc[x, ANIO_FIN] / L_.loc[x, ANIO_INI] - 1)}</td><td class='num'>{pct(sin_bac.loc[x, ANIO_FIN] / sin_bac.loc[x, ANIO_INI] - 1)}</td>"
    f"<td class='num'>{pct(B_.loc[x, ANIO_FIN] / B_.loc[x, ANIO_INI] - 1) if B_.loc[x, ANIO_INI] > 0 else 's/d'}</td>"
    f"<td class='num'>{B_.loc[x, ANIO_INI] / L_.loc[x, ANIO_INI]:.1%}</td><td class='num'>{B_.loc[x, ANIO_FIN] / L_.loc[x, ANIO_FIN]:.1%}</td></tr>" for x in LINEAS)
cambio_tot = cas_ini["fin"] - cas_ini["inicio"]
texto_cascada = (f"Los litros de ron Bacardi cambiaron {(cas_ini['fin'] / cas_ini['inicio'] - 1):+.0%} entre {ANIO_INI} y {ANIO_FIN} ({cambio_tot / 1e3:+,.0f} mil L). "
    f"De eso, {cas_ini['ron'] / cambio_tot:.0%} es que cayó todo el ron, {cas_ini['mezcla'] / cambio_tot:.0%} es que sus líneas cayeron más que el resto "
    f"y {cas_ini['dentro'] / cambio_tot:.0%} es participación perdida dentro de sus líneas. "
    f"Desde {ANIO_BASE} la parte de participación es {cas_base['dentro'] / 1e3:+,.0f} mil L: "
    f"{'dentro de sus líneas Bacardi ya no pierde terreno, le pega el mercado' if cas_base['dentro'] >= 0 else 'dentro de sus líneas sigue perdiendo terreno'}. "
    f"Es una cuenta contable, no causal: dice dónde está la caída, no por qué.")

texto_lineas = (f"En {ANIO_FIN}, medido en litros: {'; '.join(partes_marca)}. Cada marca grande vive casi entera en una sola línea, "
    f"así que competir por línea es competir contra una marca. Quién manda en cada una: {'; '.join(partes_linea)}.")

# índice en litros: mercado, ron, ron sin Bacardi y ron Bacardi
f = go.Figure()
for nombre, s_, color, ancho, dash in [("Todo el mercado", serie(m, "litros"), GRIS, 2, "dot"), ("Ron (todo)", serie(m[m.familia == "Ron"], "litros"), C[2], 2, None),
        ("Ron sin Bacardi", serie(m[(m.familia == "Ron") & (m.marca != "Bacardi")], "litros"), C[1], 2, None), ("Ron Bacardi", serie(m[es_ron_bacardi], "litros"), NEGRO, 3.5, None)]:
    a_ = anual(s_).loc[ANIOS]
    f.add_scatter(x=a_.index, y=a_ / a_.iloc[0] * 100, name=nombre, mode="lines+markers", line=dict(color=color, width=ancho, dash=dash), marker=dict(size=6),
                  hovertemplate="%{y:.0f}")
f.add_hline(y=100, line=dict(color=GRID, width=1))
figs["ron_indice"] = base(f, 380, f"Litros vendidos, índice {ANIO_INI} = 100", ",.0f"); figs["ron_indice"].update_layout(hovermode="x unified")

ron_tot = rm.groupby("anio")[["venta_usd", "litros"]].sum()
merc_tot = m[m.anio.isin(ANIOS)].groupby("anio")[["venta_usd", "litros"]].sum()
sh = rm.pivot(index="grupo", columns="anio", values="share").fillna(0.0)          # una marca que no existía ese año tiene 0%
sh_l = rm.pivot(index="grupo", columns="anio", values="share_l").fillna(0.0)
mov = (sh[ANIO_FIN] - sh[ANIO_INI]).drop("Resto del ron").sort_values()
texto_ron = (f"De {ANIO_INI} a {ANIO_FIN} el mercado pasó de {dinero(merc_tot.venta_usd[ANIO_INI])} a {dinero(merc_tot.venta_usd[ANIO_FIN])} "
    f"({pct(merc_tot.venta_usd[ANIO_FIN] / merc_tot.venta_usd[ANIO_INI] - 1)}) y el ron de {dinero(ron_tot.venta_usd[ANIO_INI])} a {dinero(ron_tot.venta_usd[ANIO_FIN])} "
    f"({pct(ron_tot.venta_usd[ANIO_FIN] / ron_tot.venta_usd[ANIO_INI] - 1)}); en litros, el mercado {pct(merc_tot.litros[ANIO_FIN] / merc_tot.litros[ANIO_INI] - 1)} "
    f"y el ron {pct(ron_tot.litros[ANIO_FIN] / ron_tot.litros[ANIO_INI] - 1)}. "
    + (f"Dentro del ron, Bacardi pasó de {sh.loc['Bacardi', ANIO_INI]:.0%} a {sh.loc['Bacardi', ANIO_FIN]:.0%} de los dólares "
       f"y de {sh_l.loc['Bacardi', ANIO_INI]:.0%} a {sh_l.loc['Bacardi', ANIO_FIN]:.0%} de los litros. " if "Bacardi" in sh.index else "")
    + f"La marca que más participación ganó fue {mov.index[-1]} ({mov.iloc[-1] * 100:+.1f} puntos) y la que más perdió, {mov.index[0]} ({mov.iloc[0] * 100:+.1f} puntos).")

# ---------- 3. qué tan pronosticable es cada serie ----------
def medidas(s):
    """Tamaño, tendencia, estacionalidad y error del método ingenuo (repetir el año anterior) de una serie mensual."""
    a = anual(s)
    reciente = s[s.index.year.isin(ANIOS[-4:])]
    indice = (reciente / reciente.groupby(reciente.index.year).transform("mean")).groupby(reciente.index.month).mean()
    wape, err_anual = [], []
    for T in ANIOS_PRUEBA:
        real, previo = s[s.index.year == T].values, s[s.index.year == T - 1].values
        if real.sum() > 0:
            wape.append(np.abs(real - previo).sum() / real.sum())
            err_anual.append(abs(previo.sum() / real.sum() - 1))
    return dict(usd=a[ANIO_FIN], cambio=a[ANIO_FIN] / a[ANIO_BASE] - 1 if a[ANIO_BASE] > 0 else np.nan,
                estac=indice.max() / indice.min() if indice.min() > 0 else np.nan,
                wape=np.mean(wape) if wape else np.nan, err_anual=np.mean(err_anual) if err_anual else np.nan,
                ceros=float((s <= 0).mean()))


candidatas = [("Mercado", "Todo el mercado", serie(m))]
candidatas += [("Familia", f_, serie(m[m.familia == f_])) for f_ in FAMILIAS]
candidatas += [("Marca", x, serie(m[m.marca == x])) for x in rk.head(12).index]
candidatas += [("Ron Bacardi", "Ron Bacardi (proyecto)", serie(m[es_ron_bacardi]))]
candidatas += [("Ron Bacardi por línea", f"Ron Bacardi {x.lower()}", serie(m[es_ron_bacardi & (m.segmento_ron == x)])) for x in m[es_ron_bacardi].segmento_ron.dropna().unique()]
candidatas += [("Ron Bacardi por canal", f"Ron Bacardi en {x.lower()}", serie(m[es_ron_bacardi & (m.canal == x)])) for x in m.canal.dropna().unique()]
candidatas += [("Ron Bacardi por formato", f"Ron Bacardi {x}", serie(m[es_ron_bacardi & (m.formato == x)])) for x in m.formato.dropna().unique()]
cand = pd.DataFrame([dict(nivel=n, serie=s_, **medidas(v)) for n, s_, v in candidatas])
cand = cand[cand.usd > 0]

# a nivel tienda: una serie por tienda que compró ron Bacardi
tb = t[t.grupo_marca == "Bacardi"].pivot_table(index="tienda", columns="mes", values="venta_usd", aggfunc="sum").reindex(columns=MESES).fillna(0.0)
wapes, ceros_tienda = [], []
for T in ANIOS_PRUEBA:
    real, previo = tb.loc[:, tb.columns.year == T], tb.loc[:, tb.columns.year == T - 1]
    activas = real.sum(axis=1) > 0
    wapes.append(pd.Series(np.abs(real.values - previo.values).sum(axis=1), index=tb.index)[activas] / real.sum(axis=1)[activas])
    ceros_tienda.append((real[activas] <= 0).values.mean())
wape_tienda = pd.concat(wapes)
fila_tienda = dict(nivel="Tienda", serie="Una tienda típica comprando ron Bacardi (mediana)", usd=float(tb.loc[:, tb.columns.year == ANIO_FIN].sum(axis=1).loc[lambda x: x > 0].median()),
                   cambio=np.nan, estac=np.nan, wape=float(wape_tienda.median()), err_anual=np.nan, ceros=float(np.mean(ceros_tienda)))
cand = pd.concat([cand, pd.DataFrame([fila_tienda])], ignore_index=True)


def celda_barra(v, maximo, color="#9ec5f4"):
    if not np.isfinite(v): return "<td class='num' data-v='9'>s/d</td>"
    ancho = min(100, 100 * v / maximo)
    return f"<td class='num barra' data-v='{v:.4f}'><span style='width:{ancho:.0f}%;background:{color}'></span><b>{v:.0%}</b></td>"


max_wape = float(cand.wape.replace(np.inf, np.nan).quantile(.95))
filas_cand = "".join(
    f"<tr{' class=\"foco\"' if 'proyecto' in r.serie else ''}><td>{html.escape(r.nivel)}</td><td>{html.escape(r.serie)}</td>"
    f"<td class='num' data-v='{r.usd:.0f}'>{dinero(r.usd)}</td>"
    f"<td class='num' data-v='{r.cambio if np.isfinite(r.cambio) else 99:.4f}'>{pct(r.cambio)}</td>"
    f"<td class='num' data-v='{r.estac if np.isfinite(r.estac) else 99:.3f}'>{'s/d' if not np.isfinite(r.estac) else f'{r.estac:.1f}×'}</td>"
    + celda_barra(r.wape, max_wape) +
    f"<td class='num' data-v='{r.err_anual if np.isfinite(r.err_anual) else 9:.4f}'>{pct(r.err_anual, False)}</td>"
    f"<td class='num' data-v='{r.ceros:.4f}'>{r.ceros:.0%}</td></tr>"
    for r in cand.itertuples())
c_merc, c_proy = cand[cand.serie == "Todo el mercado"].iloc[0], cand[cand.serie == "Ron Bacardi (proyecto)"].iloc[0]
texto_cand = (f"Repetir el año anterior se equivoca {c_merc.wape:.0%} mes a mes en todo el mercado, {c_proy.wape:.0%} en el ron Bacardi "
    f"y {fila_tienda['wape']:.0%} en una tienda típica; entre más chica la serie, más ruido. A nivel tienda, además, "
    f"{fila_tienda['ceros']:.0%} de los meses de una tienda que sí compró en el año están en cero: es demanda intermitente y "
    f"un pronóstico mensual por tienda sería de otra naturaleza que el de una serie agregada.")

# ---------- 4. dónde está Bacardi dentro del ron: canal × formato ----------
ron = m[m.familia == "Ron"]
CANALES = ron[ron.anio == ANIO_FIN].groupby("canal").litros.sum().sort_values(ascending=False).index.tolist()
FORMATOS = [x for x in ["Mini (≤100 ml)", "200–375 ml", "750 ml", "1 L", "1.75 L o más"] if x in set(ron.formato)]


def matriz(df, anio):
    return df[df.anio == anio].pivot_table(index="canal", columns="formato", values="litros", aggfunc="sum").reindex(index=CANALES, columns=FORMATOS).fillna(0.0)


ron_fin, bac_fin = matriz(ron, ANIO_FIN), matriz(ron[ron.marca == "Bacardi"], ANIO_FIN)
ron_base, bac_base = matriz(ron, ANIO_BASE), matriz(ron[ron.marca == "Bacardi"], ANIO_BASE)
visible = ron_fin / ron_fin.values.sum() >= 0.005                  # celdas con al menos 0.5% de los litros de ron
share_fin = (bac_fin / ron_fin).where(visible)
share_base = (bac_base / ron_base).where(visible & (ron_base > 0))
cambio_pp = (share_fin - share_base) * 100
peso = ron_fin / ron_fin.values.sum()


def mapa(z, texto, escala, titulo, zmid=None, extra=None):
    fig = go.Figure(go.Heatmap(z=z.values, x=FORMATOS, y=CANALES, text=texto, texttemplate="%{text}", textfont=dict(size=12),
        colorscale=[[i / (len(escala) - 1), c] for i, c in enumerate(escala)], zmid=zmid, xgap=3, ygap=3, showscale=False,
        customdata=extra, hovertemplate="%{y} · %{x}<br>%{text}<br>%{customdata:.1%} de los litros de ron<extra></extra>", hoverongaps=False))
    base(fig, 330, titulo)
    fig.update_layout(hovermode="closest"); fig.update_yaxes(autorange="reversed", showgrid=False); fig.update_xaxes(side="bottom")
    return fig


figs["mapa_share"] = mapa(share_fin, share_fin.map(lambda v: "" if pd.isna(v) else f"{v:.0%}").values, SEQ,
    f"Participación de Bacardi en los litros de ron, {ANIO_FIN}", extra=peso.values)
figs["mapa_cambio"] = mapa(cambio_pp, cambio_pp.map(lambda v: "" if pd.isna(v) else f"{v:+.1f} pp").values, DIV,
    f"Cambio en esa participación, {ANIO_BASE} → {ANIO_FIN} (puntos porcentuales)", zmid=0, extra=peso.values)
celda_max, celda_min = share_fin.stack().idxmax(), share_fin.stack().idxmin()
celda_peso = peso.stack().idxmax()
texto_mapa = (f"Bacardi tiene {bac_fin.values.sum() / ron_fin.values.sum():.0%} de los litros de ron en {ANIO_FIN}. Su mejor celda es "
    f"{celda_max[0].lower()} · {celda_max[1]} ({share_fin.loc[celda_max]:.0%}) y la peor {celda_min[0].lower()} · {celda_min[1]} "
    f"({share_fin.loc[celda_min]:.0%}). La celda donde más ron se vende es {celda_peso[0].lower()} · {celda_peso[1]} "
    f"({peso.loc[celda_peso]:.0%} de los litros de ron), y ahí Bacardi tiene {share_fin.loc[celda_peso]:.0%}. "
    f"Las celdas vacías son combinaciones con menos de 0.5% de los litros de ron.")

# ---------- 5. tiendas ----------
bt = t[(t.grupo_marca == "Bacardi") & t.anio.isin(ANIOS)].groupby(["tienda", "anio"]).venta_usd.sum().unstack("anio").fillna(0.0)
puente = []
for a in ANIOS[1:]:
    antes, ahora = bt[a - 1], bt[a]
    ambas, nuevas, perdidas = (antes > 0) & (ahora > 0), (antes <= 0) & (ahora > 0), (antes > 0) & (ahora <= 0)
    puente.append(dict(anio=a, mismas=(ahora - antes)[ambas].sum(), nuevas=ahora[nuevas].sum(), perdidas=-antes[perdidas].sum(),
                       n_nuevas=int(nuevas.sum()), n_perdidas=int(perdidas.sum()), n_mismas=int(ambas.sum()), total=ahora.sum() - antes.sum()))
puente = pd.DataFrame(puente)
f = go.Figure()
for col, nombre, color in [("mismas", "Tiendas que siguieron comprando", C[0]), ("nuevas", "Tiendas nuevas", C[2]), ("perdidas", "Tiendas que dejaron de comprar", C[7])]:
    f.add_bar(x=puente.anio, y=puente[col], name=nombre, marker=dict(color=color, line=dict(color=SURF, width=1)), hovertemplate="%{y:$,.3s}")
f.add_scatter(x=puente.anio, y=puente.total, name="Cambio total", mode="lines+markers", line=dict(color=NEGRO, width=2), hovertemplate="%{y:$,.3s}")
figs["puente"] = base(f, 400, "De dónde viene el cambio anual en la venta de ron Bacardi (USD contra el año anterior)", "$,.2s")
figs["puente"].update_layout(barmode="relative", hovermode="x unified", bargap=.3)
rec = puente[puente.anio > ANIO_BASE]
texto_puente = (f"Sumando {ANIO_BASE} → {ANIO_FIN}: la venta de ron Bacardi cambió {dinero(rec.total.sum())}. Las tiendas que compraron los dos años "
    f"aportaron {dinero(rec.mismas.sum())}, las nuevas {dinero(rec.nuevas.sum())} y las que dejaron de comprar {dinero(rec.perdidas.sum())}. "
    f"En {ANIO_FIN} entraron {int(puente.n_nuevas.iloc[-1]):,} tiendas y salieron {int(puente.n_perdidas.iloc[-1]):,}. "
    f"Aviso: una tienda que cambia de número (cambio de dueño) cuenta como una que sale y otra que entra.")

cuant = pd.DataFrame({a: bt[a][bt[a] > 0].quantile([.1, .25, .5, .75, .9]) for a in ANIOS}).T
f = go.Figure()
for q, nombre, ancho, dash in [(.9, "p90", 1.5, "dot"), (.75, "p75", 2, None), (.5, "Mediana", 3, None), (.25, "p25", 2, None), (.1, "p10", 1.5, "dot")]:
    f.add_scatter(x=cuant.index, y=cuant[q], name=nombre, mode="lines+markers", line=dict(color=C[0] if q == .5 else GRIS, width=ancho, dash=dash),
                  marker=dict(size=5), hovertemplate="%{y:$,.0f}")
figs["cuantiles"] = base(f, 380, "Compra anual de ron Bacardi por tienda que compra (USD): mediana y percentiles", "$,.2s")
figs["cuantiles"].update_yaxes(type="log", dtick="D2"); figs["cuantiles"].update_layout(hovermode="x unified")

meses_compra = (tb.loc[:, tb.columns.year == ANIO_FIN] > 0).sum(axis=1)
meses_compra = meses_compra[meses_compra > 0]
dist_meses = meses_compra.value_counts().reindex(range(1, 13), fill_value=0)
venta_por_meses = tb.loc[meses_compra.index, tb.columns.year == ANIO_FIN].sum(axis=1).groupby(meses_compra).sum().reindex(range(1, 13), fill_value=0.0)
f = go.Figure()
f.add_bar(x=dist_meses.index, y=dist_meses / dist_meses.sum(), name="% de las tiendas", marker=dict(color=C[0]), hovertemplate="%{y:.0%} de las tiendas")
f.add_bar(x=venta_por_meses.index, y=venta_por_meses / venta_por_meses.sum(), name="% de la venta", marker=dict(color=C[1]), hovertemplate="%{y:.0%} de la venta")
figs["meses"] = base(f, 380, f"En cuántos meses de {ANIO_FIN} compró ron Bacardi cada tienda", ".0%")
figs["meses"].update_layout(barmode="group", hovermode="x unified"); figs["meses"].update_xaxes(dtick=1, title="Meses con compra en el año")
texto_meses = (f"De las {len(meses_compra):,} tiendas que compraron ron Bacardi en {ANIO_FIN}, {(meses_compra == 12).mean():.0%} compraron los 12 meses "
    f"(y hacen {venta_por_meses[12] / venta_por_meses.sum():.0%} de la venta) y {(meses_compra <= 3).mean():.0%} compraron en 3 meses o menos. "
    f"La mediana compra {dinero(cuant.loc[ANIO_FIN, .5])} al año; en {ANIO_INI} eran {dinero(cuant.loc[ANIO_INI, .5])}.")

# condados
ct = t[t.anio.isin([ANIO_BASE, ANIO_FIN])]
ron_c = ct.groupby(["condado", "anio"]).venta_usd.sum().unstack("anio").fillna(0.0)
bac_c = ct[ct.grupo_marca == "Bacardi"].groupby(["condado", "anio"]).venta_usd.sum().unstack("anio").reindex(ron_c.index).fillna(0.0)
tiendas_c = ct[(ct.grupo_marca == "Bacardi") & (ct.anio == ANIO_FIN) & (ct.venta_usd > 0)].groupby("condado").tienda.nunique().reindex(ron_c.index).fillna(0).astype(int)
cond = pd.DataFrame({"ron": ron_c[ANIO_FIN], "bacardi": bac_c[ANIO_FIN], "share": bac_c[ANIO_FIN] / ron_c[ANIO_FIN],
                     "share_base": bac_c[ANIO_BASE] / ron_c[ANIO_BASE], "cambio_bac": bac_c[ANIO_FIN] / bac_c[ANIO_BASE] - 1, "tiendas": tiendas_c})
cond = cond[cond.ron > 0].sort_values("ron", ascending=False)
share_estado = cond.bacardi.sum() / cond.ron.sum()
f = go.Figure(go.Scatter(x=cond.ron, y=cond.share, mode="markers", text=cond.index.str.title(), customdata=np.c_[cond.bacardi, cond.tiendas],
    marker=dict(color=C[0], size=np.sqrt(cond.bacardi / 1e3) * 1.6 + 4, opacity=.7, line=dict(color=SURF, width=1)),
    hovertemplate="<b>%{text}</b><br>Ron: %{x:$,.3s}<br>Bacardi: %{customdata[0]:$,.3s} (%{y:.1%} del ron)<br>%{customdata[1]} tiendas<extra></extra>"))
f.add_hline(y=share_estado, line=dict(color=GRIS, width=1, dash="dot"), annotation_text=f"Iowa: {share_estado:.1%}", annotation_position="top left")
figs["condados"] = base(f, 420, f"Los {len(cond)} condados: venta de ron contra participación de Bacardi, {ANIO_FIN}", ".0%", "$,.2s")
figs["condados"].update_xaxes(type="log", dtick="D2", title=f"Venta de ron en el condado, {ANIO_FIN} (USD, escala logarítmica)", showgrid=True, gridcolor=GRID)
figs["condados"].update_yaxes(title="Bacardi como % del ron (USD)"); figs["condados"].update_layout(hovermode="closest")
filas_cond = "".join(
    f"<tr><td>{html.escape(r.Index.title())}</td><td class='num' data-v='{r.ron:.0f}'>{dinero(r.ron)}</td><td class='num' data-v='{r.bacardi:.0f}'>{dinero(r.bacardi)}</td>"
    f"<td class='num' data-v='{r.share:.4f}'>{r.share:.1%}</td><td class='num' data-v='{(r.share - r.share_base) * 100:.3f}'>{(r.share - r.share_base) * 100:+.1f} pp</td>"
    f"<td class='num' data-v='{r.cambio_bac:.4f}'>{pct(r.cambio_bac)}</td><td class='num'>{r.tiendas}</td></tr>" for r in cond.head(15).itertuples())
top5 = cond.head(5)
texto_cond = (f"Los 5 condados con más ron ({', '.join(top5.index.str.title())}) hacen {top5.ron.sum() / cond.ron.sum():.0%} del ron del estado "
    f"y {top5.bacardi.sum() / cond.bacardi.sum():.0%} del ron Bacardi. La participación de Bacardi va de {cond.share.min():.0%} a {cond.share.max():.0%} según el condado.")

# ---------- 6. estacionalidad comparada ----------
comparar = [("Todo el mercado", serie(m), GRIS, 2, "dot"), ("Ron", serie(m[m.familia == "Ron"]), C[2], 2, None),
            ("Ron Bacardi", serie(m[es_ron_bacardi]), NEGRO, 3.5, None), ("Captain Morgan", serie(m[m.marca == "Captain Morgan"]), C[1], 2, None),
            ("Tequila/Mezcal", serie(m[m.familia == "Tequila/Mezcal"]), C[3], 2, None), ("Whisky", serie(m[m.familia == "Whisky"]), C[0], 2, None)]
NOMBRE_MES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
f, indices = go.Figure(), {}
for nombre, s_, color, ancho, dash in comparar:
    rec_ = s_[s_.index.year.isin(ANIOS[-4:])]
    ind = (rec_ / rec_.groupby(rec_.index.year).transform("mean")).groupby(rec_.index.month).mean() * 100
    indices[nombre] = ind
    f.add_scatter(x=NOMBRE_MES, y=ind.values, name=nombre, mode="lines+markers", line=dict(color=color, width=ancho, dash=dash), marker=dict(size=5),
                  hovertemplate="%{y:.0f}")
figs["estacional"] = base(f, 400, f"Venta del mes contra el promedio del año (=100), promedio {ANIOS[-4]}–{ANIO_FIN}", ",.0f")
figs["estacional"].update_layout(hovermode="x unified")
ib = indices["Ron Bacardi"]
texto_estac = (f"El ron Bacardi tiene su mes más alto en {NOMBRE_MES[ib.idxmax() - 1].lower()} ({ib.max():.0f}) y el más bajo en {NOMBRE_MES[ib.idxmin() - 1].lower()} ({ib.min():.0f}). "
    f"Para todo el mercado son {NOMBRE_MES[indices['Todo el mercado'].idxmax() - 1].lower()} ({indices['Todo el mercado'].max():.0f}) y "
    f"{NOMBRE_MES[indices['Todo el mercado'].idxmin() - 1].lower()} ({indices['Todo el mercado'].min():.0f}). "
    f"Ojo: son pedidos de las tiendas al estado (sell-in), así que un mes con cinco semanas de reparto pesa más que uno con cuatro.")

# ---------- HTML ----------
def fig_html(k, primera=False):
    titulo = (figs[k].layout.meta or {}).get("titulo")
    encabezado = f'<h3 class="ft">{html.escape(titulo)}</h3>' if titulo else ""
    return encabezado + figs[k].to_html(full_html=False, include_plotlyjs=True if primera else False, config={"displaylogo": False, "responsive": True})


def ficha(etiqueta, valor, sub=""):
    return f'<div class="tile"><div class="lbl">{etiqueta}</div><div class="val">{valor}</div><div class="sub">{sub}</div></div>'


proy = serie(m[es_ron_bacardi]); proy_l = serie(m[es_ron_bacardi], "litros")
a_usd, a_l = anual(proy), anual(proy_l)
ult12, prev12 = proy.iloc[-12:].sum(), proy.iloc[-24:-12].sum()
fichas = "".join([
    ficha("Periodo", f"{MESES[0]:%Y-%m} → {ULTIMO_MES:%Y-%m}", f"{len(MESES)} meses; años completos {ANIO_INI}–{ANIO_FIN}"),
    ficha(f"Mercado {ANIO_FIN}", dinero(mercado_fin), f"{litros_txt(m[m.anio == ANIO_FIN].litros.sum())} · {m.marca.nunique():,} marcas"),
    ficha(f"Ron Bacardi {ANIO_FIN}", dinero(a_usd[ANIO_FIN]), f"{litros_txt(a_l[ANIO_FIN])} · {pct(a_usd[ANIO_FIN] / a_usd[ANIO_BASE] - 1)} USD vs {ANIO_BASE}"),
    ficha("Ron Bacardi, últimos 12 meses", dinero(ult12), f"{pct(ult12 / prev12 - 1)} contra los 12 anteriores"),
    ficha("Tiendas que compran ron", f"{t[t.anio == ANIO_FIN].tienda.nunique():,}", f"{int((bt[ANIO_FIN] > 0).sum()):,} compran Bacardi · {t.condado.nunique()} condados"),
    ficha("Cortes disponibles", f"{m.familia.nunique()} · {m.canal.nunique()} · {m.formato.nunique()}", "familias · canales · formatos"),
])

EXPLORADOR_JS = r"""
const D = __CUBO__;
const $ = id => document.getElementById(id);
const COLORES = ["#2a78d6","#eb6834","#1baf7a","#eda100","#e87ba4","#008300","#4a3aa7","#e34948","#00a3b4","#9b9a95"];
const fmtUSD = v => Math.abs(v) >= 1e9 ? "$" + (v/1e9).toFixed(2) + " mil M" : Math.abs(v) >= 1e6 ? "$" + (v/1e6).toFixed(1) + "M" : "$" + Math.round(v/1e3).toLocaleString("es-MX") + " mil";
const fmtL = v => Math.abs(v) >= 1e6 ? (v/1e6).toFixed(2) + "M L" : Math.round(v/1e3).toLocaleString("es-MX") + " mil L";
const fmtP = v => isFinite(v) ? (v >= 0 ? "+" : "") + (100*v).toFixed(0) + "%" : "s/d";
function llenar(sel, grupos) {
  sel.innerHTML = "";
  grupos.forEach(([grupo, items]) => {
    const padre = grupo ? sel.appendChild(Object.assign(document.createElement("optgroup"), {label: grupo})) : sel;
    items.forEach(([v, txt]) => padre.appendChild(Object.assign(document.createElement("option"), {value: v, textContent: txt})));
  });
}
function porGrupo() {
  const g = new Map();
  D.ents.forEach(e => { if (!g.has(e.grupo)) g.set(e.grupo, []); g.get(e.grupo).push([e.id, e.nombre]); });
  return [...g.entries()];
}
// de un par [dólares, litros] mensual saca la serie pedida según medida y vista
function calcular(par, medida, vista) {
  const [u, l] = par, n = u.length;
  const val = (su, sl) => medida === "usd" ? su : medida === "litros" ? sl : (sl > 0 ? su / sl : null);
  if (vista === "mensual") return {x: D.meses, y: u.map((_, i) => val(u[i], l[i]))};
  if (vista === "movil") {
    const y = [];
    for (let i = 0; i < n; i++) {
      if (i < 11) { y.push(null); continue; }
      let su = 0, sl = 0; for (let j = i - 11; j <= i; j++) { su += u[j]; sl += l[j]; }
      y.push(val(su, sl));
    }
    return {x: D.meses, y};
  }
  const y = D.anios.map(a => { let su = 0, sl = 0; D.meses.forEach((m, i) => { if (+m.slice(0, 4) === a) { su += u[i]; sl += l[i]; } }); return val(su, sl); });
  return {x: D.anios, y};
}
function anualDe(par, anio) { let su = 0, sl = 0; D.meses.forEach((m, i) => { if (+m.slice(0, 4) === anio) { su += par[0][i]; sl += par[1][i]; } }); return [su, sl]; }
function dibujar() {
  const id = $("x-serie").value, otra = $("x-comparar").value, des = $("x-desglose").value, medida = $("x-medida").value, vista = $("x-vista").value, indice = $("x-indice").checked;
  const ent = D.series[id], nombre = D.ents.find(e => e.id === id).nombre;
  let lineas = [];
  if (des && ent.des[des]) Object.entries(ent.des[des]).forEach(([k, par]) => lineas.push([k, par]));
  else { lineas.push([nombre, ent.total]); if (otra) lineas.push([D.ents.find(e => e.id === otra).nombre, D.series[otra].total]); }
  $("x-comparar").disabled = !!des;
  const trazas = lineas.map(([k, par], i) => {
    const s = calcular(par, medida, vista);
    let y = s.y;
    if (indice) { const b = y.find(v => v !== null && v > 0); y = y.map(v => v === null || !b ? null : 100 * v / b); }
    return {x: s.x, y, name: k, type: "scatter", mode: vista === "anual" ? "lines+markers" : "lines",
            line: {color: k === "Resto" ? "#9b9a95" : COLORES[i % COLORES.length], width: 2.2},
            hovertemplate: indice ? "%{y:.0f}" : medida === "usd" ? "%{y:$,.3s}" : medida === "litros" ? "%{y:,.3s} L" : "%{y:$,.2f}/L"};
  });
  const titulos = {usd: "Dólares", litros: "Litros", precio: "Precio por litro (USD/L)"};
  const vistas = {mensual: "por mes", movil: "suma de los últimos 12 meses", anual: "por año completo"};
  $("x-titulo").textContent = (des ? nombre + ", por " + des.toLowerCase() : lineas.map(l => l[0]).join(" contra ")) + " · " + titulos[medida] +
    (medida === "precio" && vista === "movil" ? ", promedio de los últimos 12 meses" : ", " + vistas[vista]) + (indice ? " · índice (primer dato = 100)" : "");
  Plotly.react("x-grafica", trazas, {height: 430, margin: {l: 8, r: 8, t: 12, b: 8}, paper_bgcolor: "#fcfcfb", plot_bgcolor: "#fcfcfb",
    font: {family: "Inter, system-ui, sans-serif", size: 12, color: "#52514e"}, hovermode: "x unified", hoverlabel: {bgcolor: "white"},
    legend: {orientation: "h", y: 1.02, yanchor: "bottom", x: 0}, xaxis: {showgrid: false, linecolor: "#e6e5e1", automargin: true, dtick: vista === "anual" ? 2 : undefined},
    yaxis: {gridcolor: "#e6e5e1", zeroline: false, automargin: true, rangemode: indice || medida === "precio" ? "normal" : "tozero",
            tickformat: indice ? ",.0f" : medida === "usd" ? "$,.2s" : medida === "litros" ? ",.2s" : "$,.2f"}}, {displaylogo: false, responsive: true});
  // resumen en texto de la serie principal
  const fin = D.anios[D.anios.length - 1], ini = D.anios[0];
  const [uf, lf] = anualDe(ent.total, fin), [ub, lb] = anualDe(ent.total, D.base), [ui, li] = anualDe(ent.total, ini);
  const cambio = (a, b) => b > 0 ? fmtP(a / b - 1) : "s/d";
  $("x-resumen").innerHTML = "<b>" + nombre + "</b> en " + fin + ": " + fmtUSD(uf) + ", " + fmtL(lf) + ", $" + (lf > 0 ? (uf / lf).toFixed(2) : "s/d") + " por litro. " +
    "Contra " + D.base + ": dólares " + cambio(uf, ub) + ", litros " + cambio(lf, lb) + ", precio por litro " + (lb > 0 && lf > 0 ? fmtP((uf / lf) / (ub / lb) - 1) : "s/d") + ". " +
    "Contra " + ini + ": dólares " + cambio(uf, ui) + ", litros " + cambio(lf, li) + ".";
}
function alCambiarSerie() {
  const ent = D.series[$("x-serie").value];
  llenar($("x-desglose"), [["", [["", "Sin desglose"]].concat(Object.keys(ent.des).map(k => [k, "Por " + k.toLowerCase()]))]]);
  dibujar();
}
window.addEventListener("load", () => {
  llenar($("x-serie"), porGrupo());
  llenar($("x-comparar"), [["", [["", "— nada —"]]]].concat(porGrupo()));
  $("x-serie").value = "proyecto";
  ["x-comparar", "x-desglose", "x-medida", "x-vista", "x-indice"].forEach(i => $(i).addEventListener("change", dibujar));
  $("x-serie").addEventListener("change", alCambiarSerie);
  alCambiarSerie();
  // tablas ordenables: clic en el encabezado
  document.querySelectorAll("table.orden th").forEach((th, col) => th.addEventListener("click", () => {
    const tabla = th.closest("table"), idx = [...th.parentNode.children].indexOf(th), cuerpo = tabla.tBodies[0];
    const asc = th.dataset.asc !== "1"; tabla.querySelectorAll("th").forEach(x => delete x.dataset.asc); th.dataset.asc = asc ? "1" : "0";
    const valor = tr => { const td = tr.children[idx]; return td.dataset.v !== undefined ? +td.dataset.v : td.textContent.trim(); };
    [...cuerpo.rows].sort((a, b) => { const x = valor(a), y = valor(b); return (typeof x === "number" ? x - y : String(x).localeCompare(String(y), "es")) * (asc ? 1 : -1); })
      .forEach(tr => cuerpo.appendChild(tr));
  }));
  document.querySelectorAll(".js-plotly-plot").forEach(el => new ResizeObserver(() => Plotly.Plots.resize(el)).observe(el.closest(".card")));
});
""".replace("__CUBO__", json.dumps(CUBO, ensure_ascii=False, separators=(",", ":")))

pagina = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Iowa Liquor Sales — exploración de los datos</title>
<style>
:root{{--bg:#f3f2ef;--surf:{SURF};--txt:{TXT};--txt2:{TXT2};--grid:{GRID};--acc:#2a78d6}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--txt);font:15px/1.5 Inter,system-ui,-apple-system,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:20px 18px 60px}} h1{{font-size:26px;margin:6px 0 4px}} h2{{font-size:19px;margin:34px 0 8px}}
.lead{{color:var(--txt2);margin:0 0 12px;max-width:900px}}
nav{{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;display:flex;gap:8px;flex-wrap:wrap}}
nav a{{font-size:13px;color:var(--txt2);text-decoration:none;padding:4px 10px;border:1px solid var(--grid);border-radius:999px;background:var(--surf)}}
nav a:hover{{color:var(--acc);border-color:var(--acc)}}
section{{scroll-margin-top:56px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:12px 0}}
.tile{{background:var(--surf);border:1px solid var(--grid);border-radius:10px;padding:12px 14px}}
.lbl{{font-size:12px;color:var(--txt2)}} .val{{font-size:22px;font-weight:650;margin:2px 0}} .sub{{font-size:12px;color:var(--txt2)}}
.card{{background:var(--surf);border:1px solid var(--grid);border-radius:10px;padding:10px 12px;margin:10px 0;min-width:0}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:10px}} .grid2 .card{{margin:0}}
.ft{{font-size:14px;font-weight:600;margin:2px 0 4px}}
.note{{font-size:13px;color:var(--txt2);margin:6px 0 0}} .callout{{border-left:3px solid var(--acc);padding:8px 12px;background:var(--surf);border-radius:0 8px 8px 0;margin:10px 0}}
.tw{{overflow-x:auto;max-height:560px;overflow-y:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:middle}}
th{{color:var(--txt2);font-weight:600;position:sticky;top:0;background:var(--surf);z-index:1}} table.orden th{{cursor:pointer;user-select:none}}
table.orden th[data-asc="1"]::after{{content:" ▲"}} table.orden th[data-asc="0"]::after{{content:" ▼"}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} tr.foco td{{background:#fff6d6;font-weight:600}}
td.barra{{position:relative;min-width:110px}} td.barra span{{position:absolute;left:0;top:4px;bottom:4px;border-radius:3px;opacity:.55}} td.barra b{{position:relative;font-weight:500}}
.controles{{display:flex;flex-wrap:wrap;gap:10px 14px;align-items:end;margin:4px 0 10px}}
.controles label{{display:flex;flex-direction:column;font-size:12px;color:var(--txt2);gap:3px}}
.controles select{{font:inherit;font-size:14px;padding:5px 8px;border:1px solid var(--grid);border-radius:7px;background:white;color:var(--txt);max-width:290px}}
.controles .casilla{{flex-direction:row;align-items:center;gap:6px;font-size:13px;padding-bottom:6px}}
code{{font-size:12px}} ul{{margin:6px 0;padding-left:20px}} a{{color:var(--acc)}}
</style></head><body><main>
<h1>Iowa Liquor Sales — exploración de los datos</h1>
<p class="lead">Para ver los datos antes de decidir qué pregunta contestar. Sale solo de las tablas de <code>data/</code>
(venta mensual por marca, formato y canal; y por tienda para el ron). Los otros reportes cuentan la historia ya armada:
<a href="eda_iowa.html">EDA general</a>, <a href="historia_bacardi.html">historia del ron Bacardi</a> y <a href="vias_litros.html">vías en litros</a>.
Todo es venta del estado a las tiendas (sell-in), en dólares corrientes. {ULTIMO_MES.year} llega a {NOMBRE_MES[ULTIMO_MES.month - 1].lower()}, así que las comparaciones por año usan {ANIO_INI}–{ANIO_FIN}.</p>
<nav><a href="#explorador">Explorador</a><a href="#ron">Dentro del ron</a><a href="#marcas">Marcas</a><a href="#pronosticable">¿Qué se deja pronosticar?</a><a href="#mapa">Bacardi dentro del ron</a><a href="#tiendas">Tiendas</a><a href="#condados">Condados</a><a href="#estacionalidad">Estacionalidad</a><a href="#alcance">Qué aguantan los datos</a></nav>
<div class="tiles">{fichas}</div>

<section id="explorador"><h2>Explorador de series</h2>
<p class="note">Escoge una serie, cómo partirla y en qué medirla. «Comparar con» encima otra serie (prende el índice para compararlas aunque sean de tamaños distintos).</p>
<div class="card">
<div class="controles">
<label>Serie<select id="x-serie"></select></label>
<label>Comparar con<select id="x-comparar"></select></label>
<label>Desglose<select id="x-desglose"></select></label>
<label>Medida<select id="x-medida"><option value="usd">Dólares</option><option value="litros">Litros</option><option value="precio">Precio por litro</option></select></label>
<label>Vista<select id="x-vista"><option value="movil">Últimos 12 meses</option><option value="mensual">Mensual</option><option value="anual">Anual</option></select></label>
<label class="casilla"><input type="checkbox" id="x-indice">Índice (primer dato = 100)</label>
</div>
<h3 class="ft" id="x-titulo"></h3>
<div id="x-grafica"></div>
<p class="note" id="x-resumen"></p>
</div>
<p class="note">«Últimos 12 meses» suma el mes y los 11 anteriores: quita la estacionalidad y en cada diciembre coincide con el total del año.
En los desgloses se muestran los más grandes de {ANIO_FIN} y el resto junto. Las marcas salen del nombre del producto (regla de <code>05_exportar_dataset.py</code>), así que una marca puede abarcar varias familias.</p></section>

<section id="ron"><h2>Dentro del ron</h2>
<div class="callout">{texto_ron}</div>
<div class="card">{fig_html("ron_usd", primera=True)}</div>
<div class="card">{fig_html("ron_litros")}</div>
<div class="grid2"><div class="card">{fig_html("ron_share")}</div><div class="card">{fig_html("ron_share_l")}</div></div>
<div class="card">{fig_html("ron_indice")}</div>
<h3 class="ft" style="margin-top:22px;font-size:16px">Por línea de ron: cada marca y cada línea</h3>
<div class="callout">{texto_lineas}</div>
<div class="grid2"><div class="card">{fig_html("ron_lineas")}</div><div class="card">{fig_html("bac_lineas")}</div>
{"".join(f'<div class="card">{fig_html(f"lineas_{x}")}</div>' for x in OTRAS_RON)}</div>
<div class="callout">{texto_cascada}</div>
<div class="grid2"><div class="card">{fig_html("cascada_ini")}</div><div class="card">{fig_html("cascada_base")}</div></div>
<div class="card"><h3 class="ft">Cada línea de ron, {ANIO_INI} → {ANIO_FIN} (litros)</h3><div class="tw"><table>
<thead><tr><th>Línea</th><th class="num">Litros {ANIO_INI}</th><th class="num">Litros {ANIO_FIN}</th><th class="num">Cambio de la línea</th><th class="num">Cambio sin Bacardi</th>
<th class="num">Cambio de Bacardi</th><th class="num">Bacardi % de la línea, {ANIO_INI}</th><th class="num">Bacardi % de la línea, {ANIO_FIN}</th></tr></thead><tbody>{filas_lineas}</tbody></table></div></div>
<p class="note">Cómo se parte: «cayó todo el ron» es lo que Bacardi habría perdido si se moviera igual que el ron en conjunto; «sus líneas cayeron más» es lo que añade
estar cargado al blanco y al oro; lo que queda es ganar o perder participación dentro de cada línea.</p>
<p class="note" style="margin:14px 0 6px">Al revés: dentro de cada línea, quién vende los litros (las 5 marcas más grandes de {ANIO_FIN} y el resto).</p>
<div class="grid2">{"".join(f'<div class="card">{fig_html(f"linea_{x}")}</div>' for x in LINEAS)}</div>
<p class="note">Marcas: las {N_RON} de ron más grandes de {ANIO_FIN}; el resto va junto. Líneas de ron según <code>segmento_ron</code> de la tabla (especiado, blanco, saborizado, oro / añejo).</p></section>

<section id="marcas"><h2>Marcas: quién es grande, quién crece</h2>
<div class="callout">{texto_marcas}</div>
<div class="card">{fig_html("burbujas")}</div>
<p class="note">Cada burbuja es una marca; el tamaño es su venta. Los cambios de más de +{TOPE:.0%} se dibujan en el tope (el dato real sale al pasar el cursor).</p>
<div class="card"><h3 class="ft">Las {TOP_TABLA} marcas más grandes de {ANIO_FIN} (clic en un encabezado para ordenar)</h3><div class="tw"><table class="orden">
<thead><tr><th class="num">#</th><th>Marca</th><th>Familia principal</th><th class="num">Venta {ANIO_FIN}</th><th class="num">% del mercado</th><th class="num">Litros</th><th class="num">USD/L</th>
<th class="num">USD vs {ANIO_BASE}</th><th class="num">Litros vs {ANIO_BASE}</th><th class="num">USD vs {ANIO_INI}</th></tr></thead><tbody>{filas_marca}</tbody></table></div></div></section>

<section id="pronosticable"><h2>¿Qué series se dejan pronosticar?</h2>
<div class="callout">{texto_cand}</div>
<div class="card"><h3 class="ft">Series candidatas: tamaño, tendencia, estacionalidad y qué tan bien las adivina repetir el año anterior</h3><div class="tw"><table class="orden">
<thead><tr><th>Nivel</th><th>Serie</th><th class="num">Venta {ANIO_FIN}</th><th class="num">USD vs {ANIO_BASE}</th><th class="num">Estacionalidad</th>
<th class="num">Error mensual ingenuo</th><th class="num">Error anual ingenuo</th><th class="num">Meses en cero</th></tr></thead><tbody>{filas_cand}</tbody></table></div></div>
<p class="note"><b>Cómo leerla.</b> Estacionalidad = mes más alto entre mes más bajo (promedio {ANIOS[-4]}–{ANIO_FIN}). Error mensual ingenuo = pronosticar cada mes con el mismo mes del año anterior
y medir |real − pronóstico| / venta del año, promedio de {ANIOS_PRUEBA[0]}–{ANIOS_PRUEBA[-1]} (siempre hacia adelante en el tiempo). Error anual ingenuo = lo mismo con el total del año.
Es la vara mínima: un modelo que no le gane a esto no aporta. En la fila de tienda, la venta es la mediana anual por tienda y los errores son la mediana entre tiendas.</p></section>

<section id="mapa"><h2>Bacardi dentro del ron: canal × formato</h2>
<div class="callout">{texto_mapa}</div>
<div class="grid2"><div class="card">{fig_html("mapa_share")}</div><div class="card">{fig_html("mapa_cambio")}</div></div>
<p class="note">Se mide en litros (botellas × ml), no en botellas: las minis antes de 2020 se registraban como paquetes y sus botellas no son comparables, pero sus litros sí.</p></section>

<section id="tiendas"><h2>Tiendas que compran ron Bacardi</h2>
<div class="callout">{texto_puente}</div>
<div class="card">{fig_html("puente")}</div>
<div class="callout">{texto_meses}</div>
<div class="grid2"><div class="card">{fig_html("cuantiles")}</div><div class="card">{fig_html("meses")}</div></div></section>

<section id="condados"><h2>Condados</h2>
<div class="callout">{texto_cond}</div>
<div class="card">{fig_html("condados")}</div>
<div class="card"><h3 class="ft">Los 15 condados con más venta de ron, {ANIO_FIN}</h3><div class="tw"><table class="orden">
<thead><tr><th>Condado</th><th class="num">Ron (USD)</th><th class="num">Ron Bacardi (USD)</th><th class="num">Bacardi % del ron</th><th class="num">Cambio vs {ANIO_BASE}</th>
<th class="num">Bacardi USD vs {ANIO_BASE}</th><th class="num">Tiendas con Bacardi</th></tr></thead><tbody>{filas_cond}</tbody></table></div></div>
<p class="note">No hay población por condado en el repo, así que no se puede sacar venta por habitante sin traer otra fuente.</p></section>

<section id="estacionalidad"><h2>Estacionalidad comparada</h2>
<div class="callout">{texto_estac}</div>
<div class="card">{fig_html("estacional")}</div></section>

<section id="alcance"><h2>Qué preguntas aguantan estos datos</h2>
<div class="card"><ul>
<li><b>Sí se puede:</b> cualquier serie mensual {MESES[0].year}–{ULTIMO_MES.year} por familia, marca, formato y canal (dólares, litros, precio por litro); y para el ron,
por tienda y condado con las marcas Captain Morgan, Bacardi, Malibu, Admiral Nelson y el resto.</li>
<li><b>Con el dato completo</b> (línea de factura, fuera del repo) se puede bajar a producto, proveedor y tienda para todas las familias, no solo ron.</li>
<li><b>No se puede:</b> venta al consumidor (es sell-in: lo que la tienda le pide al estado), bares y restaurantes, cerveza y vino, promociones, precio en anaquel, inventario, ni nada fuera de Iowa.</li>
<li><b>Cuidados:</b> los nombres de categoría y de proveedor cambiaron en 2016; las botellas mini solo son comparables desde 2020 (los litros sí);
{ULTIMO_MES.year} está incompleto; los dólares son corrientes (para quitar inflación está <code>data/cpi_fred.csv</code>).</li>
</ul></div>
<p class="note">Generado por <code>src/06_eda_exploracion.py</code> a partir de <code>data/iowa_mensual_marca.parquet</code> y <code>data/iowa_mensual_tienda_ron.parquet</code>.</p></section>
</main>
<script>{EXPLORADOR_JS}</script>
</body></html>"""
SALIDA.write_text(pagina, encoding="utf-8")
print(f"OK -> {SALIDA} ({SALIDA.stat().st_size / 1e6:.1f} MB)")
