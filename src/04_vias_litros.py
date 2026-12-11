"""Vías de negocio vistas en litros absolutos -> reports/vias_litros.html

Uso: python3 src/04_vias_litros.py
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROY = Path(__file__).resolve().parents[1]
PQ = Path.home() / "Datos" / "iowa_liquor_sales" / "parquet"
OUT = PROY / "reports" / "vias_litros.html"

AZUL, NARANJA, AQUA, VIOLETA = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
AMARILLO, MAGENTA = "#eda100", "#e87ba4"
GRIS_OSC, GRIS, GRIS_CLARO = "#52514e", "#9b9a95", "#c9c8c2"
TXT, TXT2, GRID, SURF, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb", "#f3f2ef"
A0, A1 = 2012, 2025
ANIOS = list(range(A0, A1 + 1))

con = duckdb.connect()
con.execute(f"""
CREATE VIEW v AS SELECT *, year(ordered_on) anio, upper(store_name) sn,
  regexp_replace(upper(im_desc), '[^A-Z0-9 &]', '', 'g') d,
  CASE
    WHEN category_name ILIKE '%COCKTAIL%' OR category_name ILIKE '%RTD%' THEN 'RTD / cocteles'
    WHEN category_name ILIKE '%RUM%' THEN 'Ron'
    WHEN category_name ILIKE '%TEQUILA%' OR category_name ILIKE '%MEZCAL%' THEN 'Tequila/Mezcal'
    WHEN category_name ILIKE '%VODKA%' THEN 'Vodka'
    WHEN regexp_matches(upper(category_name), 'WHISK|BOURBON|SCOTCH|RYE|TENNESSEE') THEN 'Whisky'
    WHEN regexp_matches(upper(category_name), '\\bGINS?\\b') THEN 'Gin'
    WHEN regexp_matches(upper(category_name), 'BRAND|COGNAC|ARMAGNAC') THEN 'Brandy/Cognac'
    WHEN regexp_matches(upper(category_name), 'SCHNAPP|LIQUEUR|CORDIAL|CREME|AMARETTO|TRIPLE SEC|ANISETTE') THEN 'Licores'
    ELSE 'Otros' END AS fam,
  CASE WHEN bottle_volume_ml <= 100 OR upper(im_desc) LIKE '%MINI%' THEN 'Mini (≤100 ml)' WHEN bottle_volume_ml <= 375 THEN '200–375 ml'
       WHEN bottle_volume_ml <= 750 THEN '750 ml' WHEN bottle_volume_ml <= 1000 THEN '1 L' ELSE '1.75 L o más' END AS formato
FROM read_parquet('{PQ}/iowa_*.parquet') WHERE ordered_on IS NOT NULL AND litros_calc IS NOT NULL
""")
con.execute("""
CREATE VIEW vc AS SELECT *, CASE
  WHEN sn LIKE '%COSTCO%' OR sn LIKE '%SAM''S CLUB%' OR sn LIKE '%SAMS CLUB%' THEN 'Club de precios'
  WHEN regexp_matches(sn, 'WALGREEN|CVS|DRUG|OSCO') THEN 'Farmacia'
  WHEN regexp_matches(sn, 'CASEY|KUM & GO|QUIK|KWIK|MAVERIK|YESWAY|BUCKY|CIRCLE K|SPEEDWAY|PILOT|LOVE''S|SINCLAIR|SHELL|\\bBP\\b|PHILLIPS 66|CONVENIENCE|SMOKIN|DOLLAR|GAS|FUEL|PETRO|EXPRESS|XPRESS|\\bSTOP\\b|C-STORE|7-ELEVEN|MART\\b|PANTRY') AND sn NOT LIKE '%WAL%MART%' THEN 'Conveniencia / gasolinera'
  WHEN regexp_matches(sn, 'LIQUOR|WINE|SPIRIT|BOTTLE|BEER|CELLAR|TOBACCO|SMOKE|VAPE|CIGAR|BREW|DISTILL|BEVERAGE|CENTRAL CITY|ANOTHER ROUND') THEN 'Licorería'
  WHEN regexp_matches(sn, 'HY-VEE|HYVEE|FAREWAY|WAL-?MART|TARGET|ALDI|CUB FOODS|FOOD|GROCER|MARKET|SUPER|PRICE CHOPPER|SAVE|MEAT') THEN 'Supermercado'
  ELSE 'Otro' END AS canal FROM v
""")
q = lambda s: con.execute(s).df()
BAC, CM, MAL = "d LIKE 'BACARDI%'", "d LIKE 'CAPTAIN MORGAN%'", "d LIKE 'MALIBU%'"

# A. familias
fam = q(f"SELECT anio, fam, sum(litros_calc) l FROM v WHERE anio BETWEEN {A0} AND {A1} GROUP BY 1,2").pivot(index="anio", columns="fam", values="l")

# B. marcas de ron
ron = q(f"""SELECT anio, CASE WHEN {BAC} THEN 'Bacardi' WHEN {CM} THEN 'Captain Morgan' WHEN {MAL} THEN 'Malibu'
  WHEN d LIKE 'ADMIRAL NELSON%' THEN 'Admiral Nelson' ELSE 'Resto' END m, sum(litros_calc) l, sum(sales_dollars) usd
  FROM v WHERE fam='Ron' AND anio BETWEEN {A0} AND {A1} GROUP BY 1,2""")
ron_l = ron.pivot(index="anio", columns="m", values="l")

# C. segmentos del ron
seg = q(f"""SELECT anio, CASE
    WHEN category_name ILIKE '%SPICED%' OR d LIKE '%SPICED%' OR d LIKE '%OAKHEART%' THEN 'Especiado'
    WHEN category_name ILIKE '%FLAVORED%' OR regexp_matches(d, 'COCONUT|LIMON|LIME|MANGO|PINEAPPLE|CHERRY|BERRY|RAZZ|PEACH|BANANA|GRAPE|ORANGE|TANGERINE|COCO\\b| O$') THEN 'Saborizado'
    WHEN regexp_matches(d, 'GOLD|ORO|DARK|BLACK|ANEJO|AGED|RESERVA|\\b8\\b|\\b12\\b|ESTATE|GRAN') OR category_name ILIKE '%AGED%' OR category_name ILIKE '%GOLD%' THEN 'Oro / añejo'
    ELSE 'Blanco' END s, {BAC} es_bac, sum(litros_calc) l
  FROM v WHERE fam='Ron' AND anio BETWEEN {A0} AND {A1} GROUP BY 1,2,3""")
SEG = ["Especiado", "Saborizado", "Blanco", "Oro / añejo"]
seg_t = seg.groupby(["anio", "s"]).l.sum().unstack().reindex(columns=SEG)
seg_b = seg[seg.es_bac].groupby(["anio", "s"]).l.sum().unstack().reindex(columns=SEG).fillna(0)

spiced = q(f"""SELECT anio, sum(litros_calc) FILTER (WHERE d LIKE 'BACARDI SPICED%' OR d LIKE 'BACARDI OAKHEART%') bac_esp,
  sum(litros_calc) FILTER (WHERE {CM}) cm, count(DISTINCT store_no) FILTER (WHERE d LIKE 'BACARDI SPICED%' OR d LIKE 'BACARDI OAKHEART%') t_bac,
  count(DISTINCT store_no) FILTER (WHERE {CM}) t_cm FROM v WHERE fam='Ron' AND anio BETWEEN {A0} AND {A1} GROUP BY 1 ORDER BY 1""").set_index("anio")

# E. formatos
FMT = ["Mini (≤100 ml)", "200–375 ml", "750 ml", "1 L", "1.75 L o más"]
fmt_m = q(f"SELECT anio, formato, sum(litros_calc) l, sum(sales_bottles) b FROM v WHERE anio BETWEEN {A0} AND {A1} GROUP BY 1,2")
fmt_ml = fmt_m.pivot(index="anio", columns="formato", values="l").reindex(columns=FMT)
fmt_mb = fmt_m.pivot(index="anio", columns="formato", values="b").reindex(columns=FMT)
fmt_b = q(f"SELECT anio, formato, sum(litros_calc) l, sum(sales_bottles) b FROM v WHERE fam='Ron' AND {BAC} AND anio BETWEEN {A0} AND {A1} GROUP BY 1,2")
fmt_bl = fmt_b.pivot(index="anio", columns="formato", values="l").reindex(columns=FMT).fillna(0)
mini_sh = q(f"""SELECT CASE WHEN fam='Ron' AND {BAC} THEN 'Ron Bacardi' WHEN fam='Ron' AND {CM} THEN 'Captain Morgan'
  WHEN fam='Ron' AND {MAL} THEN 'Malibu' WHEN fam='Ron' THEN 'Resto del ron' ELSE 'Resto del mercado' END g,
  sum(sales_bottles) FILTER (WHERE formato='Mini (≤100 ml)') / sum(sales_bottles) sh FROM v WHERE anio={A1} GROUP BY 1""").set_index("g").sh
top_minis = q(f"""SELECT split_part(d,' ',1) || ' ' || split_part(d,' ',2) k, sum(sales_bottles) b FROM v
  WHERE formato='Mini (≤100 ml)' AND anio={A1} GROUP BY 1 ORDER BY 2 DESC LIMIT 6""")

# F. RTD
rtd = q(f"""SELECT anio, CASE
    WHEN regexp_matches(d, 'MARGARITA|TEQUILA|CUERVO|1800|CHICHIS|PALOMA|PATRON|JULIO|SAUZA') THEN 'Base tequila (margaritas)'
    WHEN regexp_matches(d, 'BACARDI|CAPTAIN|RUM|MOJITO|PINA|DAIQUIRI|BAHAMA|ZOMBIE|HURRICANE|MAI TAI|MALIBU|CUBA') THEN 'Base ron'
    WHEN regexp_matches(d, 'VODKA|MULE|COSMO|SMIRNOFF|KETEL|TITOS|SCREWDRIVER|LEMONADE') THEN 'Base vodka'
    WHEN regexp_matches(d, 'WHISK|BOURBON|OLD FASHIONED|MANHATTAN|BULLEIT|JACK|CROWN|FIREBALL') THEN 'Base whisky'
    ELSE 'Otros (BuzzBallz, mixtos…)' END b, {BAC} es_bac, sum(litros_calc) l
  FROM v WHERE fam='RTD / cocteles' AND anio BETWEEN {A0} AND {A1} GROUP BY 1,2,3""")
RTD = ["Base tequila (margaritas)", "Base ron", "Base vodka", "Base whisky", "Otros (BuzzBallz, mixtos…)"]
rtd_t = rtd.groupby(["anio", "b"]).l.sum().unstack().reindex(columns=RTD).fillna(0)
rtd_bac = rtd[rtd.es_bac].groupby("anio").l.sum().reindex(ANIOS, fill_value=0)

# G. canal
CAN = ["Supermercado", "Licorería", "Conveniencia / gasolinera", "Club de precios", "Farmacia", "Otro"]
can = q(f"""SELECT anio, canal, sum(litros_calc) l, sum(litros_calc) FILTER (WHERE fam='Ron') l_ron,
  sum(litros_calc) FILTER (WHERE fam='Ron' AND {BAC}) l_bac, sum(litros_calc) FILTER (WHERE fam='Tequila/Mezcal') l_teq
  FROM vc WHERE anio BETWEEN {A0} AND {A1} GROUP BY 1,2""")
can_l = can.pivot(index="anio", columns="canal", values="l").reindex(columns=CAN)
can_bac = can.pivot(index="anio", columns="canal", values="l_bac").reindex(columns=CAN).fillna(0)
can_ron = can.pivot(index="anio", columns="canal", values="l_ron").reindex(columns=CAN).fillna(0)

# ---------- helpers ----------
def lay(f, h=380, yfmt=",.0f", hover="x unified", legend=True):
    f.update_layout(height=h, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor=SURF, plot_bgcolor=SURF,
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=TXT2), hovermode=hover, showlegend=legend,
        hoverlabel=dict(bgcolor="white", font_color=TXT, bordercolor=GRID),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TXT2), bgcolor="rgba(0,0,0,0)"))
    f.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, fixedrange=True)
    f.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=yfmt, fixedrange=True)
    return f

def pandemia(f):
    f.add_vrect(x0=2019.6, x1=2021.4, fillcolor="#efeee9", line_width=0, layer="below",
                annotation_text="pandemia", annotation_position="top left", annotation_font=dict(size=10, color=TXT2))

def lineas(series, unidad="miles de L", div=1e3, h=400):
    """series: lista (nombre, pd.Series, color, ancho). Etiquetas directas sin encimarse."""
    f = go.Figure(); pandemia(f)
    ends = []
    for n, s, c, w in series:
        s = s.reindex(ANIOS) / div
        f.add_scatter(x=ANIOS, y=s, name=n, mode="lines+markers" if w >= 3 else "lines", line=dict(color=c, width=w),
                      marker=dict(size=8, line=dict(color=SURF, width=2)), hovertemplate=f"{n}: %{{y:,.0f}} {unidad}<extra></extra>")
        ends.append([float(s.iloc[-1]), n, c])
    allv = np.concatenate([np.asarray(t.y, float) for t in f.data]); gap = (np.nanmax(allv) - np.nanmin(allv)) * .055
    ends.sort(key=lambda e: e[0]); prev = None
    for e in ends:
        y_ = e[0] if prev is None else max(e[0], prev + gap); prev = y_
        f.add_annotation(x=A1, y=y_, text=f" {e[1]}", showarrow=False, xanchor="left", font=dict(size=11, color=TXT if e[2] not in (GRIS, GRIS_CLARO) else TXT2))
    lay(f, h, legend=False); f.update_xaxes(range=[A0 - .3, A1 + 2.8])
    return f

def apiladas(df, colores, unidad="miles de L", div=1e3, h=400, yfmt=",.0f"):
    f = go.Figure()
    for col, c in zip(df.columns, colores):
        f.add_bar(x=df.index, y=df[col] / div, name=col, marker=dict(color=c, line=dict(color=SURF, width=1)),
                  hovertemplate=f"{col}: %{{y:,.1f}} {unidad}<extra></extra>")
    lay(f, h, yfmt); f.update_layout(barmode="stack", bargap=.3)
    return f

figs = {}
figs["fam"] = lineas([("Licores", fam["Licores"], GRIS_CLARO, 1.5), ("Gin", fam["Gin"], GRIS_CLARO, 1.5), ("Brandy/Cognac", fam["Brandy/Cognac"], GRIS_CLARO, 1.5),
    ("RTD / cocteles", fam["RTD / cocteles"], GRIS_CLARO, 1.5), ("Whisky", fam["Whisky"], GRIS, 2), ("Vodka", fam["Vodka"], GRIS, 2),
    ("Tequila/Mezcal", fam["Tequila/Mezcal"], VIOLETA, 3), ("Ron", fam["Ron"], AZUL, 3)], "M L", 1e6, 440)
figs["fam"].update_yaxes(tickformat=",.1f")
figs["ron"] = lineas([("Resto de marcas", ron_l["Resto"], GRIS_CLARO, 1.5), ("Admiral Nelson", ron_l["Admiral Nelson"], GRIS, 2),
    ("Malibu", ron_l["Malibu"], AQUA, 3), ("Captain Morgan", ron_l["Captain Morgan"], NARANJA, 3), ("Bacardi", ron_l["Bacardi"], AZUL, 3)])
figs["seg"] = apiladas(seg_t, [NARANJA, AQUA, AZUL, AMARILLO])
figs["seg_b"] = apiladas(seg_b, [NARANJA, AQUA, AZUL, AMARILLO], h=340)
figs["fmt_m"] = apiladas(fmt_ml, [MAGENTA, AMARILLO, AZUL, AQUA, VIOLETA], "M L", 1e6, yfmt=",.0f")
figs["minis"] = lineas([("Botellas mini", fmt_mb["Mini (≤100 ml)"].where(fmt_mb.index >= 2020), MAGENTA, 3)], "M botellas", 1e6, 300)
figs["minis"].update_xaxes(range=[2019.5, A1 + 1.6])
figs["minis"].update_yaxes(tickformat=",.1f")
figs["fmt_b"] = apiladas(fmt_bl, [MAGENTA, AMARILLO, AZUL, AQUA, VIOLETA], h=340)
figs["rtd"] = apiladas(rtd_t, [VIOLETA, AZUL, AQUA, AMARILLO, GRIS_CLARO])
figs["can"] = apiladas(can_l, [AZUL, VIOLETA, NARANJA, AQUA, AMARILLO, GRIS_CLARO], "M L", 1e6)
bsh = (can_bac / can_ron).loc[[A0, A1]].T
f = go.Figure()
f.add_bar(y=bsh.index, x=bsh[A0], name=str(A0), orientation="h", marker=dict(color=GRIS_CLARO), hovertemplate=f"{A0}: %{{x:.1%}}<extra></extra>")
f.add_bar(y=bsh.index, x=bsh[A1], name=str(A1), orientation="h", marker=dict(color=AZUL), hovertemplate=f"{A1}: %{{x:.1%}}<extra></extra>",
          text=[f"{v:.0%}" for v in bsh[A1]], textposition="outside", textfont=dict(color=TXT2, size=11), cliponaxis=False)
figs["can_sh"] = lay(f, 340, ".0%", hover="closest"); figs["can_sh"].update_layout(barmode="group", bargap=.25)
figs["can_sh"].update_yaxes(autorange="reversed", showgrid=False); figs["can_sh"].update_xaxes(showgrid=True, gridcolor=GRID, tickformat=".0%")

# ---------- números para el texto ----------
k = lambda x: f"{x/1e3:,.0f} mil L"
M = lambda x: f"{x/1e6:,.2f}M L"
ch = lambda a, b: f"{b/a-1:+.0%}"
sp25 = seg_t.loc[A1] / seg_t.loc[A1].sum()
bac_en_seg = (seg_b.loc[A1] / seg_t.loc[A1])
cm_vs_bspice = spiced.loc[A1, "cm"] / max(spiced.loc[A1, "bac_esp"], 1)
mini_b0, mini_b1 = fmt_mb.loc[2020, "Mini (≤100 ml)"], fmt_mb.loc[A1, "Mini (≤100 ml)"]
mini_l0, mini_l1 = fmt_ml.loc[A0, "Mini (≤100 ml)"], fmt_ml.loc[A1, "Mini (≤100 ml)"]
rtd_teq_sh = rtd_t.loc[A1, "Base tequila (margaritas)"] / rtd_t.loc[A1].sum()
rtd_ron_sh = rtd_t.loc[A1, "Base ron"] / rtd_t.loc[A1].sum()
conv_ch = can_l.loc[A1, "Conveniencia / gasolinera"] / can_l.loc[A0, "Conveniencia / gasolinera"] - 1

tabla_seg = "".join(f"<tr><td>{s}</td><td class='num'>{k(seg_t.loc[A0, s])}</td><td class='num'>{k(seg_t.loc[A1, s])}</td>"
    f"<td class='num'>{ch(seg_t.loc[A0, s], seg_t.loc[A1, s])}</td><td class='num'>{sp25[s]:.0%}</td>"
    f"<td class='num'>{k(seg_b.loc[A1, s])}</td><td class='num'><b>{bac_en_seg[s]:.0%}</b></td></tr>" for s in SEG)
tabla_mini = "".join(f"<tr class='{'hl' if g == 'Ron Bacardi' else ''}'><td>{g}</td><td class='num'>{mini_sh.get(g, 0):.1%}</td></tr>"
    for g in ["Resto del mercado", "Resto del ron", "Captain Morgan", "Malibu", "Ron Bacardi"])
minis_txt = ", ".join(f"{r.k.title()} ({r.b/1e6:.1f}M)" for r in top_minis.itertuples())

def chart(key, first=False):
    return figs[key].to_html(full_html=False, include_plotlyjs=True if first else False, config={"displaylogo": False, "displayModeBar": False, "responsive": True})

page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vías en litros</title>
<meta name="claude:search" content="Análisis en litros absolutos de las posibles vías para el ron Bacardi: segmentos del ron, especiado, formatos mini, cocteles listos para tomar y canal de venta. Gráficas de barras y líneas con una tabla resumen por vía.">
<style>
:root{{color-scheme:light;--surf:{SURF};--txt:{TXT};--txt2:{TXT2};--grid:{GRID};--azul:{AZUL};--bg:{BG}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--txt);font:15px/1.6 Inter,system-ui,-apple-system,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:32px 16px 80px}}
.kicker,.cap{{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--azul);font-weight:650;margin:0}} .cap{{margin-top:52px}}
h1{{font-size:30px;line-height:1.15;margin:6px 0 10px;max-width:880px}} .lead{{font-size:17px;color:var(--txt2);max-width:820px}}
h2{{font-size:21px;line-height:1.25;margin:4px 0 6px;max-width:860px}} p{{max-width:820px}} .sub{{font-size:12px;color:var(--txt2);margin:0 0 6px}}
nav{{position:sticky;top:0;z-index:5;background:#f3f2efee;backdrop-filter:blur(6px);padding:10px 0;display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid var(--grid)}}
nav a{{font-size:12px;color:var(--txt2);text-decoration:none;padding:3px 10px;border:1px solid var(--grid);border-radius:99px;background:var(--surf)}} nav a:hover{{color:var(--azul);border-color:var(--azul)}}
.card{{background:var(--surf);border:1px solid var(--grid);border-radius:12px;padding:12px 14px 8px;margin:12px 0}} .card h3{{font-size:14px;margin:0 0 2px}}
.take{{background:var(--surf);border-left:4px solid var(--azul);border-radius:0 10px 10px 0;padding:12px 16px;margin:14px 0;max-width:860px}}
.via{{display:inline-block;font-size:11px;font-weight:700;color:#fff;background:var(--azul);border-radius:4px;padding:1px 7px;margin-right:6px;vertical-align:2px}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:left}}
th{{color:var(--txt2);font-weight:600}} td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}} tr.hl td{{background:#eaf2fc;font-weight:600}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}} .grid2 .card{{margin:0}}
@media (max-width:560px){{h1{{font-size:24px}} .grid2{{grid-template-columns:1fr}}}}
</style></head><body><main>
<p class="kicker">Iowa Liquor Sales · {A0}–{A1} · todo en litros</p>
<h1>Las vías para el ron Bacardi, vistas en litros</h1>
<p class="lead">Los dólares se mueven con precio e inflación; los litros dicen cuánto se toma de verdad. Esta vista acompaña a <a href="historia_bacardi.html">la historia de Bacardi</a> y revisa con datos las vías de especiado, formatos, RTD y canal.</p>
<nav><a href="#fam">Mercado</a><a href="#ron">Marcas de ron</a><a href="#seg">Segmentos</a><a href="#fmt">Formatos</a><a href="#rtd">RTD</a><a href="#can">Canal</a><a href="#res">Resumen</a></nav>

<p class="cap" id="fam">1 · Mercado</p>
<h2>El ron todavía se toma más que el tequila ({M(fam.loc[A1,'Ron'])} vs {M(fam.loc[A1,'Tequila/Mezcal'])}), pero va en sentido contrario</h2>
<p>Ron {ch(fam.loc[A0,'Ron'], fam.loc[A1,'Ron'])} desde {A0} y {ch(fam.loc[2021,'Ron'], fam.loc[A1,'Ron'])} desde 2021; tequila {ch(fam.loc[A0,'Tequila/Mezcal'], fam.loc[A1,'Tequila/Mezcal'])} y {ch(fam.loc[2021,'Tequila/Mezcal'], fam.loc[A1,'Tequila/Mezcal'])}. El vodka sigue siendo, por mucho, lo que más litros mueve.</p>
<div class="card"><h3>Millones de litros por año</h3>{chart("fam", True)}</div>

<p class="cap" id="ron">2 · Marcas de ron</p>
<h2>Bacardi pasó de {k(ron_l.loc[A0,'Bacardi'])} a {k(ron_l.loc[A1,'Bacardi'])}; Malibu de {k(ron_l.loc[A0,'Malibu'])} a {k(ron_l.loc[A1,'Malibu'])}</h2>
<p>Captain Morgan: {k(ron_l.loc[A0,'Captain Morgan'])} → {k(ron_l.loc[A1,'Captain Morgan'])} ({ch(ron_l.loc[A0,'Captain Morgan'], ron_l.loc[A1,'Captain Morgan'])}). Bacardi: {ch(ron_l.loc[A0,'Bacardi'], ron_l.loc[A1,'Bacardi'])}.</p>
<div class="card"><h3>Miles de litros por año</h3>{chart("ron")}</div>

<p class="cap" id="seg">3 · Segmentos del ron</p>
<h2><span class="via">Vía 3</span>El especiado es {sp25['Especiado']:.0%} del ron y Bacardi tiene {bac_en_seg['Especiado']:.1%} de él</h2>
<p>Bacardi domina el ron blanco ({bac_en_seg['Blanco']:.0%}), pero el blanco es el segmento chico. En el especiado prácticamente no existe: Bacardi Spiced (relanzado en 2020) vendió <b>{k(spiced.loc[A1,'bac_esp'])}</b> en {A1} en {spiced.loc[A1,'t_bac']:,.0f} tiendas, contra <b>{k(spiced.loc[A1,'cm'])}</b> de Captain Morgan en {spiced.loc[A1,'t_cm']:,.0f} ({cm_vs_bspice:,.0f}× más).</p>
<div class="card"><h3>Litros de ron por segmento (miles de L)</h3><p class="sub">Segmento según la categoría y la descripción del producto (Iowa cambió sus categorías en 2016).</p>{chart("seg")}</div>
<div class="card tw"><h3>Dónde juega Bacardi, {A1}</h3><table><thead><tr><th>Segmento</th><th class="num">Litros {A0}</th><th class="num">Litros {A1}</th><th class="num">Cambio</th><th class="num">Peso en el ron</th><th class="num">Litros Bacardi</th><th class="num">Share Bacardi</th></tr></thead><tbody>{tabla_seg}</tbody></table></div>
<div class="card"><h3>Litros de ron Bacardi por segmento (miles de L)</h3>{chart("seg_b")}</div>
<div class="take">El relanzamiento de Bacardi Spiced <b>no despegó</b>: va de {k(spiced.loc[2021,'bac_esp'])} en 2021 a {k(spiced.loc[A1,'bac_esp'])} en {A1}, y pierde tiendas. Si se elige la vía 3, el reto es de ejecución y de marca, no solo de tener el producto.</div>

<p class="cap" id="fmt">4 · Formatos</p>
<h2><span class="via">Vía 5</span>Los minis triplicaron sus litros desde {A0} ({k(mini_l0)} → {k(mini_l1)}) y el ron Bacardi casi no está ahí</h2>
<p>Ojo con los datos: hasta 2019 Iowa registraba los minis como paquetes (cajas de 500–600 ml, dispensadores), así que las botellas mini solo son comparables desde 2020: {mini_b0/1e6:.1f}M → {mini_b1/1e6:.1f}M ({mini_b1/mini_b0-1:+.0%}). En litros siguen siendo chicos, pero en botellas (compras) ya son {fmt_mb.loc[A1,'Mini (≤100 ml)']/fmt_mb.loc[A1].sum():.0%} de todas las botellas del mercado. Los que más venden: {minis_txt}.</p>
<div class="card"><h3>Millones de litros por formato (mercado)</h3>{chart("fmt_m")}</div>
<div class="card"><h3>Millones de botellas mini por año (desde 2020)</h3>{chart("minis")}</div>
<div class="card"><h3>Litros de ron Bacardi por formato (miles de L)</h3>{chart("fmt_b")}</div>
<div class="card tw"><h3>% de botellas vendidas en formato mini, {A1}</h3><table><tbody>{tabla_mini}</tbody></table>
<p class="sub">Una botella mini es una compra de impulso: más ocasiones de compra y más rotación por tienda.</p></div>

<p class="cap" id="rtd">5 · Cocteles listos para tomar</p>
<h2><span class="via">Vía 4</span>Los RTD de destilado los dominan las margaritas: {rtd_teq_sh:.0%} de los litros; los de ron son {rtd_ron_sh:.0%}</h2>
<p>El tequila también gana la ocasión de coctel listo. Bacardi vendió {k(rtd_bac.loc[A1])} de RTD en {A1} (Bahama Mama, Mojito, Zombie…). Ojo: aquí solo están los RTD que distribuye el estado; las latas y seltzers de baja graduación van por el canal de cerveza y no aparecen.</p>
<div class="card"><h3>Litros de RTD / cocteles por base (miles de L)</h3>{chart("rtd")}</div>

<p class="cap" id="can">6 · Canal</p>
<h2><span class="via">Vía 5–6</span>La conveniencia (Casey's, Kum &amp; Go) creció {conv_ch:+.0%} en litros; ahí está la compra de impulso</h2>
<p>Canal asignado por el nombre de la tienda. Supermercados (Hy-Vee, Fareway) siguen siendo el canal más grande.</p>
<div class="card"><h3>Millones de litros por canal (mercado)</h3>{chart("can")}</div>
<div class="card"><h3>Share de Bacardi dentro de los litros de ron, por canal</h3>{chart("can_sh")}</div>

<p class="cap" id="res">Resumen</p>
<h2>Lo que dicen los litros sobre cada vía</h2>
<div class="card tw"><table><thead><tr><th>Vía</th><th>Qué dicen los litros</th></tr></thead><tbody>
<tr><td>3 · Especiado y sabores</td><td>El especiado es {sp25['Especiado']:.0%} del ron y Bacardi tiene {bac_en_seg['Especiado']:.1%}. Bacardi Spiced no despegó. Hay espacio, pero el intento previo falló.</td></tr>
<tr><td>4 · RTD</td><td>El RTD de destilado es de margaritas ({rtd_teq_sh:.0%}); el de ron es marginal. Oportunidad limitada en este canal.</td></tr>
<tr><td>5 · Minis y conveniencia</td><td>Los minis triplicaron sus litros desde {A0} y crecen {mini_b1/mini_b0-1:+.0%} en botellas desde 2020 y la conveniencia creció {conv_ch:+.0%}. Bacardi tiene {mini_sh.get('Ron Bacardi', 0):.1%} de sus botellas en mini vs {mini_sh.get('Resto del mercado', 0):.1%} del mercado.</td></tr>
<tr><td>6 · Rotación por canal</td><td>El share de Bacardi en ron cambia por canal: ahí se ve dónde defender y dónde atacar.</td></tr>
</tbody></table></div>
<p class="sub">Notas: litros = botellas × tamaño (sales_liters del archivo viene redondeado). Sin duplicados. Segmentos, canales y bases de RTD asignados por palabras clave.</p>
</main></body></html>"""
OUT.write_text(page, encoding="utf-8")
print("OK ->", OUT)
print("seg share", sp25.round(3).to_dict(), "| bac en seg", bac_en_seg.round(3).to_dict())
print("spiced", spiced.loc[[2020, 2021, A1]].round(0).to_dict())
print("minis", mini_b0, mini_b1, "| mini_sh", mini_sh.round(3).to_dict())
print("rtd", rtd_t.loc[A1].round(0).to_dict(), "| rtd bac", rtd_bac.loc[[2019, A1]].to_dict())
print("canal", can_l.loc[[A0, A1]].round(0).to_dict()); print("bac share canal", bsh.round(3).to_dict())
