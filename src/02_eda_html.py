"""EDA de Iowa Liquor Sales -> reports/eda_iowa.html (+ agregados en data/).

Lee todos los Parquet de ~/Datos/iowa_liquor_sales/parquet/.
Uso: python3 src/02_eda_html.py
"""
from pathlib import Path
import html
import duckdb
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROY = Path(__file__).resolve().parents[1]
PQ = Path.home() / "Datos" / "iowa_liquor_sales" / "parquet"
OUT_DATA, OUT_REP = PROY / "data", PROY / "reports"
OUT_DATA.mkdir(exist_ok=True); OUT_REP.mkdir(exist_ok=True)

# Paleta de referencia (skill dataviz), orden fijo por entidad
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
GRIS, TXT, TXT2, GRID, SURF = "#9b9a95", "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
GRUPOS = ["Whisky", "Vodka", "Ron", "Tequila/Mezcal", "Licores", "Brandy/Cognac", "Gin", "Otros"]
COLOR_GRUPO = dict(zip(GRUPOS, C))
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# El estado reescribió los nombres de proveedor en 2016 (p. ej. BROWN-FORMAN CORPORATION -> BROWN FORMAN CORP.)
# y algunos después (Fifth Generation en 2025). Para que la historia de un proveedor sea continua se juntan
# por el inicio del nombre. Solo se usa en las gráficas de proveedores; vendor_name queda intacto.
PROVEEDORES = [("DIAGEO%", "Diageo"), ("SAZERAC%", "Sazerac"), ("JIM BEAM%", "Jim Beam"), ("PERNOD RICARD%", "Pernod Ricard"),
    ("HEAVEN HILL%", "Heaven Hill"), ("FIFTH GENERATION%", "Fifth Generation (Tito's)"), ("BROWN%FORMAN%", "Brown-Forman"),
    ("BACARDI%", "Bacardi USA"), ("PROXIMO%", "Proximo"), ("LUXCO%", "Luxco"), ("MOET HENNESSY%", "Moët Hennessy"),
    ("CONSTELLATION%", "Constellation"), ("E%J GALLO%", "E & J Gallo"), ("PHILLIPS BEVERAGE%", "Phillips"),
    ("MCCORMICK DISTILLING%", "McCormick"), ("LAIRD%", "Laird"), ("%PATRON SPIRITS%", "Patrón Spirits"), ("CAMPARI%", "Campari")]
BACARDI = "Bacardi USA"
caso_proveedor = " ".join(f"WHEN vendor_name ILIKE '{patron}' THEN '{nombre.replace(chr(39), chr(39) * 2)}'" for patron, nombre in PROVEEDORES)

con = duckdb.connect()
con.execute(f"""
CREATE VIEW v AS
SELECT *,
  date_trunc('month', ordered_on) AS mes,
  year(ordered_on) AS anio,
  CASE
    WHEN category_name ILIKE '%RUM%' THEN 'Ron'
    WHEN category_name ILIKE '%TEQUILA%' OR category_name ILIKE '%MEZCAL%' THEN 'Tequila/Mezcal'
    WHEN category_name ILIKE '%VODKA%' THEN 'Vodka'
    WHEN regexp_matches(upper(category_name), 'WHISK|BOURBON|SCOTCH|RYE|TENNESSEE') THEN 'Whisky'
    WHEN regexp_matches(upper(category_name), '\\bGINS?\\b') THEN 'Gin'
    WHEN regexp_matches(upper(category_name), 'BRAND|COGNAC|ARMAGNAC') THEN 'Brandy/Cognac'
    WHEN regexp_matches(upper(category_name), 'SCHNAPP|LIQUEUR|CORDIAL|CREME|AMARETTO|TRIPLE SEC|ANISETTE|ROCK & RYE|COCKTAIL') THEN 'Licores'
    ELSE 'Otros' END AS grupo,
  vendor_name ILIKE '%BACARDI%' AS es_bacardi,
  CASE {caso_proveedor} ELSE vendor_name END AS proveedor
FROM read_parquet('{PQ}/iowa_*.parquet')
WHERE ordered_on IS NOT NULL
""")
q = lambda s: con.execute(s).df()

# ---------- agregados ----------
resumen = q("""SELECT count(*) filas, min(ordered_on) desde, max(ordered_on) hasta,
  sum(sales_dollars) usd, sum(litros_calc) litros, count(DISTINCT store_no) tiendas,
  count(DISTINCT vendor_name) proveedores, count(DISTINCT item_no) productos,
  count(DISTINCT category_name) categorias, count(DISTINCT county_name) condados FROM v""").iloc[0]
ultimo_mes = pd.Timestamp(resumen.hasta).to_period("M")
mes_completo = (pd.Timestamp(resumen.hasta) + pd.Timedelta(days=1)).month != pd.Timestamp(resumen.hasta).month

mens = q("""SELECT mes, sum(sales_dollars) usd, sum(litros_calc) litros, sum(sales_bottles) botellas,
  count(DISTINCT store_no) tiendas, count(*) lineas FROM v GROUP BY 1 ORDER BY 1""")
mens_grupo = q("""SELECT mes, grupo, sum(sales_dollars) usd, sum(litros_calc) litros,
  count(DISTINCT store_no) tiendas FROM v GROUP BY 1,2 ORDER BY 1,2""")
anual_grupo = q("""SELECT anio, grupo, sum(sales_dollars) usd, sum(litros_calc) litros FROM v GROUP BY 1,2""")
anual_vendor = q("""SELECT anio, proveedor, sum(sales_dollars) usd FROM v GROUP BY 1,2""")
bac_ron = q("""SELECT mes, sum(sales_dollars) usd, sum(litros_calc) litros, count(DISTINCT store_no) tiendas
  FROM v WHERE es_bacardi AND grupo='Ron' GROUP BY 1 ORDER BY 1""")
ron_mes = mens_grupo[mens_grupo.grupo == "Ron"].set_index("mes")
anio_ref = int(resumen.hasta.year) - 1 if not (resumen.hasta.month == 12 and mes_completo) else int(resumen.hasta.year)
top_items = q(f"""SELECT im_desc, vendor_name, grupo, sum(sales_dollars) usd FROM v WHERE anio={anio_ref}
  GROUP BY 1,2,3 ORDER BY usd DESC LIMIT 15""")
formatos = q("""SELECT bottle_volume_ml ml, sum(sales_bottles) botellas, sum(sales_dollars) usd FROM v
  GROUP BY 1 ORDER BY botellas DESC LIMIT 10""")
precio_l = q(f"""SELECT grupo, quantile_cont(state_bottle_retail*1000.0/bottle_volume_ml, [0.1,0.25,0.5,0.75,0.9]) q
  FROM v WHERE anio={anio_ref} AND bottle_volume_ml>0 GROUP BY 1""")
condados = q(f"""SELECT county_name, sum(sales_dollars) usd FROM v WHERE anio={anio_ref} AND county_name IS NOT NULL
  GROUP BY 1 ORDER BY usd DESC LIMIT 15""")
tienda_dist = q(f"""SELECT store_no, sum(sales_dollars) usd FROM v WHERE anio={anio_ref} GROUP BY 1""")
calidad = q("""SELECT count(*) FILTER (WHERE abs(sales_liters-litros_calc)>0.5) litros_redondeados,
  count(*) FILTER (WHERE sales_dollars<0) ventas_negativas, count(*) FILTER (WHERE sales_dollars=0) ventas_cero,
  count(*) FILTER (WHERE county_name IS NULL OR county_name='') sin_condado,
  count(*) FILTER (WHERE category_name IS NULL OR category_name='') sin_categoria FROM v""").iloc[0]
otros = q("""SELECT category_name, sum(sales_dollars) usd FROM v WHERE grupo='Otros' GROUP BY 1 ORDER BY 2 DESC LIMIT 8""")

# diccionario de variables (sobre el año de referencia)
DESC = {
    "invoice_id": "ID de factura (una factura = varias líneas de producto)",
    "ordered_on": "Fecha del pedido de la tienda al estado",
    "store_no": "ID de la tienda (la 'cuenta')", "store_name": "Nombre de la tienda",
    "store_address": "Dirección", "store_city": "Ciudad", "store_zip_code": "Código postal",
    "county_fips_code": "Código FIPS del condado", "county_name": "Condado (99 en Iowa)",
    "category_code": "Código de categoría", "category_name": "Categoría (p.ej. SPICED RUM)",
    "vendor_number": "ID del proveedor", "vendor_name": "Proveedor (Diageo, Bacardi USA...)",
    "item_no": "ID del producto (SKU)", "im_desc": "Descripción del producto",
    "pack": "Botellas por caja", "bottle_volume_ml": "Tamaño de la botella (ml)",
    "state_bottle_cost": "Costo por botella para el estado (USD)",
    "state_bottle_retail": "Precio por botella a la tienda (USD)",
    "sales_bottles": "Botellas vendidas", "sales_dollars": "Venta en USD (target candidato)",
    "sales_liters": "Litros vendidos (viene redondeado a veces)",
    "sales_gallons": "Galones vendidos", "litros_calc": "Derivada: botellas × ml / 1000",
}
desc_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{PQ}/iowa_*.parquet')").fetchall()
cols, tipos = [r[0] for r in desc_cols], {r[0]: r[1] for r in desc_cols}
src_ref = f"read_parquet('{PQ}/iowa_{anio_ref}.parquet')"
n_ref = con.execute(f"SELECT count(*) FROM {src_ref}").fetchone()[0]
dicc = []
for c in cols:
    nulls, dist, ej = con.execute(f"""SELECT count(*) FILTER (WHERE "{c}" IS NULL OR CAST("{c}" AS VARCHAR)=''),
        approx_count_distinct("{c}"), any_value(CAST("{c}" AS VARCHAR)) FROM {src_ref}""").fetchone()
    dicc.append((c, tipos[c], 100 * nulls / n_ref, dist, ej, DESC.get(c, "")))

# guardar agregados (chicos) para modelar después
mens.to_parquet(OUT_DATA / "mensual_total.parquet")
mens_grupo.to_parquet(OUT_DATA / "mensual_categoria.parquet")
bac_ron.to_parquet(OUT_DATA / "mensual_bacardi_ron.parquet")
con.execute(f"""COPY (SELECT mes, store_no, any_value(county_name) county_name, grupo, es_bacardi,
  sum(sales_dollars) usd, sum(litros_calc) litros FROM v GROUP BY ALL)
  TO '{OUT_DATA}/mensual_tienda_categoria.parquet' (FORMAT parquet, COMPRESSION zstd)""")

# ---------- figuras ----------
def base(fig, h=360, titulo=None, yfmt=None):
    # El título no va dentro de la gráfica (se encimaba con la leyenda): se guarda en `meta`
    # y fig_html lo pone como encabezado de la tarjeta.
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=12, b=8), paper_bgcolor=SURF,
        plot_bgcolor=SURF, font=dict(family="Inter, system-ui, sans-serif", size=12, color=TXT2),
        meta=dict(titulo=titulo),
        hovermode="x unified", hoverlabel=dict(bgcolor="white", font_color=TXT),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TXT2)))
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=yfmt)
    return fig

def parcial(df):  # quita el último mes si está incompleto
    return df if mes_completo else df[df.mes < pd.Timestamp(resumen.hasta).to_period("M").start_time]

figs = {}
m = parcial(mens).copy()
f = go.Figure()
f.add_scatter(x=m.mes, y=m.usd, name="Mensual", line=dict(color=C[0], width=1.5), opacity=.45,
              hovertemplate="%{y:$,.3s}")
f.add_scatter(x=m.mes, y=m.usd.rolling(12).mean(), name="Promedio móvil 12m", line=dict(color=C[0], width=2.5),
              hovertemplate="%{y:$,.3s}")
figs["serie_usd"] = base(f, 380, "Venta mensual total (USD)", "$,.2s")

f = go.Figure()
f.add_scatter(x=m.mes, y=m.litros, name="Mensual", line=dict(color=C[2], width=1.5), opacity=.45, hovertemplate="%{y:,.3s} L")
f.add_scatter(x=m.mes, y=m.litros.rolling(12).mean(), name="Promedio móvil 12m", line=dict(color=C[2], width=2.5), hovertemplate="%{y:,.3s} L")
figs["serie_litros"] = base(f, 320, "Volumen mensual (litros)", ",.2s")

f = go.Figure()
f.add_scatter(x=m.mes, y=m.usd / m.litros, name="USD/L", line=dict(color=C[6], width=2), hovertemplate="$%{y:.2f}/L")
figs["precio_l"] = base(f, 300, "Precio promedio por litro (USD/L) — premiumización", "$,.0f")

f = go.Figure()
f.add_scatter(x=m.mes, y=m.tiendas, name="Tiendas activas", line=dict(color=C[1], width=2), hovertemplate="%{y:,} tiendas")
figs["tiendas"] = base(f, 300, "Tiendas que compraron en el mes", ",.0f")

# estacionalidad: heatmap año × mes (índice vs promedio del año)
h = m.assign(anio=m.mes.dt.year, mm=m.mes.dt.month)
h = h[h.groupby("anio").mm.transform("count") == 12]
h["idx"] = h.usd / h.groupby("anio").usd.transform("mean") * 100
piv = h.pivot(index="anio", columns="mm", values="idx")
f = go.Figure(go.Heatmap(z=piv.values, x=["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"],
    y=piv.index.astype(str), colorscale=[[i/(len(SEQ)-1), c] for i, c in enumerate(SEQ)], xgap=2, ygap=2,
    colorbar=dict(title="Índice", thickness=10), hovertemplate="%{y} %{x}: %{z:.0f}<extra></extra>"))
figs["estacional"] = base(f, 420, "Estacionalidad: venta del mes vs promedio del año (=100)")
figs["estacional"].update_layout(hovermode="closest")

# categorías: venta anual por grupo (años completos)
anios_compl = sorted(h.anio.unique())
ag = anual_grupo[anual_grupo.anio.isin(anios_compl)]
f = go.Figure()
for g in GRUPOS:
    d = ag[ag.grupo == g].sort_values("anio")
    if len(d):
        f.add_scatter(x=d.anio, y=d.usd, name=g, mode="lines+markers", line=dict(color=COLOR_GRUPO[g], width=2),
                      marker=dict(size=8, line=dict(color=SURF, width=2)), hovertemplate="%{y:$,.3s}")
figs["cat_anual"] = base(f, 420, "Venta anual por categoría (USD)", "$,.2s")

# la misma vista en litros: los dólares se mueven con precio e inflación, los litros con el consumo
f = go.Figure()
for g in GRUPOS:
    d = ag[ag.grupo == g].sort_values("anio")
    if len(d):
        f.add_scatter(x=d.anio, y=d.litros, name=g, mode="lines+markers", line=dict(color=COLOR_GRUPO[g], width=2),
                      marker=dict(size=8, line=dict(color=SURF, width=2)), hovertemplate="%{y:,.3s} L")
figs["cat_anual_litros"] = base(f, 420, "Litros vendidos por año y categoría", ",.2s")

tot = ag.groupby("anio").usd.transform("sum")
ag = ag.assign(share=ag.usd / tot)
f = go.Figure()
for g in GRUPOS:
    d = ag[ag.grupo == g].sort_values("anio")
    if len(d):
        f.add_scatter(x=d.anio, y=d.share, name=g, mode="lines+markers", line=dict(color=COLOR_GRUPO[g], width=2),
                      marker=dict(size=8, line=dict(color=SURF, width=2)), hovertemplate="%{y:.1%}")
figs["cat_share"] = base(f, 420, "Participación de cada categoría en la venta total", ".0%")

# crecimiento: índice base primer año completo = 100
f = go.Figure()
for g in GRUPOS:
    d = ag[ag.grupo == g].sort_values("anio")
    if len(d):
        f.add_scatter(x=d.anio, y=d.usd / d.usd.iloc[0] * 100, name=g, mode="lines",
                      line=dict(color=COLOR_GRUPO[g], width=2), hovertemplate="%{y:.0f}")
figs["cat_indice"] = base(f, 420, f"Crecimiento por categoría (índice {anios_compl[0]} = 100)", ",.0f")

# proveedores: los 7 más grandes del último año completo, más Bacardi (el proveedor del proyecto) y el resto
av = anual_vendor[anual_vendor.anio.isin(anios_compl)].dropna(subset=["proveedor"])
total_anio = av.groupby("anio").usd.sum()
ultimo = av[av.anio == anios_compl[-1]]
top_v = ultimo.nlargest(7, "usd").proveedor.tolist()
serie_v = [BACARDI] * (BACARDI not in top_v and BACARDI in set(av.proveedor)) + top_v      # Bacardi primero: queda en la base
nombres_fijos = {nombre for _, nombre in PROVEEDORES}
etiqueta = lambda v: v if v in nombres_fijos or v == "Otros" else v.title()
color_v = {v: c for v, c in zip([v for v in serie_v if v != BACARDI], C)}
color_v[BACARDI], color_v["Otros"] = "#0b0b0b", GRIS
av = av.assign(v=av.proveedor.where(av.proveedor.isin(serie_v), "Otros")).groupby(["anio", "v"]).usd.sum().reset_index()
av["share"] = av.usd / av.anio.map(total_anio)
f = go.Figure()
for v in serie_v + ["Otros"]:
    d = av[av.v == v].sort_values("anio")
    f.add_bar(x=d.anio, y=d.usd, name=etiqueta(v), marker=dict(color=color_v[v], line=dict(color=SURF, width=1)),
              hovertemplate="%{y:$,.3s}")
figs["vendors"] = base(f, 440, f"Venta anual por proveedor (los 7 más grandes de {anios_compl[-1]} y Bacardi)", "$,.2s")
figs["vendors"].update_layout(barmode="stack", bargap=.25)

# la misma historia en participación: quién gana y quién pierde pedazo del mercado
f = go.Figure()
for v in serie_v:
    d = av[av.v == v].sort_values("anio")
    f.add_scatter(x=d.anio, y=d.share, name=etiqueta(v), mode="lines+markers",
                  line=dict(color=color_v[v], width=3.5 if v == BACARDI else 2),
                  marker=dict(size=8 if v == BACARDI else 6, line=dict(color=SURF, width=1.5)), hovertemplate="%{y:.1%}")
figs["vendors_share"] = base(f, 420, "Participación de cada proveedor en la venta total", ".0%")

# posición de Bacardi entre los proveedores, primer y último año completo (para el texto)
def lugar_bacardi(anio):
    d = anual_vendor[anual_vendor.anio == anio].dropna(subset=["proveedor"]).sort_values("usd", ascending=False).reset_index(drop=True)
    fila = d[d.proveedor == BACARDI]
    return (int(fila.index[0]) + 1, float(fila.usd.iloc[0]), float(fila.usd.iloc[0] / d.usd.sum())) if len(fila) else None
bac_ini, bac_fin = lugar_bacardi(anios_compl[0]), lugar_bacardi(anios_compl[-1])
if bac_ini and bac_fin:
    crec_bac, crec_merc = bac_fin[1] / bac_ini[1] - 1, total_anio[anios_compl[-1]] / total_anio[anios_compl[0]] - 1
    texto_bacardi = (f"<b>Qué decir de esta gráfica:</b> Bacardi USA (todas sus marcas, no solo el ron) fue el proveedor "
        f"n.º {bac_fin[0]} de Iowa en {anios_compl[-1]} con {bac_fin[2]:.1%} de la venta; en {anios_compl[0]} era el n.º {bac_ini[0]} "
        f"con {bac_ini[2]:.1%}. Su venta cambió {crec_bac:+.0%} en ese lapso y la del mercado {crec_merc:+.0%}: "
        f"{'creció menos que el mercado y perdió participación' if crec_bac < crec_merc else 'creció más que el mercado'}.")
else:
    texto_bacardi = "Bacardi USA no aparece como proveedor en los años completos."

# Bacardi ron: descomposición KPI (venta = litros × precio por litro = tiendas activas × USD por tienda)
b = parcial(bac_ron).copy()
b["usd_tienda"] = b.usd / b.tiendas
b["usd_l"] = b.usd / b.litros
b["share"] = b.mes.map(ron_mes.usd).rdiv(b.usd)
b["usd_l_ron"] = b.mes.map(ron_mes.usd / ron_mes.litros)      # precio por litro de todo el ron, de referencia
f = make_subplots(rows=3, cols=2, vertical_spacing=.11, horizontal_spacing=.08,
    subplot_titles=["Venta (USD)", "Volumen (litros)", "Precio por litro (USD/L): Bacardi y, en gris, todo el ron",
                    "Share del ron total (en USD)", "Distribución: tiendas activas", "Rotación: USD por tienda activa"])
for (r, c_, y, col, fmt) in [(1,1,"usd",C[0],"$,.3s"), (1,2,"litros",C[3],",.3s"), (2,1,"usd_l",C[7],"$,.2f"), (2,2,"share",C[6],".1%"),
                             (3,1,"tiendas",C[1],",.0f"), (3,2,"usd_tienda",C[2],"$,.0f")]:
    f.add_scatter(x=b.mes, y=b[y], line=dict(color=col, width=1.2), opacity=.4, showlegend=False, row=r, col=c_, hovertemplate=f"%{{y:{fmt}}}")
    f.add_scatter(x=b.mes, y=b[y].rolling(12).mean(), line=dict(color=col, width=2.5), showlegend=False, row=r, col=c_, hovertemplate=f"12m: %{{y:{fmt}}}")
f.add_scatter(x=b.mes, y=b.usd_l_ron.rolling(12).mean(), line=dict(color=GRIS, width=2, dash="dot"), showlegend=False, row=2, col=1,
              hovertemplate="Ron total 12m: %{y:$,.2f}")
figs["bacardi"] = base(f, 820)
figs["bacardi"].update_yaxes(tickformat="$,.2s", row=1, col=1); figs["bacardi"].update_yaxes(tickformat=",.2s", row=1, col=2)
figs["bacardi"].update_yaxes(tickformat="$,.2f", row=2, col=1); figs["bacardi"].update_yaxes(tickformat=".0%", row=2, col=2)
figs["bacardi"].update_annotations(font=dict(size=13, color=TXT))

# distribuciones
ti = top_items.iloc[::-1]
f = go.Figure(go.Bar(x=ti.usd, y=ti.im_desc.str.title(), orientation="h",
    marker=dict(color=[COLOR_GRUPO[g] for g in ti.grupo], line=dict(color=SURF, width=1)),
    customdata=ti[["vendor_name", "grupo"]], hovertemplate="%{y}<br>%{customdata[0]} · %{customdata[1]}<br>%{x:$,.3s}<extra></extra>"))
figs["top_items"] = base(f, 480, f"Top 15 productos por venta, {anio_ref} (color = categoría)", None)
figs["top_items"].update_layout(hovermode="closest"); figs["top_items"].update_xaxes(tickformat="$,.2s", showgrid=True, gridcolor=GRID); figs["top_items"].update_yaxes(showgrid=False)

fm = formatos.copy(); fm["lbl"] = fm.ml.map(lambda x: f"{x:,.0f} ml")
f = go.Figure(go.Bar(x=fm.lbl, y=fm.botellas, marker=dict(color=C[0]), hovertemplate="%{x}: %{y:,.3s} botellas<extra></extra>"))
figs["formatos"] = base(f, 340, "Botellas vendidas por tamaño (histórico)", ",.2s"); figs["formatos"].update_layout(hovermode="closest")

pl = precio_l.copy(); pl[["p10","p25","p50","p75","p90"]] = pd.DataFrame(pl.q.tolist(), index=pl.index)
pl = pl.set_index("grupo").reindex([g for g in GRUPOS if g in pl.grupo.values]).reset_index().sort_values("p50")
f = go.Figure()
for _, r in pl.iterrows():
    col = COLOR_GRUPO[r.grupo]
    f.add_scatter(x=[r.p10, r.p90], y=[r.grupo]*2, mode="lines", line=dict(color=col, width=2), opacity=.35, showlegend=False, hoverinfo="skip")
    f.add_scatter(x=[r.p25, r.p75], y=[r.grupo]*2, mode="lines", line=dict(color=col, width=8), showlegend=False, hoverinfo="skip")
    f.add_scatter(x=[r.p50], y=[r.grupo], mode="markers", marker=dict(color=SURF, size=10, line=dict(color=col, width=2.5)), showlegend=False,
                  hovertemplate=f"{r.grupo}<br>p10 ${r.p10:.0f} · p25 ${r.p25:.0f} · <b>mediana ${r.p50:.0f}</b> · p75 ${r.p75:.0f} · p90 ${r.p90:.0f}<extra></extra>")
figs["precio_cat"] = base(f, 360, f"Precio por litro por categoría, {anio_ref} (p10–p90, caja p25–p75, punto = mediana)")
figs["precio_cat"].update_layout(hovermode="closest"); figs["precio_cat"].update_xaxes(tickformat="$,.0f", showgrid=True, gridcolor=GRID, type="log"); figs["precio_cat"].update_yaxes(showgrid=False)

cd = condados.iloc[::-1]
f = go.Figure(go.Bar(x=cd.usd, y=cd.county_name.str.title(), orientation="h", marker=dict(color=C[0]), hovertemplate="%{y}: %{x:$,.3s}<extra></extra>"))
figs["condados"] = base(f, 440, f"Top 15 condados por venta, {anio_ref}"); figs["condados"].update_layout(hovermode="closest")
figs["condados"].update_xaxes(tickformat="$,.2s", showgrid=True, gridcolor=GRID); figs["condados"].update_yaxes(showgrid=False)

td = tienda_dist.sort_values("usd", ascending=False).reset_index(drop=True)
td["cum"] = td.usd.cumsum() / td.usd.sum(); td["pct"] = (td.index + 1) / len(td)
p20 = td.loc[(td.pct >= .2).idxmax(), "cum"]
f = go.Figure()
f.add_scatter(x=td.pct, y=td.cum, line=dict(color=C[0], width=2.5), name="Acumulado", hovertemplate="Top %{x:.0%} tiendas = %{y:.0%} de la venta<extra></extra>")
f.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=GRIS, width=1, dash="dot"), name="Igualdad", hoverinfo="skip")
figs["pareto"] = base(f, 360, f"Concentración: el top 20% de tiendas hace el {p20:.0%} de la venta ({anio_ref})", ".0%")
figs["pareto"].update_xaxes(tickformat=".0%"); figs["pareto"].update_layout(hovermode="closest")

# ---------- HTML ----------
def fig_html(k, first=False):
    titulo = (figs[k].layout.meta or {}).get("titulo")
    encabezado = f'<h3 class="ft">{html.escape(titulo)}</h3>' if titulo else ""
    return encabezado + figs[k].to_html(full_html=False, include_plotlyjs=True if first else False, config={"displaylogo": False, "responsive": True})

def tile(lbl, val, sub=""):
    return f'<div class="tile"><div class="lbl">{lbl}</div><div class="val">{val}</div><div class="sub">{sub}</div></div>'

def money(x):
    return f"${x/1e9:,.2f}B" if x >= 1e9 else f"${x/1e6:,.1f}M"

ult12 = mens[mens.mes > mens.mes.max() - pd.DateOffset(months=12)].usd.sum()
prev12 = mens[(mens.mes <= mens.mes.max() - pd.DateOffset(months=12)) & (mens.mes > mens.mes.max() - pd.DateOffset(months=24))].usd.sum()
tiles = "".join([
    tile("Filas (líneas de factura)", f"{resumen.filas/1e6:,.1f}M", f"{pd.Timestamp(resumen.desde):%d %b %Y} → {pd.Timestamp(resumen.hasta):%d %b %Y}"),
    tile("Venta acumulada", money(resumen.usd), f"{resumen.litros/1e6:,.0f}M litros"),
    tile("Últimos 12 meses", money(ult12), f"{(ult12/prev12-1):+.1%} vs 12 meses previos" if prev12 else ""),
    tile("Tiendas (cuentas)", f"{resumen.tiendas:,}", f"{resumen.condados} condados"),
    tile("Proveedores", f"{resumen.proveedores:,}", f"{resumen.productos:,} productos (SKU)"),
    tile("Categorías", f"{resumen.categorias:,}", "agrupadas en 8 familias"),
])
filas_dicc = "".join(
    f"<tr><td><code>{c}</code></td><td>{t}</td><td class='num'>{n:.1f}%</td><td class='num'>{d:,}</td>"
    f"<td class='ej'>{html.escape(str(e) if e is not None else '')[:40]}</td><td>{html.escape(desc)}</td></tr>"
    for c, t, n, d, e, desc in dicc)
otros_txt = ", ".join(f"{html.escape(str(r.category_name))} ({money(r.usd)})" for r in otros.itertuples())
nota_parcial = "" if mes_completo else f"El último mes ({ultimo_mes}) está incompleto y se excluye de las series."

page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EDA Iowa Liquor</title>
<meta name="claude:search" content="Exploración técnica de las ventas de destilados de Iowa 2012–2026: diccionario de variables, series mensuales, estacionalidad, categorías, proveedores y calidad de datos. Página de gráficas interactivas y tablas en fondo claro. También llamado EDA o perfil del dataset.">
<style>
:root{{color-scheme:light;--surf:{SURF};--txt:{TXT};--txt2:{TXT2};--grid:{GRID};--acc:{C[0]}}}
*{{box-sizing:border-box}} body{{margin:0;background:#f3f2ef;color:var(--txt);font:14px/1.5 Inter,system-ui,-apple-system,sans-serif}}
main{{max-width:1180px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:36px 0 4px}} .lead{{color:var(--txt2);margin:0 0 16px}}
nav{{position:sticky;top:0;background:#f3f2efee;backdrop-filter:blur(6px);padding:8px 0;z-index:5;display:flex;gap:6px;flex-wrap:wrap}}
nav a{{font-size:12px;color:var(--txt2);text-decoration:none;padding:4px 10px;border:1px solid var(--grid);border-radius:99px;background:var(--surf)}}
nav a:hover{{color:var(--acc);border-color:var(--acc)}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:16px 0}}
.tile{{background:var(--surf);border:1px solid var(--grid);border-radius:10px;padding:12px 14px}}
.lbl{{font-size:12px;color:var(--txt2)}} .val{{font-size:24px;font-weight:650;margin:2px 0}} .sub{{font-size:12px;color:var(--txt2)}}
.card{{background:var(--surf);border:1px solid var(--grid);border-radius:10px;padding:10px 12px;margin:10px 0}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:10px}} .grid2 .card{{margin:0;min-width:0}}
.ft{{font-size:14px;font-weight:600;margin:2px 0 4px}}
.note{{font-size:13px;color:var(--txt2);margin:6px 0 0}} .callout{{border-left:3px solid var(--acc);padding:8px 12px;background:var(--surf);border-radius:0 8px 8px 0;margin:10px 0}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:top}}
th{{color:var(--txt2);font-weight:600;position:sticky;top:0;background:var(--surf)}} td.num{{text-align:right;font-variant-numeric:tabular-nums}} td.ej{{color:var(--txt2);font-family:ui-monospace,monospace;font-size:12px}}
code{{font-size:12px}} ul{{margin:6px 0;padding-left:20px}}
@media (max-width:520px){{.grid2{{grid-template-columns:1fr}}}}
</style></head><body><main>
<h1>Iowa Liquor Sales — EDA</h1>
<p class="lead">Ventas del estado de Iowa a tiendas con licencia Clase E (sell-in, consumo fuera de local). Fuente: Iowa Data Hub. {nota_parcial}</p>
<nav><a href="#kpi">Resumen</a><a href="#vars">Variables</a><a href="#serie">Serie de tiempo</a><a href="#estac">Estacionalidad</a>
<a href="#cat">Categorías</a><a href="#vend">Proveedores</a><a href="#bac">Ron Bacardi</a><a href="#dist">Distribuciones</a><a href="#calidad">Calidad</a></nav>
<section id="kpi"><div class="tiles">{tiles}</div></section>

<section id="vars"><h2>Variables</h2><p class="note">Perfil calculado sobre {anio_ref} ({n_ref:,} filas). Distintos = aproximado.</p>
<div class="card tw"><table><thead><tr><th>Variable</th><th>Tipo</th><th>% nulos</th><th>Distintos</th><th>Ejemplo</th><th>Descripción</th></tr></thead><tbody>{filas_dicc}</tbody></table></div></section>

<section id="serie"><h2>Serie de tiempo</h2><p class="note">Línea clara = mes; línea gruesa = promedio móvil de 12 meses (quita estacionalidad).</p>
<div class="card">{fig_html("serie_usd", True)}</div>
<div class="grid2"><div class="card">{fig_html("serie_litros")}</div><div class="card">{fig_html("precio_l")}</div></div>
<div class="card">{fig_html("tiendas")}</div></section>

<section id="estac"><h2>Estacionalidad</h2><div class="card">{fig_html("estacional")}</div></section>

<section id="cat"><h2>Categorías</h2><p class="note">Las ~{resumen.categorias} categorías originales se agrupan en 8 familias por palabra clave.</p>
<div class="card">{fig_html("cat_anual")}</div>
<div class="card">{fig_html("cat_anual_litros")}</div>
<div class="grid2"><div class="card">{fig_html("cat_share")}</div><div class="card">{fig_html("cat_indice")}</div></div></section>

<section id="vend"><h2>Proveedores</h2>
<div class="callout">{texto_bacardi}</div>
<div class="card">{fig_html("vendors")}</div>
<div class="card">{fig_html("vendors_share")}</div>
<p class="note">Los nombres de proveedor cambiaron en 2016 (y algunos después): aquí se juntan por el inicio del nombre para que
cada proveedor tenga una sola historia. Dos avisos al leer a Bacardi: incluye todas sus marcas, y Patrón aparece con otro
proveedor antes de 2020 (ver <code>HANDOFF.md</code> §4), así que parte de su aumento desde ese año es una marca que cambió de dueño.</p></section>

<section id="bac"><h2>Ron Bacardi: descomposición de KPIs</h2>
<div class="callout">La venta se puede partir de dos maneras. Venta = <b>litros</b> × <b>precio por litro</b>: dice si se vende menos producto o si cambió el precio.
Venta = <b>tiendas activas</b> × <b>USD por tienda</b>: dice si es por distribución (perdemos cuentas) o por rotación (cada cuenta compra menos).
La línea delgada es el dato del mes y la gruesa el promedio de 12 meses. El precio es dólares entre litros, en dólares corrientes (sin quitar inflación).</div>
<p class="note">Aquí «ron Bacardi» es todo el ron que factura el proveedor Bacardi: la marca Bacardi y otras menores del mismo proveedor (Castillo, Havana Club).
El pronóstico y la lista de tiendas en riesgo usan solo la marca Bacardi, así que sus totales son un poco menores que los de esta sección.</p>
<div class="card">{fig_html("bacardi")}</div></section>

<section id="dist"><h2>Distribuciones</h2>
<div class="card">{fig_html("top_items")}</div>
<div class="grid2"><div class="card">{fig_html("precio_cat")}</div><div class="card">{fig_html("formatos")}</div></div>
<div class="grid2"><div class="card">{fig_html("pareto")}</div><div class="card">{fig_html("condados")}</div></div></section>

<section id="calidad"><h2>Calidad de datos</h2><div class="card"><ul>
<li><b>{calidad.litros_redondeados:,}</b> filas con <code>sales_liters</code> redondeado (difiere &gt;0.5 L de botellas × ml). Usar <code>litros_calc</code>.</li>
<li><b>{calidad.ventas_negativas:,}</b> filas con venta negativa (devoluciones / ajustes) y <b>{calidad.ventas_cero:,}</b> con venta cero.</li>
<li><b>{calidad.sin_condado:,}</b> filas sin condado; <b>{calidad.sin_categoria:,}</b> sin categoría.</li>
<li>Familia “Otros” incluye: {otros_txt}.</li>
<li>Es <b>sell-in</b> (estado → tienda), no venta al consumidor; sin bares/restaurantes; solo Iowa.</li>
</ul></div></section>
<p class="note">Agregados guardados en <code>data/</code> para modelar: mensual total, por categoría, Bacardi ron y tienda × categoría × mes.</p>
</main>
<script>
// Las gráficas se dibujan mientras carga la página, antes de que la cuadrícula tenga sus dos
// columnas, y quedaban al doble de ancho. Se reajustan al ancho de su tarjeta al cargar y
// cada vez que la tarjeta cambia de tamaño.
window.addEventListener("load", () => document.querySelectorAll(".js-plotly-plot").forEach(el =>
  new ResizeObserver(() => Plotly.Plots.resize(el)).observe(el.closest(".card"))));
</script>
</body></html>"""
(OUT_REP / "eda_iowa.html").write_text(page, encoding="utf-8")
print("OK ->", OUT_REP / "eda_iowa.html")
