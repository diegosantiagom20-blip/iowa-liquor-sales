"""EDA narrativo: el ron Bacardi en Iowa -> reports/historia_bacardi.html

Uso: python3 src/03_historia_bacardi.py
Requiere los Parquet de ~/Datos/iowa_liquor_sales/parquet/ y data/cpi_fred.csv (FRED CPIAUCSL).
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROY = Path(__file__).resolve().parents[1]
PQ = Path.home() / "Datos" / "iowa_liquor_sales" / "parquet"
OUT = PROY / "reports" / "historia_bacardi.html"

# ---------- colores: siguen a la entidad en todo el reporte ----------
AZUL, NARANJA, AQUA, VIOLETA = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
AMARILLO, MAGENTA, VERDE, ROJO = "#eda100", "#e87ba4", "#008300", "#e34948"
GRIS_OSC, GRIS, GRIS_CLARO = "#52514e", "#9b9a95", "#c9c8c2"
TXT, TXT2, GRID, SURF, BG = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb", "#f3f2ef"
COL_MARCA = {"Bacardi": AZUL, "Captain Morgan": NARANJA, "Malibu": AQUA}

# ---------- datos ----------
con = duckdb.connect()
con.execute(f"""
CREATE VIEW v AS SELECT *, year(ordered_on) anio, date_trunc('month', ordered_on) mes,
  regexp_replace(upper(im_desc), '[^A-Z0-9 &]', '', 'g') d,
  CASE
    WHEN category_name ILIKE '%RUM%' THEN 'Ron'
    WHEN category_name ILIKE '%TEQUILA%' OR category_name ILIKE '%MEZCAL%' THEN 'Tequila/Mezcal'
    WHEN category_name ILIKE '%VODKA%' THEN 'Vodka'
    WHEN regexp_matches(upper(category_name), 'WHISK|BOURBON|SCOTCH|RYE|TENNESSEE') THEN 'Whisky'
    WHEN regexp_matches(upper(category_name), '\\bGINS?\\b') THEN 'Gin'
    WHEN regexp_matches(upper(category_name), 'BRAND|COGNAC|ARMAGNAC') THEN 'Brandy/Cognac'
    WHEN regexp_matches(upper(category_name), 'SCHNAPP|LIQUEUR|CORDIAL|CREME|AMARETTO|TRIPLE SEC|ANISETTE|COCKTAIL') THEN 'Licores'
    ELSE 'Otros' END AS fam
FROM read_parquet('{PQ}/iowa_*.parquet') WHERE ordered_on IS NOT NULL AND litros_calc IS NOT NULL
""")
q = lambda s: con.execute(s).df()
fmax = pd.Timestamp(con.execute("SELECT max(ordered_on) FROM v").fetchone()[0])
A0, A1 = 2012, 2025                      # primer y último año completo
ANIOS = list(range(A0, A1 + 1))

cpi = pd.read_csv(PROY / "data" / "cpi_fred.csv")
cpi.columns = ["fecha", "cpi"]
cpi["cpi"] = pd.to_numeric(cpi.cpi, errors="coerce")
cpi = cpi.assign(anio=pd.to_datetime(cpi.fecha).dt.year).groupby("anio").cpi.mean()
cpi_idx = cpi / cpi[A0] * 100

# marcas: prefijo curado sobre la descripción limpia; si no, primera palabra
MARCAS = ["CAPTAIN MORGAN", "BACARDI", "MALIBU", "ADMIRAL NELSON", "KRAKEN", "SAILOR JERRY", "PARAMOUNT", "MEMBERS MARK",
    "KIRKLAND", "CALYPSO", "CALIBER", "BUMBU", "CRUZAN", "APPLETON", "FLOR DE CANA", "CASTILLO", "PARROT BAY", "BLUE CHAIR BAY",
    "TITOS", "CROWN ROYAL", "FIREBALL", "BLACK VELVET", "JACK DANIELS", "JOSE CUERVO", "JIM BEAM", "DON JULIO", "JAMESON",
    "SMIRNOFF", "HAWKEYE", "PATRON", "HENNESSY", "MAKERS MARK", "OLE SMOKY", "NEW AMSTERDAM", "DR MCGILLICUDDYS", "WOODFORD",
    "ABSOLUT", "MCCORMICK", "FRIS", "JAGERMEISTER", "GREY GOOSE", "CEDAR RIDGE", "PLATINUM 7X", "BAILEYS", "RUMPLE MINZE",
    "FOUR ROSES", "BULLEIT", "KETEL ONE", "SOUTHERN COMFORT", "SVEDKA", "SEAGRAMS 7", "TANQUERAY", "EVAN WILLIAMS", "BLUE OX",
    "JOHNNIE WALKER", "WILD TURKEY", "KAHLUA", "REMY MARTIN", "BUFFALO TRACE", "FIVE OCLOCK", "BARTON", "ELIJAH CRAIG",
    "PAUL MASSON", "LICOR 43", "KNOB CREEK", "99 ", "CASAMIGOS", "1800", "DEEP EDDY", "TEREMANA", "RUMCHATA", "BASIL HAYDEN",
    "BLANTONS", "OLD FORESTER", "DEWARS", "BOMBAY", "ANGELS ENVY", "ESPOLON", "LUNAZUL", "HORNITOS", "CAZADORES", "SAUZA",
    "PINNACLE", "PHILLIPS", "DISARONNO", "SKREWBALL", "JUAREZ", "TORTILLA", "E & J", "CHRISTIAN BROTHERS", "SEAGRAMS",
    "LADY BLIGH", "MR BOSTON", "CORAL ISLE", "DUSSE", "MARTINI", "ST GERMAIN", "ERISTOFF", "WILLIAM LAWSONS", "CORZO"]
PORTAFOLIO_BACARDI = {"BACARDI", "PATRON", "GREY GOOSE", "DEWARS", "BOMBAY", "ANGELS ENVY", "CAZADORES", "DUSSE", "MARTINI",
                      "ST GERMAIN", "CASTILLO", "ERISTOFF", "WILLIAM LAWSONS", "CORZO"}
NOMBRE = {"99 ": "99 Brand", "E & J": "E&J", "DR MCGILLICUDDYS": "Dr. McGillicuddy's", "JACK DANIELS": "Jack Daniel's",
          "TITOS": "Tito's", "MAKERS MARK": "Maker's Mark", "DEWARS": "Dewar's", "ANGELS ENVY": "Angel's Envy",
          "BLANTONS": "Blanton's", "MEMBERS MARK": "Member's Mark", "FIVE OCLOCK": "Five O'Clock", "DUSSE": "D'Ussé", "ON": "On The Rocks (RTD)", "BUZZBALLZ": "BuzzBallz (RTD)", "FRIS": "Frïs"}

def marca(d):
    for m in MARCAS:
        if d.startswith(m):
            return m
    return d.split()[0] if d else "?"

nom = lambda m: NOMBRE.get(m, m.title())

base = q("""SELECT anio, fam, d, any_value(vendor_name) vendor, sum(sales_dollars) usd, sum(litros_calc) l,
  count(DISTINCT store_no) tiendas FROM v GROUP BY anio, fam, d""")
base["marca"] = base.d.map(marca)

# --- capítulo 0: Iowa ---
mk = q("SELECT anio, sum(sales_dollars) usd, sum(litros_calc) l, count(DISTINCT store_no) tiendas FROM v GROUP BY 1 ORDER BY 1").set_index("anio")
mk_c = mk.loc[ANIOS]
ytd = q(f"""SELECT anio, sum(sales_dollars) usd, sum(litros_calc) l,
  sum(sales_dollars) FILTER (WHERE fam='Ron' AND d LIKE 'BACARDI%') bac FROM v
  WHERE (month(ordered_on) < {fmax.month} OR (month(ordered_on) = {fmax.month} AND day(ordered_on) <= {fmax.day}))
  AND anio IN ({fmax.year - 1}, {fmax.year}) GROUP BY 1""").set_index("anio")
ytd_ch = ytd.loc[fmax.year] / ytd.loc[fmax.year - 1] - 1

# --- capítulo 1: familias ---
fam = base[base.anio.isin(ANIOS)].groupby(["anio", "fam"])[["usd", "l"]].sum().reset_index()
fam["sh"] = fam.usd / fam.groupby("anio").usd.transform("sum")
fam_p = fam.pivot(index="anio", columns="fam", values="usd")
fam_l = fam.pivot(index="anio", columns="fam", values="l")
anio_cruce = int(fam_p.index[(fam_p["Tequila/Mezcal"] > fam_p["Ron"])].min())

# --- capítulo 2/3: marcas de ron ---
ron = base[(base.fam == "Ron") & base.anio.isin(ANIOS)].copy()
pl_marca = ron[ron.anio >= 2019].groupby("marca").apply(lambda g: g.usd.sum() / g.l.sum(), include_groups=False)
def grupo_ron(m):
    if m == "BACARDI": return "Bacardi"
    if m == "CAPTAIN MORGAN": return "Captain Morgan"
    if m == "MALIBU": return "Malibu"
    if m == "ADMIRAL NELSON": return "Admiral Nelson"
    p = pl_marca.get(m, 14)
    return "Otras económicas (<$10/L)" if p < 10 else ("Otras premium (≥$18/L)" if p >= 18 else "Otras de precio medio")
ron["g"] = ron.marca.map(grupo_ron)
rg = ron.groupby(["anio", "g"])[["usd", "l"]].sum().reset_index()
rg["sh"] = rg.usd / rg.groupby("anio").usd.transform("sum")
rg_p, rg_l = rg.pivot(index="anio", columns="g", values="usd"), rg.pivot(index="anio", columns="g", values="l")
rm = ron.groupby(["anio", "marca"]).usd.sum().unstack(fill_value=0)
delta = (rm.loc[A1] - rm.loc[A0]).sort_values()
movers = pd.concat([delta.head(7), delta.tail(7)])
nuevas = rm.columns[(rm.loc[A0:2015].max() < 20000) & (rm.loc[A1] > 80000)]
nuevas = rm.loc[A1, nuevas].sort_values(ascending=False)

# tiendas por marca (distinct real, no suma de productos)
tiendas_marca = q(f"""SELECT anio, CASE WHEN d LIKE 'BACARDI%' THEN 'Bacardi' WHEN d LIKE 'CAPTAIN MORGAN%' THEN 'Captain Morgan'
  WHEN d LIKE 'MALIBU%' THEN 'Malibu' END m, count(DISTINCT store_no) tiendas, sum(sales_dollars) usd, sum(litros_calc) l
  FROM v WHERE fam='Ron' AND (d LIKE 'BACARDI%' OR d LIKE 'CAPTAIN MORGAN%' OR d LIKE 'MALIBU%') AND anio BETWEEN {A0} AND {A1}
  GROUP BY 1,2""")
tm = {m: g.set_index("anio") for m, g in tiendas_marca.groupby("m")}
ron_tiendas = q(f"SELECT anio, count(DISTINCT store_no) t FROM v WHERE fam='Ron' AND anio BETWEEN {A0} AND {A1} GROUP BY 1").set_index("anio").t

# --- capítulo 4: precio, mismo producto vs mix ---
it = q(f"""SELECT anio, item_no || '-' || CAST(bottle_volume_ml AS INT) k, fam, any_value(d) d,
  sum(litros_calc) l, sum(sales_dollars) usd FROM v WHERE litros_calc > 0 AND sales_dollars > 0 AND anio BETWEEN {A0} AND {A1}
  GROUP BY 1, 2, 3""")
it["p"] = it.usd / it.l

def indice_precio(g):
    """Índice encadenado de precio de mismo producto (SKU+tamaño), ponderado por litros del año base."""
    g = g.groupby(["anio", "k"])[["usd", "l"]].sum().reset_index()
    g["p"] = g.usd / g.l
    idx = {A0: 100.0}
    for a, b in zip(ANIOS[:-1], ANIOS[1:]):
        x = g[(g.anio == a) & (g.l > 50)].set_index("k")
        y = g[g.anio == b].set_index("k")
        com = x.index.intersection(y.index)
        r = y.loc[com, "p"] / x.loc[com, "p"]
        ok = r.between(0.6, 1.67)          # descarta errores de tamaño de botella
        w = x.loc[com, "l"][ok]
        idx[b] = idx[a] * np.exp((np.log(r[ok]) * w).sum() / w.sum())
    tot = g.groupby("anio")[["usd", "l"]].sum()
    tot = tot.usd / tot.l
    o = pd.DataFrame({"usd_l": tot, "total": tot / tot[A0] * 100, "mismo": pd.Series(idx)})
    o["mix"] = o.total / o.mismo * 100
    o["real"] = o.mismo / cpi_idx.loc[o.index] * 100
    return o

precio = {
    "Bacardi": indice_precio(it[(it.fam == "Ron") & it.d.str.startswith("BACARDI")]),
    "Captain Morgan": indice_precio(it[(it.fam == "Ron") & it.d.str.startswith("CAPTAIN MORGAN")]),
    "Malibu": indice_precio(it[(it.fam == "Ron") & it.d.str.startswith("MALIBU")]),
    "Ron (categoría)": indice_precio(it[it.fam == "Ron"]),
    "Tequila/Mezcal": indice_precio(it[it.fam == "Tequila/Mezcal"]),
    "Whisky": indice_precio(it[it.fam == "Whisky"]),
}
pb = precio["Bacardi"]

# --- capítulo 6: líneas de Bacardi ---
bac = q(f"""SELECT anio, d, item_no, sum(sales_dollars) usd FROM v WHERE fam='Ron' AND d LIKE 'BACARDI%' AND anio BETWEEN {A0} AND {A1} GROUP BY ALL""")
def linea(d):
    if "SUPERIOR" in d: return "Superior (blanco)"
    if "LIMON" in d: return "Limón"
    if "GOLD" in d or "ORO" in d: return "Gold"
    if "OAKHEART" in d or "SPICED" in d: return "Especiado (Oakheart / Spiced)"
    if any(s in d for s in [" 8", "OCHO", "BLACK", "ANEJO", "RESERVA", "GRAN", " 10", "151", "SELECT"]): return "Añejos / premium / 151"
    return "Sabores (Dragon Berry, O, Razz, Mango…)"
bac["linea"] = bac.d.map(linea)
LINEAS = ["Superior (blanco)", "Limón", "Gold", "Sabores (Dragon Berry, O, Razz, Mango…)", "Especiado (Oakheart / Spiced)", "Añejos / premium / 151"]
bl = bac.groupby(["anio", "linea"]).usd.sum().unstack(fill_value=0).reindex(columns=LINEAS, fill_value=0)
skus = bac[bac.usd > 5000].groupby("anio").item_no.nunique()

# --- capítulo 7: quién crece en todo el mercado ---
bm = base[base.anio.isin([2019, A1])].groupby(["marca", "anio"]).usd.sum().unstack(fill_value=0)
famm = base[base.anio == A1].groupby(["marca", "fam"]).usd.sum().reset_index().sort_values("usd").drop_duplicates("marca", keep="last").set_index("marca").fam
bm = bm[(bm[2019] > 3e5)].nlargest(45, A1)
bm["cagr"] = (bm[A1] / bm[2019]) ** (1 / (A1 - 2019)) - 1
bm["fam"] = famm.reindex(bm.index)
bm["grupo"] = np.where(bm.index.isin(PORTAFOLIO_BACARDI), "Portafolio Bacardi",
              np.where(bm.fam == "Ron", "Otros rones", np.where(bm.fam == "Tequila/Mezcal", "Tequila", "Otros destilados")))
mkt_cagr = (mk.loc[A1].usd / mk.loc[2019].usd) ** (1 / (A1 - 2019)) - 1
ganadores = (bm[A1] - bm[2019]).sort_values(ascending=False).head(10)

# licores: los que crecen
lic = base[(base.fam == "Licores") & base.anio.isin([2019, A1])].groupby(["marca", "anio"]).usd.sum().unstack(fill_value=0)
lic = lic[lic[A1] > 4e5].assign(cambio=lambda x: x[A1] - x[2019]).sort_values("cambio")

# --- capítulo 8: portafolio Bacardi USA (pro forma, por marca) ---
port = base[base.anio.isin(ANIOS) & (base.marca.isin(PORTAFOLIO_BACARDI) | base.vendor.str.contains("BACARDI", na=False))].copy()
def pmarca(r):
    if r.marca == "BACARDI": return "Ron Bacardi" if r.fam == "Ron" else "Otros Bacardi USA"
    return {"PATRON": "Patrón", "GREY GOOSE": "Grey Goose", "DEWARS": "Dewar's", "BOMBAY": "Bombay", "ANGELS ENVY": "Angel's Envy"}.get(r.marca, "Otros Bacardi USA")
port["pm"] = port.apply(pmarca, axis=1)
PM = ["Ron Bacardi", "Patrón", "Grey Goose", "Dewar's", "Bombay", "Angel's Envy", "Otros Bacardi USA"]
pp = port.groupby(["anio", "pm"]).usd.sum().unstack(fill_value=0).reindex(columns=PM, fill_value=0)

# --- capítulo 9: serie mensual ---
bm_mes = q("SELECT mes, sum(sales_dollars) usd, sum(litros_calc) l FROM v WHERE fam='Ron' AND d LIKE 'BACARDI%' GROUP BY 1 ORDER BY 1")
bm_mes = bm_mes[bm_mes.mes < fmax.to_period("M").start_time]  # último mes incompleto fuera
est = bm_mes[bm_mes.mes.dt.year.between(2022, A1)].assign(m=lambda x: x.mes.dt.month, a=lambda x: x.mes.dt.year)
est["idx"] = est.usd / est.groupby("a").usd.transform("mean") * 100
est = est.groupby("m").idx.mean()

# ---------- helpers de figuras ----------
def lay(f, h=380, yfmt=None, hover="x unified", legend=True):
    etiquetas(f)
    f.update_layout(height=h, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor=SURF, plot_bgcolor=SURF,
        font=dict(family="Inter, system-ui, sans-serif", size=12, color=TXT2), hovermode=hover,
        hoverlabel=dict(bgcolor="white", font_color=TXT, bordercolor=GRID), showlegend=legend,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=TXT2), bgcolor="rgba(0,0,0,0)"))
    f.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, fixedrange=True)
    f.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=yfmt, fixedrange=True)
    return f

def linea_fig(f, x, y, nombre, color, ancho=2, dash=None, fmt="%{y:,.0f}", label=True, op=1):
    f.add_scatter(x=x, y=y, name=nombre, mode="lines+markers" if ancho >= 3 else "lines", opacity=op,
                  line=dict(color=color, width=ancho, dash=dash), marker=dict(size=8, line=dict(color=SURF, width=2)),
                  hovertemplate=f"{nombre}: {fmt}<extra></extra>")
    if label:
        PEND.append((x.iloc[-1] if hasattr(x, "iloc") else x[-1], float(y.iloc[-1]), nombre, color))

PEND = []

def etiquetas(f):
    """Etiquetas directas al final de cada línea, separadas para que no se encimen."""
    if not PEND:
        return
    ys = np.concatenate([np.asarray(t.y, dtype=float) for t in f.data if t.y is not None and len(t.y)])
    ys = ys[np.isfinite(ys)]
    gap = (ys.max() - ys.min()) * 0.055
    items = sorted(PEND, key=lambda t: t[1])
    pos = []
    for x_, y_, n_, c_ in items:
        y_adj = max(y_, pos[-1] + gap) if pos else y_
        pos.append(y_adj)
    # recentrar si el bloque se desplazó hacia arriba
    shift = (np.mean(pos) - np.mean([t[1] for t in items])) / 2
    for (x_, y_, n_, c_), y_adj in zip(items, pos):
        f.add_annotation(x=x_, y=y_adj - shift, text=f" {n_}", showarrow=False, xanchor="left", yanchor="middle",
                         font=dict(color=TXT if c_ not in (GRIS_CLARO, GRIS) else TXT2, size=11))
    PEND.clear()

def pandemia(f, anual=True):
    x0, x1 = (2019.75, 2021.75) if anual else (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-12-31"))
    f.add_vrect(x0=x0, x1=x1, fillcolor="#efeee9", line_width=0, layer="below",
                annotation_text="pandemia", annotation_position="top left", annotation_font=dict(size=10, color=TXT2))

def idx(s):
    return s / s.iloc[0] * 100

figs = {}
yrs = pd.Series(ANIOS)

# C0: Iowa en índices
f = go.Figure()
pandemia(f)
linea_fig(f, yrs, idx(mk_c.usd).reset_index(drop=True), "Venta en USD", AZUL, 3, fmt="%{y:.0f}")
linea_fig(f, yrs, idx(mk_c.usd / cpi_idx.loc[ANIOS] * 100).reset_index(drop=True), "Venta real (sin inflación)", AZUL, 2, "dot", fmt="%{y:.0f}")
linea_fig(f, yrs, idx(mk_c.l).reset_index(drop=True), "Litros", AQUA, 2, fmt="%{y:.0f}")
linea_fig(f, yrs, idx(mk_c.tiendas).reset_index(drop=True), "Tiendas activas", NARANJA, 2, fmt="%{y:.0f}")
figs["iowa"] = lay(f, 400, ",.0f", legend=False)
figs["iowa"].update_xaxes(range=[A0 - .3, A1 + 2.6])

# C1a: share por familia
f = go.Figure()
pandemia(f)
for fa in ["Whisky", "Vodka", "Licores", "Otros", "Brandy/Cognac", "Gin"]:
    linea_fig(f, yrs, fam_p[fa].div(fam_p.sum(axis=1)).reset_index(drop=True), fa, GRIS_CLARO, 1.5, fmt="%{y:.1%}")
linea_fig(f, yrs, fam_p["Tequila/Mezcal"].div(fam_p.sum(axis=1)).reset_index(drop=True), "Tequila/Mezcal", VIOLETA, 3, fmt="%{y:.1%}")
linea_fig(f, yrs, fam_p["Ron"].div(fam_p.sum(axis=1)).reset_index(drop=True), "Ron", AZUL, 3, fmt="%{y:.1%}")
figs["fam_share"] = lay(f, 420, ".0%", legend=False)
figs["fam_share"].update_xaxes(range=[A0 - .3, A1 + 2.2])

# C1b: litros por familia (índice)
f = go.Figure()
pandemia(f)
for fa in ["Whisky", "Vodka", "Licores", "Brandy/Cognac", "Gin"]:
    linea_fig(f, yrs, idx(fam_l[fa]).reset_index(drop=True), fa, GRIS_CLARO, 1.5, fmt="%{y:.0f}")
linea_fig(f, yrs, idx(fam_l["Tequila/Mezcal"]).reset_index(drop=True), "Tequila/Mezcal", VIOLETA, 3, fmt="%{y:.0f}")
linea_fig(f, yrs, idx(fam_l["Ron"]).reset_index(drop=True), "Ron", AZUL, 3, fmt="%{y:.0f}")
f.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"))
figs["fam_litros"] = lay(f, 420, ",.0f", legend=False)
figs["fam_litros"].update_xaxes(range=[A0 - .3, A1 + 2.2])

# C1c: litros absolutos ron vs tequila
f = go.Figure()
pandemia(f)
linea_fig(f, yrs, (fam_l["Ron"] / 1e6).reset_index(drop=True), "Ron", AZUL, 3, fmt="%{y:.2f}M L")
linea_fig(f, yrs, (fam_l["Tequila/Mezcal"] / 1e6).reset_index(drop=True), "Tequila/Mezcal", VIOLETA, 3, fmt="%{y:.2f}M L")
figs["ron_teq_l"] = lay(f, 320, ",.1f", legend=False)
figs["ron_teq_l"].update_xaxes(range=[A0 - .3, A1 + 2.2])

# C2a: share dentro del ron
f = go.Figure()
pandemia(f)
for g_, col in [("Otras de precio medio", GRIS_CLARO), ("Otras económicas (<$10/L)", GRIS_CLARO), ("Otras premium (≥$18/L)", GRIS_CLARO), ("Admiral Nelson", GRIS)]:
    linea_fig(f, yrs, rg_p[g_].div(rg_p.sum(axis=1)).reset_index(drop=True), g_, col, 1.5, fmt="%{y:.1%}")
for g_ in ["Malibu", "Captain Morgan", "Bacardi"]:
    linea_fig(f, yrs, rg_p[g_].div(rg_p.sum(axis=1)).reset_index(drop=True), g_, COL_MARCA[g_], 3, fmt="%{y:.1%}")
figs["ron_share"] = lay(f, 440, ".0%", legend=False)
figs["ron_share"].update_xaxes(range=[A0 - .3, A1 + 3.2])

# C2b: quién ganó / perdió $
mv = movers[~movers.index.duplicated()].sort_values()
f = go.Figure(go.Bar(x=mv.values, y=[nom(m) for m in mv.index], orientation="h",
    marker=dict(color=[AZUL if m == "BACARDI" else NARANJA if m == "CAPTAIN MORGAN" else AQUA if m == "MALIBU" else GRIS_CLARO for m in mv.index]),
    hovertemplate="%{y}: %{x:$,.3s}<extra></extra>", text=[f"{v/1e6:+.2f}M" for v in mv.values], textposition="outside",
    textfont=dict(color=TXT2, size=11), cliponaxis=False))
f.add_vline(x=0, line=dict(color=GRIS, width=1))
figs["movers"] = lay(f, 460, None, hover="closest", legend=False)
figs["movers"].update_xaxes(tickformat="$,.2s", showgrid=True, gridcolor=GRID, range=[mv.min() * 1.3, mv.max() * 1.3])

# C3: litros por marca (índice)
f = go.Figure()
pandemia(f)
linea_fig(f, yrs, idx(fam_l["Tequila/Mezcal"]).reset_index(drop=True), "Tequila (categoría)", VIOLETA, 2, "dot", fmt="%{y:.0f}")
linea_fig(f, yrs, idx(fam_l["Ron"]).reset_index(drop=True), "Ron (categoría)", GRIS_OSC, 2, "dot", fmt="%{y:.0f}")
for m in ["Malibu", "Captain Morgan", "Bacardi"]:
    linea_fig(f, yrs, idx(tm[m].l.loc[ANIOS]).reset_index(drop=True), m, COL_MARCA[m], 3, fmt="%{y:.0f}")
f.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"))
figs["litros_marca"] = lay(f, 420, ",.0f", legend=False)
figs["litros_marca"].update_xaxes(range=[A0 - .3, A1 + 2.8])

# C4a: precio por litro nominal
f = go.Figure()
pandemia(f)
for k_, col, w in [("Tequila/Mezcal", VIOLETA, 2), ("Ron (categoría)", GRIS_OSC, 2), ("Malibu", AQUA, 3), ("Captain Morgan", NARANJA, 3), ("Bacardi", AZUL, 3)]:
    linea_fig(f, yrs, precio[k_].usd_l.loc[ANIOS].reset_index(drop=True), k_, col, w, "dot" if w == 2 else None, fmt="$%{y:.2f}/L")
figs["precio_l"] = lay(f, 400, "$,.0f", legend=False)
figs["precio_l"].update_xaxes(range=[A0 - .3, A1 + 2.8])

# C4b: precio mismo producto vs inflación
f = go.Figure()
pandemia(f)
linea_fig(f, yrs, cpi_idx.loc[ANIOS].reset_index(drop=True), "Inflación (CPI)", GRIS_OSC, 2, "dash", fmt="%{y:.0f}")
linea_fig(f, yrs, precio["Tequila/Mezcal"].total.loc[ANIOS].reset_index(drop=True), "Tequila: $/L total", VIOLETA, 2, "dot", fmt="%{y:.0f}")
for m in ["Malibu", "Captain Morgan", "Bacardi"]:
    linea_fig(f, yrs, precio[m].mismo.loc[ANIOS].reset_index(drop=True), f"{m}: mismo producto", COL_MARCA[m], 3, fmt="%{y:.0f}")
f.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"))
figs["precio_cpi"] = lay(f, 420, ",.0f", legend=False)
figs["precio_cpi"].update_xaxes(range=[A0 - .3, A1 + 4.2])

# C5: rotación (small multiples, todo Bacardi en azul)
tb = tm["Bacardi"].loc[ANIOS]
kp = {"Venta (USD)": tb.usd, "Tiendas que lo compran": tb.tiendas, "Venta por tienda (USD)": tb.usd / tb.tiendas,
      "Litros por tienda": tb.l / tb.tiendas}
f = make_subplots(rows=1, cols=4, subplot_titles=list(kp), horizontal_spacing=.06)
for i, (k_, s) in enumerate(kp.items(), 1):
    s_i = idx(s)
    f.add_scatter(x=ANIOS, y=s_i.values, mode="lines+markers", line=dict(color=AZUL, width=2.5), marker=dict(size=6),
                  showlegend=False, row=1, col=i, customdata=s.values,
                  hovertemplate="%{x}: índice %{y:.0f}<br>valor %{customdata:,.0f}<extra></extra>")
    f.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"), row=1, col=i)
    f.add_annotation(x=A1, y=s_i.iloc[-1], text=f"<b>{s_i.iloc[-1]:.0f}</b>", showarrow=False, yshift=12, font=dict(color=AZUL), row=1, col=i)
figs["rotacion"] = lay(f, 320, ",.0f", hover="closest", legend=False)
figs["rotacion"].update_layout(margin=dict(t=36))
figs["rotacion"].update_annotations(font_size=12)
figs["rotacion"].update_xaxes(tickvals=[2012, 2018, 2025])

f = go.Figure()
pandemia(f)
for m in ["Malibu", "Captain Morgan", "Bacardi"]:
    s = tm[m].loc[ANIOS]
    linea_fig(f, yrs, (s.usd / s.tiendas).reset_index(drop=True), m, COL_MARCA[m], 3, fmt="$%{y:,.0f} por tienda")
figs["usd_tienda"] = lay(f, 360, "$,.0f", legend=False)
figs["usd_tienda"].update_xaxes(range=[A0 - .3, A1 + 2.6])

# C6: líneas de Bacardi (barras apiladas) + SKUs
COL_LINEA = [AZUL, AMARILLO, NARANJA, MAGENTA, VIOLETA, AQUA]
f = go.Figure()
for ln, col in zip(LINEAS, COL_LINEA):
    f.add_bar(x=bl.index, y=bl[ln], name=ln, marker=dict(color=col, line=dict(color=SURF, width=1)), hovertemplate=f"{ln}: %{{y:$,.3s}}<extra></extra>")
figs["lineas"] = lay(f, 420, "$,.2s")
figs["lineas"].update_layout(barmode="stack", bargap=.3)

# C7: matriz de crecimiento
f = go.Figure()
f.add_hline(y=mkt_cagr, line=dict(color=GRIS, width=1, dash="dot"), annotation_text=f"mercado {mkt_cagr:+.1%}/año",
            annotation_position="bottom right", annotation_font=dict(size=10, color=TXT2))
f.add_hline(y=0, line=dict(color=GRIS_CLARO, width=1))
ETQ = {"TITOS", "CROWN ROYAL", "FIREBALL", "CAPTAIN MORGAN", "BACARDI", "MALIBU", "DON JULIO", "PATRON", "OLE SMOKY", "KIRKLAND", "GREY GOOSE", "WOODFORD", "JAGERMEISTER"}
for g_, col in [("Otros destilados", GRIS_CLARO), ("Tequila", VIOLETA), ("Otros rones", NARANJA), ("Portafolio Bacardi", AZUL)]:
    d_ = bm[bm.grupo == g_]
    if not len(d_): continue
    f.add_scatter(x=d_[A1], y=d_.cagr, mode="markers+text", name=g_,
        marker=dict(size=np.clip(np.sqrt(d_[A1]) / 160, 9, 34), color=col, opacity=.85 if col != GRIS_CLARO else .9, line=dict(color=SURF, width=2)),
        text=[nom(m) if m in ETQ else "" for m in d_.index], textposition="top center", textfont=dict(size=10, color=TXT),
        customdata=np.c_[[nom(m) for m in d_.index], d_[2019], d_.fam.fillna("")],
        hovertemplate="<b>%{customdata[0]}</b> · %{customdata[2]}<br>2019: %{customdata[1]:$,.3s} → " + str(A1) + ": %{x:$,.3s}<br>crecimiento anual %{y:+.1%}<extra></extra>")
figs["matriz"] = lay(f, 560, "+.0%", hover="closest")
figs["matriz"].update_xaxes(type="log", tickformat="$,.2s", title=dict(text=f"Venta {A1} (escala log)", font=dict(size=11)), showgrid=True, gridcolor=GRID)
figs["matriz"].update_yaxes(title=dict(text=f"Crecimiento anual compuesto 2019→{A1}", font=dict(size=11)))

# C7b: licores
lc = pd.concat([lic.head(5), lic.tail(7)])
lc = lc[~lc.index.duplicated()].sort_values("cambio")
f = go.Figure(go.Bar(x=lc.cambio, y=[nom(m) for m in lc.index], orientation="h",
    marker=dict(color=[MAGENTA if m == "RUMCHATA" else GRIS_CLARO for m in lc.index]),
    text=[f"{v/1e6:+.2f}M" for v in lc.cambio], textposition="outside", textfont=dict(color=TXT2, size=11), cliponaxis=False,
    hovertemplate="%{y}: %{x:$,.3s}<extra></extra>"))
f.add_vline(x=0, line=dict(color=GRIS, width=1))
figs["licores"] = lay(f, 400, None, hover="closest", legend=False)
figs["licores"].update_xaxes(tickformat="$,.2s", showgrid=True, gridcolor=GRID, range=[lc.cambio.min() * 1.3, lc.cambio.max() * 1.3])

# C8: portafolio
COL_PM = {"Ron Bacardi": AZUL, "Patrón": VIOLETA, "Grey Goose": GRIS, "Dewar's": GRIS_CLARO, "Bombay": "#b0afa9", "Angel's Envy": "#7f7e79", "Otros Bacardi USA": "#dcdbd5"}
f = go.Figure()
for pm in PM:
    f.add_bar(x=pp.index, y=pp[pm], name=pm, marker=dict(color=COL_PM[pm], line=dict(color=SURF, width=1)), hovertemplate=f"{pm}: %{{y:$,.3s}}<extra></extra>")
figs["portafolio"] = lay(f, 420, "$,.2s")
figs["portafolio"].update_layout(barmode="stack", bargap=.3)

# C9: mensual
f = go.Figure()
pandemia(f, anual=False)
f.add_scatter(x=bm_mes.mes, y=bm_mes.usd, name="Mensual", line=dict(color=AZUL, width=1.2), opacity=.4, hovertemplate="%{x|%b %Y}: %{y:$,.3s}<extra></extra>")
f.add_scatter(x=bm_mes.mes, y=bm_mes.usd.rolling(12).mean(), name="Promedio móvil 12 meses", line=dict(color=AZUL, width=3), hovertemplate="12m: %{y:$,.3s}<extra></extra>")
figs["mensual"] = lay(f, 380, "$,.2s", hover="closest")

f = go.Figure(go.Bar(x=["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"], y=est.values,
    marker=dict(color=[AZUL if v >= 100 else "#9ec5f4" for v in est.values]), hovertemplate="%{x}: %{y:.0f}<extra></extra>"))
f.add_hline(y=100, line=dict(color=GRIS, width=1, dash="dot"))
figs["estacional"] = lay(f, 300, ",.0f", hover="closest", legend=False)
figs["estacional"].update_yaxes(range=[60, max(140, est.max() + 5)])

# ---------- números para el texto ----------
fmt_m = lambda x: f"${x/1e6:,.1f}M"
pct = lambda x: f"{x:+.0%}"
b0, b1 = tm["Bacardi"].loc[A0], tm["Bacardi"].loc[A1]
sh_b0, sh_b1 = rg_p.loc[A0, "Bacardi"] / rg_p.loc[A0].sum(), rg_p.loc[A1, "Bacardi"] / rg_p.loc[A1].sum()
sh_m0, sh_m1 = rg_p.loc[A0, "Malibu"] / rg_p.loc[A0].sum(), rg_p.loc[A1, "Malibu"] / rg_p.loc[A1].sum()
sh_c0, sh_c1 = rg_p.loc[A0, "Captain Morgan"] / rg_p.loc[A0].sum(), rg_p.loc[A1, "Captain Morgan"] / rg_p.loc[A1].sum()
ron_sh0, ron_sh1 = fam_p.loc[A0, "Ron"] / fam_p.loc[A0].sum(), fam_p.loc[A1, "Ron"] / fam_p.loc[A1].sum()
teq_sh0, teq_sh1 = fam_p.loc[A0, "Tequila/Mezcal"] / fam_p.loc[A0].sum(), fam_p.loc[A1, "Tequila/Mezcal"] / fam_p.loc[A1].sum()
ron_l_ch = fam_l.loc[A1, "Ron"] / fam_l.loc[A0, "Ron"] - 1
teq_l_ch = fam_l.loc[A1, "Tequila/Mezcal"] / fam_l.loc[A0, "Tequila/Mezcal"] - 1
mk_l_ch = mk_c.l.loc[A1] / mk_c.l.loc[A0] - 1
pt = precio["Tequila/Mezcal"]
pr = precio["Ron (categoría)"]
rot = (b1.usd / b1.tiendas) / (b0.usd / b0.tiendas) - 1
bac_patron = pp.loc[A1, "Patrón"] / pp.loc[A1].sum()
patron_vs_ron = pp.loc[A1, "Patrón"] / pp.loc[A1, "Ron Bacardi"]

def tile(lbl, val, sub="", cls=""):
    return f'<div class="tile {cls}"><div class="lbl">{lbl}</div><div class="val">{val}</div><div class="sub">{sub}</div></div>'

def chart(k, first=False):
    return figs[k].to_html(full_html=False, include_plotlyjs=True if first else False, config={"displaylogo": False, "displayModeBar": False, "responsive": True})

tabla_precio = "".join(
    f"<tr class='{'hl' if k_ == 'Bacardi' else ''}'><td>{k_}</td><td class='num'>${o.usd_l[A0]:.2f}</td><td class='num'>${o.usd_l[A1]:.2f}</td>"
    f"<td class='num'>{o.total[A1]/100-1:+.0%}</td><td class='num'>{o.mismo[A1]/100-1:+.0%}</td><td class='num'>{o.mix[A1]/100-1:+.0%}</td>"
    f"<td class='num'>{cpi_idx[A1]/100-1:+.0%}</td><td class='num'><b>{o.real[A1]/100-1:+.0%}</b></td></tr>"
    for k_, o in precio.items())
nuevas_txt = ", ".join(f"{nom(m)} ({fmt_m(v)})" for m, v in nuevas.items())
ganadores_txt = ", ".join(f"{nom(m)} (+{fmt_m(v)})" for m, v in ganadores.items())
lic_up = lic.sort_values("cambio", ascending=False).head(4)
lic_txt = ", ".join(f"{nom(m)} (+{fmt_m(v)})" for m, v in lic_up.cambio.items())
rumchata = lic.loc["RUMCHATA"] if "RUMCHATA" in lic.index else None

page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ron Bacardi en Iowa</title>
<meta name="claude:search" content="Reporte narrativo sobre por qué cae la venta del ron Bacardi en Iowa: categoría, share, litros, precio contra inflación, rotación por tienda, portafolio y competidores. Capítulos con títulos que dicen la conclusión y gráficas interactivas donde Bacardi va en azul. Es un EDA en formato storytelling.">
<style>
:root{{color-scheme:light;--surf:{SURF};--txt:{TXT};--txt2:{TXT2};--grid:{GRID};--azul:{AZUL};--bg:{BG}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--txt);font:15px/1.6 Inter,system-ui,-apple-system,sans-serif}}
main{{max-width:1080px;margin:0 auto;padding:32px 16px 80px}}
.kicker{{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--azul);font-weight:650;margin:0}}
h1{{font-size:32px;line-height:1.15;margin:6px 0 10px;max-width:880px}} .lead{{font-size:17px;color:var(--txt2);max-width:820px;margin:0 0 8px}}
h2{{font-size:22px;line-height:1.25;margin:56px 0 6px;max-width:860px}} .cap{{font-size:12px;color:var(--azul);font-weight:650;letter-spacing:.06em;text-transform:uppercase;margin-top:56px}}
.cap + h2{{margin-top:4px}} p{{max-width:820px}} .sub{{font-size:12px;color:var(--txt2)}}
nav{{position:sticky;top:0;z-index:5;background:#f3f2efee;backdrop-filter:blur(6px);padding:10px 0;display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid var(--grid)}}
nav a{{font-size:12px;color:var(--txt2);text-decoration:none;padding:3px 10px;border:1px solid var(--grid);border-radius:99px;background:var(--surf)}} nav a:hover{{color:var(--azul);border-color:var(--azul)}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;margin:18px 0}}
.tile{{background:var(--surf);border:1px solid var(--grid);border-radius:12px;padding:14px 16px}} .tile.hl{{border-color:var(--azul);box-shadow:inset 3px 0 0 var(--azul)}}
.lbl{{font-size:12px;color:var(--txt2)}} .val{{font-size:26px;font-weight:700;margin:2px 0;font-variant-numeric:tabular-nums}}
.card{{background:var(--surf);border:1px solid var(--grid);border-radius:12px;padding:12px 14px 8px;margin:12px 0}}
.card h3{{font-size:14px;margin:0 0 2px}} .card .sub{{margin:0 0 6px}}
.grid2{{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px}} .grid2 .card{{margin:0}}
.take{{background:var(--surf);border-left:4px solid var(--azul);border-radius:0 10px 10px 0;padding:12px 16px;margin:14px 0;max-width:860px}}
.take b{{color:var(--txt)}} .warn{{border-left-color:{AMARILLO}}}
.tw{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{padding:7px 8px;border-bottom:1px solid var(--grid);text-align:left}}
th{{color:var(--txt2);font-weight:600}} td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}} tr.hl td{{background:#eaf2fc;font-weight:600}}
.legend{{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--txt2);margin:2px 0 4px}} .legend i{{display:inline-block;width:14px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}}
ul{{max-width:840px}} li{{margin:4px 0}} .muted{{color:var(--txt2)}} code{{font-size:12px}}
@media (max-width:560px){{h1{{font-size:25px}} .grid2{{grid-template-columns:1fr}}}}
</style></head><body><main>
<p class="kicker">Iowa Liquor Sales · {A0}–{fmax:%b %Y} · {mk.tiendas.max():,} tiendas</p>
<h1>El ron Bacardi perdió un tercio de su venta en un mercado que creció 66%</h1>
<p class="lead">No es un problema de precio ni de distribución: Bacardi está en más tiendas que nunca y es más barato que hace 13 años en términos reales. El consumidor de Iowa se fue a otras categorías y, dentro del ron, a Malibu y a Captain Morgan.</p>
<nav><a href="#iowa">Iowa</a><a href="#nicho">El ron, nicho</a><a href="#relevancia">Bacardi pierde relevancia</a><a href="#litros">Litros</a>
<a href="#precio">¿Encarecimiento o premiumización?</a><a href="#rotacion">Rotación</a><a href="#core">Portafolio</a><a href="#crecen">Quién crece</a><a href="#bacusa">Bacardi USA</a><a href="#mensual">Serie mensual</a><a href="#conclusion">Conclusión</a></nav>

<p class="cap" id="iowa">0 · Contexto</p>
<h2>Iowa vende {mk_c.usd.loc[A1]/mk_c.usd.loc[A0]-1:.0%} más destilados que en {A0}, pero buena parte es precio e inflación</h2>
<div class="tiles">
{tile(f"Mercado {A1}", fmt_m(mk_c.usd.loc[A1]), f"{pct(mk_c.usd.loc[A1]/mk_c.usd.loc[A0]-1)} vs {A0} · {pct(mk_c.usd.loc[A1]/mk_c.usd.loc[A1-1]-1)} vs {A1-1}")}
{tile("Litros", f"{mk_c.l.loc[A1]/1e6:,.1f}M", f"{pct(mk_l_ch)} vs {A0}")}
{tile("Tiendas activas", f"{mk_c.tiendas.loc[A1]:,}", f"{pct(mk_c.tiendas.loc[A1]/mk_c.tiendas.loc[A0]-1)} vs {A0}")}
{tile("Precio promedio", f"${mk_c.usd.loc[A1]/mk_c.l.loc[A1]:.2f}/L", f"vs ${mk_c.usd.loc[A0]/mk_c.l.loc[A0]:.2f}/L en {A0}")}
{tile(f"{fmax.year} a la fecha", pct(ytd_ch.usd), f"venta ene–{fmax:%d %b} vs mismo periodo {fmax.year-1}")}
</div>
<div class="card"><h3>Índice {A0} = 100</h3><p class="sub">La venta en dólares crece mucho más que los litros: el consumidor paga más por litro. Después de la pandemia el volumen dejó de crecer, y {A1} fue el primer año de caída en dólares.</p>{chart("iowa", True)}</div>

<p class="cap" id="nicho">1 · La categoría</p>
<h2>El ron pasó de ser {ron_sh0:.0%} del mercado a {ron_sh1:.0%}; en {anio_cruce} el tequila lo rebasó en dinero</h2>
<p>Mientras whisky, vodka y tequila crecieron, el ron es de las pocas familias que <b>pierden litros</b> ({pct(ron_l_ch)} desde {A0}, contra {pct(mk_l_ch)} del mercado). El tequila hizo lo contrario: casi duplicó su volumen ({pct(teq_l_ch)}) a pesar de ser más del doble de caro por litro.</p>
<div class="card"><h3>Participación en la venta total (USD)</h3>{chart("fam_share")}</div>
<div class="card"><h3>Litros vendidos, índice {A0} = 100</h3>{chart("fam_litros")}</div>
<div class="card"><h3>Litros: el ron todavía se toma más que el tequila, pero la brecha se cierra</h3><p class="sub">Millones de litros por año.</p>{chart("ron_teq_l")}</div>
<div class="take">El ron no está muriendo, pero se volvió una categoría <b>estancada y de base fija</b>: pierde volumen año con año, no capta el crecimiento del mercado, y su repunte en la pandemia ({A0+8}–{A0+9}) se devolvió completo.</div>

<p class="cap" id="relevancia">2 · Dentro del ron</p>
<h2>Bacardi bajó de {sh_b0:.0%} a {sh_b1:.0%} del ron; Malibu subió de {sh_m0:.0%} a {sh_m1:.0%}</h2>
<p>Captain Morgan se mantiene como líder estable ({sh_c0:.0%} → {sh_c1:.0%}): no crece, pero no cede. El que gana es <b>Malibu</b>, un ron de sabor coco, coctelero y más dulce, justo el terreno que Bacardi fue abandonando.</p>
<div class="card"><h3>Participación dentro del ron (USD)</h3><p class="sub">Las demás marcas se agrupan por su precio por litro.</p>{chart("ron_share")}</div>
<div class="card"><h3>Quién ganó y quién perdió venta en ron, {A0} → {A1}</h3>{chart("movers")}</div>
<div class="take">Las marcas nuevas son chicas y están en los extremos de precio: <b>{nuevas_txt}</b>. Abajo entran marcas propias de Sam's y Costco a menos de $10/L; arriba, nichos premium como Bumbu. Bacardi queda en medio.</div>

<p class="cap" id="litros">3 · Volumen</p>
<h2>En litros es peor: Bacardi vende {pct(b1.l/b0.l-1)} del volumen de {A0}</h2>
<p>Si la caída fuera solo de dinero podría ser precio. Pero el volumen cae igual o más: hay menos gente comprando Bacardi.</p>
<div class="card"><h3>Litros vendidos, índice {A0} = 100</h3>{chart("litros_marca")}</div>

<p class="cap" id="precio">4 · Precio</p>
<h2>¿Se encareció o se premiumizó? Ninguna de las dos: Bacardi hoy es {abs(pb.real[A1]/100-1):.0%} más barato en términos reales</h2>
<p>El precio por litro de una marca puede subir por dos razones: (1) <b>sube el precio de los mismos productos</b> (encarecimiento) o (2) <b>el consumidor compra productos más caros</b> (premiumización o mix). Separamos ambas con un índice de precio de "mismo producto" (mismo SKU y tamaño, año contra año) y lo comparamos con la inflación.</p>
<div class="card"><h3>Precio promedio por litro (USD)</h3>{chart("precio_l")}</div>
<div class="card"><h3>Precio de los mismos productos vs inflación, índice {A0} = 100</h3><p class="sub">Si la línea de una marca va por debajo de la inflación, en términos reales se está abaratando.</p>{chart("precio_cpi")}</div>
<div class="card tw"><h3>Descomposición del cambio en precio por litro, {A0} → {A1}</h3>
<table><thead><tr><th></th><th class="num">$/L {A0}</th><th class="num">$/L {A1}</th><th class="num">Cambio total</th><th class="num">Mismo producto</th><th class="num">Mix</th><th class="num">Inflación</th><th class="num">Precio real</th></tr></thead>
<tbody>{tabla_precio}</tbody></table>
<p class="sub">Cambio total ≈ mismo producto × mix. Precio real = mismo producto descontando la inflación (CPI de EE.UU., FRED). Son precios de venta del estado a la tienda; el margen del estado es fijo por ley, así que el precio en anaquel se mueve en proporción.</p></div>
<div class="take"><b>Bacardi no es caro:</b> sus mismos productos subieron {pct(pb.mismo[A1]/100-1)} en 13 años contra {pct(cpi_idx[A1]/100-1)} de inflación, y su mix no cambió ({pct(pb.mix[A1]/100-1)}). Es más barato que nunca y aun así pierde volumen, así que <b>no es un problema de precio, es de demanda o de relevancia</b>.<br>
<b>El tequila sí se premiumizó:</b> su precio por litro subió {pct(pt.total[A1]/100-1)}, pero solo {pct(pt.mismo[A1]/100-1)} viene de precio y {pct(pt.mix[A1]/100-1)} de mix. El consumidor se pasa a tequilas de agave 100% y marcas premium (Don Julio, Patrón, Casamigos). En el ron eso no pasó (mix {pct(pr.mix[A1]/100-1)}).</div>

<p class="cap" id="rotacion">5 · Distribución vs rotación</p>
<h2>Bacardi está en {pct(b1.tiendas/b0.tiendas-1)} más tiendas que en {A0}, pero cada tienda le vende {abs(rot):.0%} menos</h2>
<p>Venta = tiendas que compran la marca × venta por tienda. La distribución creció junto con el número de licencias en Iowa; lo que se desplomó es la <b>rotación</b>.</p>
<div class="card"><h3>Ron Bacardi, índice {A0} = 100</h3>{chart("rotacion")}</div>
<div class="card"><h3>Venta anual por tienda que compra la marca (USD)</h3><p class="sub">Captain Morgan también pierde rotación al diluirse en más tiendas, pero Bacardi cae más rápido y Malibu se sostiene.</p>{chart("usd_tienda")}</div>
<div class="take">La palanca no es "llegar a más tiendas" (ya está en ~{b1.tiendas/ron_tiendas.loc[A1]:.0%} de las tiendas que venden ron). Es <b>hacer que rote en las que ya está</b>: exhibición, portafolio, ocasión de consumo.</div>

<p class="cap" id="core">6 · El portafolio de ron Bacardi</p>
<h2>Bacardi se encogió a su ron blanco: los sabores y el especiado desaparecieron</h2>
<p>Superior (el blanco) aguanta. Lo que se fue es la cola: el especiado Oakheart (justo el segmento que domina Captain Morgan), los sabores (O, Razz, Torched Cherry, Mango…) y el 151. Bacardi tenía {skus.loc[A0]} productos activos en {A0} y {skus.loc[A1]} en {A1} (SKU con más de $5K al año).</p>
<div class="card"><h3>Venta de ron Bacardi por línea (USD)</h3>{chart("lineas")}</div>
<div class="take warn">Hipótesis: al recortar sabores y especiado, Bacardi <b>dejó las ocasiones de consumo que sí crecen</b> (cocteles dulces y spiced) a Malibu y Captain Morgan. Sus RTD (Bahama Mama, Mojito) están en la categoría de cocteles y no se cuentan aquí.</div>

<p class="cap" id="crecen">7 · Competidores que realmente crecen</p>
<h2>Los que de verdad crecen no son otros rones: Tito's, Fireball, Crown Royal y el tequila</h2>
<p>Las 45 marcas más grandes de {A1}. Arriba de la línea punteada crecen más rápido que el mercado. Mayores ganancias absolutas 2019→{A1}: {ganadores_txt}.</p>
<div class="card"><div class="legend"><span><i style="background:{AZUL}"></i>Portafolio Bacardi</span><span><i style="background:{NARANJA}"></i>Otros rones</span><span><i style="background:{VIOLETA}"></i>Tequila</span><span><i style="background:{GRIS_CLARO}"></i>Otros destilados</span><span class="muted">· tamaño = venta {A1}</span></div>{chart("matriz")}</div>
<div class="card"><h3>Licores: quién gana y quién pierde, 2019 → {A1}</h3><p class="sub">Crecen {lic_txt}. Ojo con los cocteles listos para tomar (On The Rocks, BuzzBallz): crecen justo en la ocasión de consumo de un mojito o una cuba. RumChata, crema de licor a base de ron, se desplomó{f" ({fmt_m(rumchata[2019])} → {fmt_m(rumchata[A1])})" if rumchata is not None else ""}.</p>{chart("licores")}</div>
<div class="take">Los competidores reales de Bacardi por la <b>ocasión de consumo</b> (fiesta, shots, cocteles fáciles) no son solo otros rones: son <b>Tito's, Fireball, Crown Royal y los tequilas</b>. Tito's y Fireball eran marcas chicas en {A0}.</div>

<p class="cap" id="bacusa">8 · Bacardi USA como empresa</p>
<h2>A la empresa le va mejor que al ron: Patrón ya vende {patron_vs_ron:.1f}× el ron Bacardi</h2>
<p>Vista pro forma por marca: incluye Patrón antes de que Bacardi lo comprara (2018) y aparece con otro proveedor en los datos hasta 2020. Patrón es {bac_patron:.0%} del portafolio en {A1}.</p>
<div class="card"><h3>Venta por marca del portafolio Bacardi USA (USD)</h3>{chart("portafolio")}</div>
<div class="take warn">Pregunta para el caso: ¿la caída del ron es <b>descuido o estrategia</b>? Si Bacardi está moviendo inversión hacia tequila, el ron podría ser una marca "cash cow" que se deja caer de forma controlada.</div>

<p class="cap" id="mensual">9 · La serie que vamos a pronosticar</p>
<h2>El ron Bacardi mensual: tendencia a la baja, repunte en la pandemia y estacionalidad marcada</h2>
<div class="tiles">
{tile(f"Ron Bacardi {A1}", fmt_m(b1.usd), f"{pct(b1.usd/b0.usd-1)} vs {A0} · {pct(b1.usd/tm['Bacardi'].loc[A1-1].usd-1)} vs {A1-1}", "hl")}
{tile(f"{fmax.year} a la fecha", pct(ytd_ch.bac), f"ene–{fmax:%d %b} vs {fmax.year-1}", "hl")}
{tile("Mes más fuerte", ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"][int(est.idxmax())-1], f"{est.max()-100:+.0f}% vs mes promedio")}
{tile("Mes más débil", ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"][int(est.idxmin())-1], f"{est.min()-100:+.0f}% vs mes promedio")}
</div>
<div class="card"><h3>Venta mensual del ron Bacardi (USD)</h3><p class="sub">El último mes incompleto está excluido.</p>{chart("mensual")}</div>
<div class="card"><h3>Estacionalidad 2022–{A1}: venta del mes vs promedio del año (=100)</h3>{chart("estacional")}</div>

<p class="cap" id="conclusion">Conclusión</p>
<h2>La historia en cinco líneas</h2>
<ul>
<li><b>Mercado:</b> Iowa crece en dólares por precio y mix, no por volumen; {A1} ya cayó.</li>
<li><b>Categoría:</b> el ron es una categoría estancada ({ron_sh0:.0%} → {ron_sh1:.0%} del mercado) que pierde litros; el tequila se lleva el crecimiento y la premiumización.</li>
<li><b>Marca:</b> Bacardi pierde {pct(b1.usd/b0.usd-1)} en dólares y {pct(b1.l/b0.l-1)} en litros; su share en ron baja de {sh_b0:.0%} a {sh_b1:.0%}. Malibu y Captain Morgan se quedan con esas ocasiones.</li>
<li><b>Causa:</b> no es precio (más barato en términos reales) ni distribución (más tiendas). Es <b>rotación</b>: un portafolio encogido al ron blanco que no compite en especiado, sabores ni premium.</li>
<li><b>Empresa:</b> Bacardi USA compensa con Patrón, así que la pregunta de negocio es si vale la pena invertir para reactivar el ron.</li>
</ul>
<div class="take"><b>Para el modelo:</b> pronosticar la venta mensual del ron Bacardi a 2027 (tendencia + estacionalidad + efecto pandemia), descomponerla en tiendas × venta por tienda, e identificar las tiendas donde la rotación cae más rápido.</div>
<p class="sub">Notas: ventas del estado a tiendas Clase E (no consumidor final, sin bares). Se eliminaron filas duplicadas del export (2021 y 2025). Marcas asignadas por la descripción del producto. Precios en USD nominales salvo donde dice "real". Detalle técnico en <a href="eda_exploracion.html">eda_exploracion.html</a>.</p>
</main></body></html>"""
OUT.write_text(page, encoding="utf-8")
print("OK ->", OUT)
print(f"Bacardi {A0}->{A1}: usd {b0.usd/1e6:.2f}->{b1.usd/1e6:.2f}, L {b0.l/1e6:.3f}->{b1.l/1e6:.3f}, tiendas {b0.tiendas}->{b1.tiendas}, rot {rot:+.1%}")
print("precio Bacardi real", round(pb.real[A1], 1), "mix", round(pb.mix[A1], 1), "| tequila mismo", round(pt.mismo[A1], 1), "mix", round(pt.mix[A1], 1))
print("cruce tequila>ron:", anio_cruce, "| skus", skus.loc[A0], skus.loc[A1], "| nuevas:", nuevas_txt)
print("ganadores:", ganadores_txt); print("licores:", lic_txt, "| patron/ron", round(patron_vs_ron, 2))
print("ytd", ytd_ch.round(3).to_dict(), "| est", est.round(0).to_dict())
