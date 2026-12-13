"""Parte 4. Informe de qué movió las tendencias -> reports/f_tendencias.html

Lee los CSV que deja tendencias.py (reports/f_*.csv) y, para cruzar las fuentes externas con el dato,
data/iowa_mensual_marca.parquet. No ajusta nada: los textos con números se calculan aquí.
Las tablas y figuras van numeradas como 4.x (la parte 4 del reporte).

Uso: python src/f_tendencias/informe.py   (después de tendencias.py)
"""
import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tendencias import COMPARAR, cargar, filtro

RAIZ = Path(__file__).resolve().parents[2]
REP = RAIZ / "reports"
SALIDA = REP / "f_tendencias.html"
TEXTO, TEXTO_2 = "#191919", "#666666"
COLOR = {"Malibu": "#f47230", "Tequila": "#00b894", "Bacardi": "#257de0", "Captain Morgan": "#8e5bd6",
         "Ron": "#666666"}
ESTILO = dict(template="plotly_white", font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"))
NOMBRE_FACTOR = {
    "venta_usd": "Venta en dólares", "litros": "Litros", "usd_por_litro": "Precio por litro",
    "precio_dentro": "  · precio dentro de cada marca o formato", "precio_mezcla": "  · mezcla de marcas o formatos",
    "usd_por_litro_real": "Precio por litro real (dólares de 2025)", "tiendas_ron": "  · tiendas que compran ron",
    "cobertura": "  · cobertura (parte de esas tiendas que compra la marca)",
    "litros_por_tienda": "  · litros por tienda", "tiendas": "Tiendas que compran la marca",
    "venta_por_tienda": "Venta por tienda"}
NOMBRE_VAR = {"venta_usd": "dólares", "litros": "litros"}

# Fuentes externas: (fecha, qué pasó, fuente, url). Solo hechos que la fuente afirma; las cifras de empresas son
# autodeclaradas. La columna "en Iowa" se calcula con el dato (función cruces).
FUENTES = [
    ("21 jun 2017", "Diageo anuncia la compra de Casamigos (tequila súper premium) por hasta 1,000 millones de "
     "dólares; la cierra el 15 de agosto de 2017.", "Diageo, comunicado de prensa",
     "https://www.diageo.com/en/news-and-media/press-releases/2017/diageo-to-acquire-super-premium-tequila-casamigos",
     "casamigos"),
    ("30 abr 2018", "Bacardi completa la compra de Patrón, valuada en 5,100 millones de dólares; ya tenía 30% "
     "desde 2008.", "Bacardi Limited, comunicado",
     "https://www.bacardilimited.com/media/news-archive/bacardi-completes-acquisition-patron/", "patron"),
    ("mar 2020", "Lanzamiento de Teremana (Dwayne Johnson). La empresa reporta 300 mil cajas de 9 L el primer año "
     "y más de 600 mil en 2021 (cifras autodeclaradas).", "BevNET",
     "https://www.bevnet.com/spirits/2020/dwayne-johnsons-teremana-tequila-launch-ships-400k-cases-in-first-year",
     "teremana"),
    ("2020", "IWSR: el tequila aguantó la pandemia en EE. UU. porque el margarita se replica fácil en casa; el "
     "tequila premium y superior creció 16% en 2020.", "IWSR, «What's next for tequila»",
     "https://www.theiwsr.com/whats-next-for-tequila/", None),
    ("2016–2021", "IWSR: los tequilas de celebridades crecieron 50% al año en volumen de 2016 a 2021.",
     "IWSR, «Behind the celebrity-owned tequila craze in the US»", "https://www.theiwsr.com/?p=5074", None),
    ("8 sep 2020", "Bacardí Spiced se relanza en EE. UU. para aprovechar el auge del ron especiado.",
     "Drinks International", "https://drinksint.com/news/fullstory.php/aid/9073/Bacard_ED_Spiced_relaunched_in_US_market.html",
     "bacardi_especiado"),
    ("6 abr 2021", "Pernod Ricard lanza Malibu Watermelon en EE. UU. (750 ml y 1.75 L), junto a Original, Pineapple "
     "y Strawberry.", "PR Newswire",
     "https://prnewswire.com/news-releases/sip-on-a-slice-of-summer-with-malibus-newest-flavor--malibu-watermelon-301262950.html",
     None),
    ("año fiscal 2021", "Pernod Ricard: año récord de Malibu en el mundo, con crecimiento orgánico de 24% en ventas "
     "netas.", "Pernod Ricard, Management Report FY21",
     "https://www.pernod-ricard.com/sites/default/files/2021-10/Management%20Report%20FY21.pdf", "malibu_2021"),
    ("2022–2025", "DISCUS: el tequila/mezcal creció 17.2% en ingresos en 2022 y fue la única categoría que creció "
     "en 2024 (+2.9%).", "BevNET sobre el informe anual de DISCUS",
     "https://www.bevnet.com/spirits/2025/discus-2024-spirit-sales-flat-rtds-and-tequila-at-vodkas-heels", None),
    ("2021–2025", "El ron en EE. UU. pasó de cerca de 23 a 18.2 millones de cajas; los ejecutivos lo atribuyen "
     "sobre todo al ron blanco en venta para llevar.", "Vinetur, con datos de Impact Databank",
     "https://vinetur.com/en/20260518100704/rum-brands-chase-premium-buyers-as-us-sales-keep-falling.html", None),
    ("2005–2020", "Las licencias Clase E de Iowa pasaron de 540 en 2005 a 1,858 en 2020.",
     "Iowa State University, análisis con datos de la ABD",
     "https://faculty.sites.iastate.edu/sdorius/files/inline-files/PSC-ARI_LicenseViolations.pdf", "licencias"),
]


def leer():
    return {n: pd.read_csv(REP / f"f_{n}.csv") for n in
            ["series_anuales", "quiebres", "tramos", "ajuste", "descomposicion", "contribuciones", "ultimo_dato",
             "tiendas_continuas", "calibracion"]}


# ---------- ayudas ----------
def pct(x, d=1):
    """Cambio con signo: +8.2%."""
    return f"{x:+.{d}f}%"


def mag(x, d=1):
    """Magnitud sin signo, para frases que ya dicen la dirección (cae 5.4%)."""
    return f"{abs(x):.{d}f}%"


def sube(x, d=1):
    return f"{'subió' if x >= 0 else 'bajó'} {mag(x, d)}"


def tabla(df, numero, titulo, nota=""):
    cuerpo = df.to_html(index=False, escape=True, border=0, classes="t", na_rep="—")
    return (f"<p class='cap'><b>Tabla {numero}.</b> {html.escape(titulo)}</p>{cuerpo}"
            + (f"<p class='nota'>{nota}</p>" if nota else ""))


def figura(fig, numero, titulo, nota="", js=False):
    cuerpo = fig.to_html(full_html=False, include_plotlyjs="cdn" if js else False)
    return (f"<p class='cap'><b>Figura {numero}.</b> {html.escape(titulo)}</p>{cuerpo}"
            + (f"<p class='nota'>{nota}</p>" if nota else ""))


class Datos:
    def __init__(self, d):
        self.d = d
        self.q = d["quiebres"].set_index(["serie", "variable"])
        self.tr = d["tramos"]
        self.desc = d["descomposicion"].set_index(["caso", "desde", "hasta", "serie", "factor"]).sort_index()
        self.tc = d["tiendas_continuas"].set_index(["caso", "desde", "hasta", "serie"]).sort_index()
        self.sa = d["series_anuales"].set_index(["serie", "anio"])
        self.anios = sorted(d["series_anuales"]["anio"].unique())

    def tramos(self, serie, variable="litros"):
        t = self.tr[(self.tr.serie == serie) & (self.tr.variable == variable)]
        return list(t.itertuples(index=False))

    def f(self, caso, d0, d1, serie, factor, col="cambio_pct"):
        return self.desc.loc[(caso, d0, d1, serie, factor), col]

    def periodos(self, caso):
        return [(t.desde, t.hasta) for t in self.tramos(caso)] + [(self.anios[0], self.anios[-1])]

    def tramo_crecimiento(self, caso):
        """El tramo en litros con mayor crecimiento anual."""
        return max(self.tramos(caso), key=lambda t: t.crecimiento_anual_pct)


# ---------- tablas ----------
def tabla_quiebres(D):
    filas = []
    for (s, v), r in D.q.iterrows():
        tramos = "; ".join(f"{t.desde}–{t.hasta}: {t.crecimiento_anual_pct:+.1f}%" for t in D.tramos(s, v))
        filas.append({"Serie": s, "Variable": NOMBRE_VAR[v], "Quiebres": r["quiebres"],
                      "Crecimiento anual por tramo": tramos,
                      "Mejora de BIC contra sin quiebre": f"{r['mejora_bic']:.1f}",
                      "Alternativas casi igual de buenas": r["alternativas"] if isinstance(r["alternativas"], str) else "—"})
    return pd.DataFrame(filas)


def tabla_factores(D, caso):
    """Factores de la venta y los litros del caso y de sus comparaciones, por tramo (cambio en %)."""
    series = COMPARAR[caso]
    bloques = []
    for d0, d1 in D.periodos(caso):
        sub = D.desc.loc[(caso, d0, d1)]
        filas = []
        for f, nombre in NOMBRE_FACTOR.items():
            fila = {"Tramo": f"{d0}–{d1}", "Factor": nombre}
            hay = False
            for s in series:
                if (s, f) in sub.index:
                    fila[s] = f"{sub.loc[(s, f), 'cambio_pct']:+.1f}%"
                    hay = True
                else:
                    fila[s] = None
            if hay:
                filas.append(fila)
        bloques.append(pd.DataFrame(filas))
    return pd.concat(bloques, ignore_index=True)


def tabla_continuas(D, caso):
    """El cambio en litros partido por tienda: continuas, nuevas y las que dejaron de comprar ron."""
    filas = []
    for d0, d1 in D.periodos(caso):
        for s in COMPARAR[caso]:
            if (caso, d0, d1, s) not in D.tc.index:
                continue
            r = D.tc.loc[(caso, d0, d1, s)]
            filas.append({"Tramo": f"{d0}–{d1}", "Serie": s,
                          "Cambio total en litros": f"{(r.litros_fin - r.litros_inicio) / 1e3:+,.1f} mil",
                          "En las tiendas continuas": f"{(r.continuas_fin - r.continuas_inicio) / 1e3:+,.1f} mil "
                                                      f"({r.cambio_continuas_pct:+.1f}%)",
                          "Aporte de las tiendas nuevas": f"{r.aporte_nuevas / 1e3:+,.1f} mil",
                          "Lo que se fue con las que salen": f"{-r.perdida_salen / 1e3:+,.1f} mil",
                          "Tiendas continuas / nuevas / salen": f"{int(r.tiendas_continuas):,} / {int(r.tiendas_nuevas):,} / {int(r.tiendas_salen):,}"})
    return pd.DataFrame(filas)


def tabla_contribuciones(D, caso, dimension, variable="litros"):
    c = D.d["contribuciones"]
    c = c[(c.caso == caso) & (c.dimension == dimension) & (c.variable == variable)]
    filas = []
    for (d0, d1), g in c.groupby(["desde", "hasta"], sort=False):
        if (d0, d1) == (D.anios[0], D.anios[-1]) and caso == "Malibu":
            continue
        g = g.sort_values("delta", ascending=False)
        total = g["delta"].sum()
        partes = [f"{r.categoria} {r.delta / 1e3:+,.0f} mil ({r.parte_pct:.0f}%)" for r in g.itertuples()]
        filas.append({"Tramo": f"{d0}–{d1}", f"Cambio total ({NOMBRE_VAR[variable]})": f"{total / 1e3:+,.0f} mil",
                      "De dónde vino (del que más sumó al que más restó)": "; ".join(partes)})
    return pd.DataFrame(filas)


# ---------- figuras ----------
def fig_quiebres(D):
    series = ["Malibu", "Tequila", "Bacardi", "Captain Morgan", "Ron"]
    fig = make_subplots(rows=1, cols=len(series), subplot_titles=series, horizontal_spacing=0.04)
    aj = D.d["ajuste"]
    for i, s in enumerate(series, start=1):
        a = aj[(aj.serie == s) & (aj.variable == "litros")]
        fig.add_scatter(x=a.anio, y=a.real / 1e3, mode="markers", marker=dict(color=COLOR[s], size=6),
                        name=f"{s}: real", showlegend=False, row=1, col=i)
        fig.add_scatter(x=a.anio, y=a.ajuste / 1e3, mode="lines", line=dict(color=COLOR[s], width=2),
                        name=f"{s}: tramos", showlegend=False, row=1, col=i)
        for t in D.tramos(s)[1:]:
            fig.add_vline(x=t.desde, line=dict(color="#bbbbbb", dash="dot", width=1), row=1, col=i)
    fig.update_yaxes(title_text="miles de litros", row=1, col=1)
    fig.update_layout(**ESTILO, height=330, margin=dict(l=60, r=20, t=40, b=30))
    return fig


def fig_por_tienda(D):
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Tiendas que compran la marca (índice 2012 = 100)",
                                                        "Litros por tienda (índice 2012 = 100)"])
    for s in ["Malibu", "Bacardi", "Captain Morgan", "Ron"]:
        a = D.sa.loc[s]
        for col, campo in [(1, "tiendas"), (2, "litros_por_tienda")]:
            fig.add_scatter(x=a.index, y=a[campo] / a[campo].iloc[0] * 100, mode="lines+markers", name=s,
                            line=dict(color=COLOR[s], width=2), marker=dict(size=4), showlegend=col == 1,
                            row=1, col=col)
    fig.update_layout(**ESTILO, height=360, margin=dict(l=50, r=20, t=40, b=30), legend=dict(orientation="h", y=-0.12))
    return fig


def fig_precio_tequila(D):
    fig = go.Figure()
    for s in ["Tequila", "Malibu", "Bacardi"]:
        a = D.sa.loc[s]
        fig.add_scatter(x=a.index, y=a["usd_por_litro"], mode="lines+markers", name=f"{s}, dólares corrientes",
                        line=dict(color=COLOR[s], width=2))
        fig.add_scatter(x=a.index, y=a["usd_por_litro_real"], mode="lines", name=f"{s}, dólares de {D.anios[-1]}",
                        line=dict(color=COLOR[s], width=1.5, dash="dot"))
    fig.update_layout(**ESTILO, height=360, yaxis_title="dólares por litro", margin=dict(l=60, r=20, t=20, b=30),
                      legend=dict(orientation="h", y=-0.15))
    return fig


def fig_marcas_tequila(D):
    c = D.d["contribuciones"]
    c = c[(c.caso == "Tequila") & (c.dimension == "marca") & (c.variable == "litros")]
    periodos = [(t.desde, t.hasta) for t in D.tramos("Tequila")]
    fig = make_subplots(rows=1, cols=len(periodos), subplot_titles=[f"{a}–{b}" for a, b in periodos],
                        horizontal_spacing=0.12)
    for i, (d0, d1) in enumerate(periodos, start=1):
        g = c[(c.desde == d0) & (c.hasta == d1)].sort_values("delta")
        fig.add_bar(x=g.delta / 1e3, y=g.categoria, orientation="h", showlegend=False, row=1, col=i,
                    marker_color=["#e34948" if v < 0 else COLOR["Tequila"] for v in g.delta])
    fig.update_xaxes(title_text="cambio en miles de litros")
    fig.update_layout(**ESTILO, height=380, margin=dict(l=100, r=20, t=40, b=40))
    return fig


# ---------- fuentes externas cruzadas con el dato ----------
def cruces():
    """Para cada fuente, lo que se ve en Iowa con el mismo hecho (o None)."""
    m, t, cpi, anios = cargar()
    m = m[m["anio"].isin(anios)]
    teq = filtro(m, "Tequila")
    lit = lambda df, a: df.loc[df["anio"] == a, "litros"].sum()
    marca = lambda n: teq[teq["marca"] == n]
    bac = filtro(m, "Bacardi")
    esp = bac[bac["segmento_ron"] == "Especiado"]
    pat = marca("Patron")
    prov = pat.groupby("proveedor")["anio"].min().sort_values()
    bac_prov = prov[prov.index.str.contains("BACARDI", case=False)]
    mal = filtro(m, "Malibu")
    sa = pd.read_csv(REP / "f_series_anuales.csv").set_index(["serie", "anio"])
    return {
        "casamigos": f"Casamigos pasó de {lit(marca('Casamigos'), 2017) / 1e3:,.1f} mil L en 2017 a "
                     f"{lit(marca('Casamigos'), 2021) / 1e3:,.1f} mil L en 2021 y {lit(marca('Casamigos'), anios[-1]) / 1e3:,.1f} mil L en {anios[-1]}.",
        "patron": (f"En el dato, Patrón aparece con el proveedor «{bac_prov.index[0]}» desde {bac_prov.iloc[0]}. "
                   f"Sus litros: {lit(pat, 2021) / 1e3:,.0f} mil en 2021 y {lit(pat, anios[-1]) / 1e3:,.0f} mil en {anios[-1]}.")
                  if len(bac_prov) else None,
        "teremana": f"Teremana aparece en {teq.loc[teq['marca'] == 'Teremana', 'anio'].min()} con "
                    f"{lit(marca('Teremana'), 2020) / 1e3:,.1f} mil L; en {anios[-1]} vende {lit(marca('Teremana'), anios[-1]) / 1e3:,.1f} mil L.",
        "bacardi_especiado": f"El especiado de Bacardi en Iowa: {lit(esp, 2019) / 1e3:,.1f} mil L en 2019, "
                             f"{lit(esp, 2020) / 1e3:,.1f} mil en 2020 y {lit(esp, anios[-1]) / 1e3:,.1f} mil en {anios[-1]}. "
                             f"El relanzamiento no se ve en el dato.",
        "malibu_2021": f"Malibu en Iowa: {pct((lit(mal, 2021) / lit(mal, 2020) - 1) * 100)} en litros en 2021, "
                       f"su máximo.",
        "licencias": f"En el dato, las tiendas que compran ron pasan de {sa.loc[('Ron', anios[0]), 'tiendas']:,.0f} "
                     f"en {anios[0]} a {sa.loc[('Ron', 2020), 'tiendas']:,.0f} en 2020 y "
                     f"{sa.loc[('Ron', anios[-1]), 'tiendas']:,.0f} en {anios[-1]}.",
    }


def tabla_fuentes():
    cr = cruces()
    filas = [{"Fecha": f, "Qué pasó (según la fuente)": h,
              "Fuente": f"<a href='{u}'>{html.escape(n)}</a>", "Qué se ve en Iowa": cr.get(k) or "—"}
             for f, h, n, u, k in FUENTES]
    df = pd.DataFrame(filas)
    cuerpo = df.to_html(index=False, escape=False, border=0, classes="t")
    return ("<p class='cap'><b>Tabla 4.8.</b> Hechos de fuentes externas y lo que se ve en el dato de Iowa</p>"
            + cuerpo + "<p class='nota'>Consultadas el 13 de diciembre de 2026. Las cifras de ventas de las empresas "
            "son autodeclaradas y de todo EE. UU. o del mundo, no de Iowa. La columna de Iowa se calcula con el dato.</p>")


# ---------- textos ----------
def texto_calibracion(D):
    """La razón de contar cada quiebre como 3 parámetros, con los números de la simulación."""
    c = D.d["calibracion"].set_index(["ruido", "params_por_quiebre"])
    r_min, r_max = c.index.get_level_values(0).min(), c.index.get_level_values(0).max()
    sel = lambda p, col: f"{c.xs(p, level=1)[col].min():.0f}% a {c.xs(p, level=1)[col].max():.0f}%" \
        if c.xs(p, level=1)[col].nunique() > 1 else f"{c.xs(p, level=1)[col].iloc[0]:.0f}%"
    desv = D.q["desv_residual"]
    return (f"<b>Cuánto castigar cada quiebre.</b> Si en el BIC cada quiebre cuenta como 2 parámetros (el cambio de "
            f"pendiente y el año), en series simuladas de 14 años sin quiebre y con ruido de {r_min:.0%} a {r_max:.0%} al "
            f"año (el de estas series va de {desv.min():.1%} a {desv.max():.1%}) se encuentran quiebres falsos en "
            f"{sel(2, 'falsos_pct')} de los casos. Por eso cada quiebre cuenta como 3 parámetros: los quiebres falsos bajan a "
            f"{sel(3, 'falsos_pct')}, y en series con dos quiebres verdaderos se encuentran los dos, a un año de distancia "
            f"como máximo, en {sel(3, 'cerca_pct')} de los casos (Tabla 4.9).")


def textos(D):
    a0, a1 = D.anios[0], D.anios[-1]
    mal, teq = D.tramo_crecimiento("Malibu"), D.tramo_crecimiento("Tequila")
    m0, m1 = mal.desde, mal.hasta
    f = lambda s, fac, caso="Malibu", d0=m0, d1=m1: D.f(caso, d0, d1, s, fac)
    tc = lambda s, caso="Malibu", d0=m0, d1=m1: D.tc.loc[(caso, d0, d1, s)]
    tm, tq = D.tramos("Malibu"), D.tramos("Tequila")
    c = D.d["contribuciones"]
    cm = c[(c.caso == "Malibu") & (c.desde == m0) & (c.hasta == m1) & (c.dimension == "formato")
           & (c.variable == "litros")].set_index("categoria")
    q0, q1 = tq[-1].desde, tq[-1].hasta
    ct = c[(c.caso == "Tequila") & (c.desde == q0) & (c.hasta == q1) & (c.dimension == "marca")
           & (c.variable == "litros")].set_index("categoria")
    ganan = ct[ct.delta > 0].drop(index="Otras", errors="ignore").sort_values("delta", ascending=False).head(2)
    pierden = ct[ct.delta < 0].sort_values("delta").head(2)
    sel = lambda dim: c[(c.caso == "Tequila") & (c.desde == q0) & (c.hasta == q1) & (c.dimension == dim)
                        & (c.variable == "litros")].set_index("categoria").sort_values("delta", ascending=False)
    fq, cq = sel("formato"), sel("canal")
    ult = D.d["ultimo_dato"].set_index("serie")
    sb = D.sa.loc["Bacardi"]
    rm, rb, rc, rr = tc("Malibu"), tc("Bacardi"), tc("Captain Morgan"), tc("Ron")
    lb, lm = tc("Bacardi", "Malibu", a0, a1), tc("Malibu", "Malibu", a0, a1)
    m_all, _, _, _ = cargar()
    sab = filtro(m_all, "Bacardi")
    sab = sab[sab["segmento_ron"] == "Saborizado"].groupby("anio")["litros"].sum()
    T = {}
    T["malibu"] = (
        f"<b>Malibu</b> cambia de tendencia en litros en {m0}: venía cayendo {mag(tm[0].crecimiento_anual_pct)} al año, "
        f"de {m0} a {m1} crece {mag(mal.crecimiento_anual_pct)} al año ({pct(f('Malibu', 'litros'))} en el tramo) y "
        f"desde {m1} cae {mag(tm[-1].crecimiento_anual_pct)} al año. "
        f"<b>Ganó en las tiendas que ya existían:</b> en las {int(rm.tiendas_continuas):,} tiendas que compraban ron en {m0} y "
        f"seguían en {m1}, Malibu creció {mag(rm.cambio_continuas_pct)} en litros, mientras el ron entero de esas tiendas "
        f"cambió {pct(rr.cambio_continuas_pct)}, Bacardi {pct(rb.cambio_continuas_pct)} y Captain Morgan "
        f"{pct(rc.cambio_continuas_pct)}. Malibu le quitó litros a otras marcas en el mismo anaquel. "
        f"De su aumento de {(rm.litros_fin - rm.litros_inicio) / 1e3:,.0f} mil L, {(rm.continuas_fin - rm.continuas_inicio) / 1e3:,.0f} mil "
        f"vinieron de esas tiendas y {rm.aporte_nuevas / 1e3:,.0f} mil de las {int(rm.tiendas_nuevas):,} tiendas nuevas; se perdieron "
        f"{rm.perdida_salen / 1e3:,.0f} mil con las {int(rm.tiendas_salen):,} que dejaron de comprar ron.")
    T["bacardi_vs"] = (
        f"<b>Las tiendas nuevas son mucho más chicas:</b> de {m0} a {m1}, una tienda nueva compró en promedio "
        f"{rr.ron_por_tienda_nueva:,.0f} L de ron en {m1}, contra {rr.ron_por_tienda_continua:,.0f} L de una tienda que ya "
        f"existía. Por eso los litros por tienda de todas las marcas bajan aunque nadie pierda clientes. "
        f"Bacardi llegó a las mismas tiendas nuevas (las tiendas que compran ron subieron {mag(f('Bacardi', 'tiendas_ron'))} "
        f"y su cobertura cambió {pct(f('Bacardi', 'cobertura'))}); lo que perdió fue venta en las tiendas de siempre.")
    T["malibu_formatos"] = (
        f"El crecimiento de Malibu de {m0} a {m1} vino de las botellas de 750 ml ({cm.loc['750 ml', 'parte_pct']:.0f}% del "
        f"aumento en litros) y de 1.75 L ({cm.loc['1.75 L o más', 'parte_pct']:.0f}%). Su precio por litro "
        f"{sube(f('Malibu', 'usd_por_litro'))} en dólares corrientes y {sube(f('Malibu', 'usd_por_litro_real'))} en dólares "
        f"de {a1}: no creció subiendo de precio. El último año del tramo, {m1}, es el pico de la pandemia.")
    p0, p1 = tq[0].crecimiento_anual_pct, teq.crecimiento_anual_pct
    T["tequila"] = (
        f"<b>El tequila</b> ya crecía {mag(p0)} al año en litros de {tq[0].desde} a {tq[0].hasta}; de {teq.desde} a "
        f"{teq.hasta}, años que coinciden con la pandemia, acelera a {mag(p1)} al año, y de {q0} a {q1} baja a "
        f"{pct(tq[-1].crecimiento_anual_pct)}. De {a0} a {a1} su venta en dólares creció "
        f"{mag(D.f('Tequila', a0, a1, 'Tequila', 'venta_usd'))}: los litros {pct(D.f('Tequila', a0, a1, 'Tequila', 'litros'))} "
        f"y el precio por litro {pct(D.f('Tequila', a0, a1, 'Tequila', 'usd_por_litro'))}. Del aumento de precio, la mezcla "
        f"(más litros de marcas caras) explica {pct(D.f('Tequila', a0, a1, 'Tequila', 'precio_mezcla'))} y el precio dentro "
        f"de cada marca, {pct(D.f('Tequila', a0, a1, 'Tequila', 'precio_dentro'))}. Descontada la inflación, el precio por "
        f"litro {sube(D.f('Tequila', a0, a1, 'Tequila', 'usd_por_litro_real'))}: el tequila creció en volumen y además la "
        f"gente pasó a marcas más caras.")
    T["tequila_marcas"] = (
        f"De {q0} a {q1} el tequila casi deja de crecer en litros ({pct(D.f('Tequila', q0, q1, 'Tequila', 'litros'))}), "
        "pero por dentro se mueve: crecen "
        + " y ".join(f"{i} ({r.delta / 1e3:+,.0f} mil L)" for i, r in ganan.iterrows()) + "; caen "
        + " y ".join(f"{i} ({r.delta / 1e3:+,.0f} mil L)" for i, r in pierden.iterrows()) + ". Patrón es de Bacardi desde 2018. "
        + "Por formato, lo que más creció fue " + " y ".join(f"{i} ({r.delta / 1e3:+,.0f} mil L)" for i, r in fq.head(2).iterrows())
        + f"; cayó {fq.index[-1]} ({fq.iloc[-1].delta / 1e3:+,.0f} mil L); por canal, "
        + " y ".join(f"{i.lower()} ({r.delta / 1e3:+,.0f} mil L)" for i, r in cq.head(2).iterrows())
        + f", mientras {cq.index[-1].lower()} cayó ({cq.iloc[-1].delta / 1e3:+,.0f} mil L).")
    T["lecciones"] = [
        f"<b>El problema de Bacardi es la venta en las tiendas de siempre, no la distribución.</b> En las "
        f"{int(lb.tiendas_continuas):,} tiendas que compraban ron en {a0} y en {a1}, Bacardi cayó {mag(lb.cambio_continuas_pct)} en "
        f"litros y Malibu creció {mag(lm.cambio_continuas_pct)}. Alerta reciente: la cobertura de Bacardi bajó de "
        f"{sb.loc[2021, 'cobertura'] * 100:.0f}% de las tiendas de ron en 2021 a {sb.loc[a1, 'cobertura'] * 100:.0f}% en {a1}.",
        f"<b>Malibu creció con saborizado, en 750 ml y 1.75 L, y sin subir su precio real.</b> Bacardi también vende "
        f"saborizado ({sab.loc[a1] / 1e3:,.0f} mil L en {a1}), pero esa línea le cayó {mag((sab.loc[a1] / sab.loc[2021] - 1) * 100)} "
        f"desde 2021.",
        "<b>En tequila el crecimiento fue premium:</b> marcas caras (Don Julio), marcas de celebridades (Casamigos, que Diageo "
        "compró en 2017, y Teremana, lanzada en 2020) y más precio por litro por la mezcla. "
        "Bacardi ya tiene Patrón, que perdió litros desde 2021: es palanca de la empresa, no del ron Bacardi.",
        "<b>Un relanzamiento no basta.</b> Bacardí Spiced se relanzó en 2020 y su especiado en Iowa siguió bajando.",
        f"<b>Las dos tendencias ya se frenaron.</b> Malibu cae {mag(tm[-1].crecimiento_anual_pct)} al año desde {tm[-1].desde} "
        f"y el tequila cayó en {a1}. De {ult.loc['Tequila', 'periodo']}, en litros: tequila "
        f"{pct(ult.loc['Tequila', 'cambio_litros_pct'])}, Malibu {pct(ult.loc['Malibu', 'cambio_litros_pct'])} y Bacardi "
        f"{pct(ult.loc['Bacardi', 'cambio_litros_pct'])}.",
    ]
    return T


CSS = """<style>body{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1150px;margin:2rem auto;
padding:0 1rem;line-height:1.5}h1{font-size:1.7rem}h2{margin-top:2.2rem;border-bottom:1px solid #e6e6e6;padding-bottom:.3rem}
table.t{border-collapse:collapse;font-size:.85rem;margin:.4rem 0 1rem}table.t th,table.t td{border-bottom:1px solid #e6e6e6;
padding:.3rem .55rem;text-align:left;vertical-align:top}table.t th{background:#f6f6f4}.cap{margin-bottom:.2rem}
.nota{color:#666;font-size:.85rem;margin-top:.2rem}.caja{background:#f6f8fb;border-left:4px solid #257de0;padding:.6rem 1rem}
li{margin:.3rem 0}</style>"""


def main():
    D = Datos(leer())
    T = textos(D)
    a0, a1 = D.anios[0], D.anios[-1]
    partes = [
        "<h1>Parte 4. Qué movió las tendencias: Malibu y el tequila</h1>",
        f"<p class='nota'>Iowa Liquor Sales, años completos {a0}–{a1}. Sale de <code>src/f_tendencias/</code>. "
        "Los números del texto se calculan de <code>reports/f_*.csv</code>.</p>",
        "<div class='caja'><b>Resumen.</b><ul>" + "".join(
            f"<li>{x}</li>" for x in [T["malibu"], T["bacardi_vs"], T["tequila"], T["lecciones"][0]]) + "</ul></div>",
        "<h2>1. Cómo se leyó</h2>",
        "<p><b>Año de quiebre.</b> Para cada serie anual se ajusta una regresión lineal por tramos sobre el logaritmo "
        "(la recta puede cambiar de pendiente en 0, 1 o 2 años, sin saltos). El número y el año de los quiebres se eligen por "
        "BIC, que castiga cada quiebre extra. Cada tramo tiene al menos 3 años. La pendiente de cada tramo es su crecimiento "
        "anual. Con 14 puntos los años de quiebre son aproximados: por eso se listan las alternativas casi igual de buenas "
        "(BIC a menos de 2).</p>",
        f"<p>{texto_calibracion(D)}</p>",
        "<p><b>Por dónde llegó el crecimiento.</b> En cada tramo (los de litros) el cambio se parte en factores que se "
        "multiplican, así que sus logaritmos suman exacto: venta = litros × precio por litro; precio = precio dentro de cada "
        "marca o formato × mezcla; litros = tiendas que compran ron × cobertura × litros por tienda. Como las tiendas nuevas "
        "son más chicas, el cambio en litros también se parte por tienda: tiendas que compran ron los dos años (continuas), "
        "nuevas y las que salen. Además, el cambio en litros se reparte por formato, canal y marca.</p>",
        "<p><b>Límite.</b> Son cuentas contables: dicen cuándo y por dónde cambió la serie, no por qué. El porqué se busca en "
        "fuentes externas (sección 5). La tabla por tienda solo trae ron, así que el tequila no tiene la cuenta por tiendas. "
        "Los dólares son corrientes; el precio real usa el CPI de EE. UU.</p>",
        "<h2>2. ¿En qué año cambió la tendencia?</h2>",
        figura(fig_quiebres(D), "4.1", "Litros por año (puntos) y regresión por tramos elegida por BIC (línea); "
               "las líneas punteadas marcan los quiebres", js=True),
        tabla(tabla_quiebres(D), "4.1", "Quiebres y crecimiento anual por tramo, en dólares y en litros",
              "Mejora de BIC: cuánto baja el BIC contra la recta sin quiebres (más de 10 es evidencia fuerte). "
              "Los quiebres de 2021 coinciden con el pico de la pandemia."),
        "<h2>3. Malibu: le ganó litros a las demás marcas en las mismas tiendas</h2>",
        f"<p>{T['malibu']}</p><p>{T['bacardi_vs']}</p><p>{T['malibu_formatos']}</p>",
        tabla(tabla_continuas(D, "Malibu"), "4.2", "Cambio en litros por tienda: continuas, nuevas y las que salen, "
              "en los tramos de Malibu", "Continuas: compran ron el año inicial y el final del tramo. Cambio total = "
              "continuas + nuevas + lo que se fue."),
        figura(fig_por_tienda(D), "4.2", "Tiendas y litros por tienda de Malibu, Bacardi, Captain Morgan y todo el ron"),
        tabla(tabla_factores(D, "Malibu"), "4.3", "Malibu contra Bacardi, Captain Morgan y el ron en los tramos de Malibu "
              "(cambio en %)", "Los factores con «·» se multiplican: litros = tiendas que compran ron × cobertura × litros "
              "por tienda; precio = precio dentro × mezcla de formatos."),
        tabla(tabla_contribuciones(D, "Malibu", "formato"), "4.4", "Malibu: de qué formatos vino el cambio en litros"),
        tabla(tabla_contribuciones(D, "Malibu", "canal"), "4.5", "Malibu: de qué canales vino el cambio en litros"),
        "<h2>4. Tequila: más volumen y marcas más caras</h2>",
        f"<p>{T['tequila']}</p><p>{T['tequila_marcas']}</p>",
        figura(fig_precio_tequila(D), "4.3", f"Precio por litro en dólares corrientes y en dólares de {a1}"),
        figura(fig_marcas_tequila(D), "4.4", "Tequila: cambio en litros por marca en cada tramo"),
        tabla(tabla_factores(D, "Tequila"), "4.6", "Tequila contra Bacardi y el ron en los tramos del tequila (cambio en %)",
              "El tequila no tiene la cuenta por tiendas: la tabla por tienda solo trae ron."),
        tabla(pd.concat([tabla_contribuciones(D, "Tequila", d).assign(Dimensión=d) for d in ["formato", "canal"]]),
              "4.7", "Tequila: de qué formatos y canales vino el cambio en litros"),
        "<h2>5. Lo que dicen las fuentes externas</h2>",
        tabla_fuentes(),
        "<h2>6. Qué le dice esto a Bacardi (insumo de la parte 5)</h2>",
        "<ul>" + "".join(f"<li>{x}</li>" for x in T["lecciones"]) + "</ul>",
        "<h2>7. Limitaciones</h2><ul>"
        "<li>Es venta del estado a las tiendas (<i>sell-in</i>), no al consumidor, y solo de Iowa.</li>"
        "<li>14 años por serie: los años de quiebre son aproximados y la pandemia cae dentro de un tramo.</li>"
        "<li>Las cuentas dicen por dónde llegó el cambio, no la causa. Las fuentes externas dan contexto, no prueban causalidad.</li>"
        "<li>Sin datos de precios al consumidor, promociones ni publicidad.</li></ul>",
        "<h2>Anexo. Calibración de la penalización por quiebre</h2>",
        tabla(D.d["calibracion"].rename(columns={
            "ruido": "Ruido (desv. estándar del log)", "params_por_quiebre": "Parámetros por quiebre",
            "falsos_pct": "% de rectas con quiebre falso", "exacto_pct": "% con los quiebres exactos",
            "cerca_pct": "% con los quiebres a ±1 año"}).round(1), "4.9",
              "Simulación: 300 series por fila, semilla fija (42)",
              "Series de 14 años. Rectas: crecimiento de 2% anual. Con quiebre: −3%, +8% y −5% al año, con quiebres en "
              "2014 y 2020."),
    ]
    SALIDA.write_text("<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
                      "<title>Parte 4. Qué movió las tendencias</title>" + CSS + "</head><body>"
                      + "\n".join(partes) + "</body></html>", encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
    for k in ["malibu", "bacardi_vs", "malibu_formatos", "tequila", "tequila_marcas"]:
        print("-", T[k].replace("<b>", "").replace("</b>", ""))
    for x in T["lecciones"]:
        print("*", x.replace("<b>", "").replace("</b>", ""))


if __name__ == "__main__":
    main()
