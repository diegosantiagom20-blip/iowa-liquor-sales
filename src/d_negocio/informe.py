"""Parte 5. Informe de oportunidad y acciones para Bacardi -> reports/d_negocio.html

Lee los CSV de acciones.py (reports/d_*.csv), la tabla de tiendas continuas de la parte 4
(reports/f_tiendas_continuas.csv) y, para la evidencia de cada acción, data/iowa_mensual_marca.parquet.
No ajusta nada: los textos con números se calculan aquí. Tablas y figuras numeradas 5.x.

Uso: python src/d_negocio/informe.py   (después de acciones.py)
"""
import html
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from acciones import ACCIONES, SUPUESTOS, VARIACION, cargar

RAIZ = Path(__file__).resolve().parents[2]
REP = RAIZ / "reports"
SALIDA = REP / "d_negocio.html"
TEXTO_2 = "#666666"
COLOR = {"saborizado": "#f47230", "1.75 L": "#257de0", "conveniencia": "#00b894", "especiado": "#8e5bd6"}
ESTILO = dict(template="plotly_white", font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"))
NOMBRE_SUPUESTO = {"efectividad": "Efectividad: parte de la meta que se logra en 2029",
                   "recargo_estado": "Recargo del estado sobre el costo del proveedor",
                   "margen_bacardi": "Margen de contribución de Bacardi sobre su venta al estado"}
FUENTE_SUPUESTO = {
    "efectividad": "Supuesto. No hay datos de campañas ni de gasto comercial.",
    "recargo_estado": "Iowa Code § 123.24: el recargo puede llegar a 50% del costo y no pasar de 50% en promedio "
                      "(<a href='https://www.legis.iowa.gov/docs/code/123.24.pdf'>legis.iowa.gov</a>). Se usa el tope.",
    "margen_bacardi": "Supuesto. Bacardi es privada y no publica márgenes por marca.",
}
CASOS = {"brecha baja": "Brecha −50%", "brecha alta": "Brecha +50%",
         "efectividad baja": "Efectividad −50%", "efectividad alta": "Efectividad +50%",
         "margen_bacardi baja": "Margen −50%", "margen_bacardi alta": "Margen +50%",
         "segmento li_80": "Segmento: límite inferior al 80%", "segmento ls_80": "Segmento: límite superior al 80%",
         "segmento escenario reciente": "Segmento: escenario de tendencia reciente"}


def usd(x):
    return f"${x / 1e6:,.2f} M" if abs(x) >= 1e6 else f"${x / 1e3:,.0f} mil"


def lit(x):
    return f"{x / 1e3:,.1f} mil L"


def minus(s):
    return s[0].lower() + s[1:]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def tabla(df, numero, titulo, nota="", escape=True):
    cuerpo = df.to_html(index=False, escape=escape, border=0, classes="t", na_rep="—")
    return (f"<p class='cap'><b>Tabla {numero}.</b> {html.escape(titulo)}</p>{cuerpo}"
            + (f"<p class='nota'>{nota}</p>" if nota else ""))


def figura(fig, numero, titulo, nota="", js=False):
    cuerpo = fig.to_html(full_html=False, include_plotlyjs="cdn" if js else False)
    return (f"<p class='cap'><b>Figura {numero}.</b> {html.escape(titulo)}</p>{cuerpo}"
            + (f"<p class='nota'>{nota}</p>" if nota else ""))


def leer():
    d = {n: pd.read_csv(REP / f"d_{n}.csv") for n in ["acciones", "sensibilidad", "contexto", "supuestos"]}
    d["acciones"] = d["acciones"].set_index("accion")
    d["contexto"] = d["contexto"].set_index("variable")
    tc = REP / "f_tiendas_continuas.csv"
    d["continuas"] = pd.read_csv(tc) if tc.exists() else None
    return d


# ---------- evidencia de la parte 4 y del dato ----------
def evidencia(d):
    """Una frase por acción, calculada del dato: qué apoya o qué frena la acción."""
    ron, _, a1 = cargar()
    lit_ = lambda f, a: ron.loc[f & (ron["anio"] == a), "litros"].sum()
    bac = ron["marca"] == "Bacardi"
    esp, sab = ron["segmento_ron"] == "Especiado", ron["segmento_ron"] == "Saborizado"
    conv, f175 = ron["canal"] == "Conveniencia / gasolinera", ron["formato"] == "1.75 L o más"
    cm = ron["marca"] == "Captain Morgan"
    mal = ron["marca"] == "Malibu"
    a0 = int(ron["anio"].min())
    ev = {}
    ev["especiado"] = (
        f"Captain Morgan tiene {lit_(esp & cm, a1) / lit_(esp, a1) * 100:.0f}% de los litros del especiado. "
        f"Bacardí Spiced se relanzó en EE. UU. en 2020 (parte 4) y en Iowa los litros del especiado de Bacardi pasaron "
        f"de {lit(lit_(esp & bac, 2020))} en 2020 a {lit(lit_(esp & bac, a1))} en {a1}: el último intento no despegó.")
    texto_continuas = ""
    tc = d["continuas"]
    if tc is not None:
        r = tc[(tc.caso == "Malibu") & (tc.serie == "Malibu")]
        r = r[r.hasta - r.desde < 13].sort_values("cambio_continuas_pct").iloc[-1]
        rb = tc[(tc.caso == "Malibu") & (tc.serie == "Bacardi") & (tc.desde == r.desde) & (tc.hasta == r.hasta)].iloc[0]
        texto_continuas = (f" La parte 4 muestra que la línea premia al que la trabaja: de {r.desde} a {r.hasta}, en las "
                           f"tiendas que ya compraban ron, Malibu creció {r.cambio_continuas_pct:.0f}% en litros y Bacardi "
                           f"cambió {rb.cambio_continuas_pct:+.0f}%.")
    ev["saborizado"] = (
        f"El saborizado de Bacardi cayó {(1 - lit_(sab & bac, a1) / lit_(sab & bac, 2021)) * 100:.0f}% en litros de 2021 "
        f"a {a1}, mientras Malibu pasó de {lit_(sab & mal, 2019) / lit_(sab, 2019) * 100:.0f}% a "
        f"{lit_(sab & mal, a1) / lit_(sab, a1) * 100:.0f}% de la línea.{texto_continuas} Es recuperar algo que Bacardi ya tuvo.")
    ev["conveniencia"] = (
        f"El ron en conveniencia creció {(lit_(conv, a1) / lit_(conv, a0) - 1) * 100:.0f}% en litros de {a0} a {a1}, pero "
        f"cayó {(1 - lit_(conv, a1) / lit_(conv, 2021)) * 100:.0f}% desde 2021, como el resto del ron. La participación "
        f"de Bacardi ahí bajó de {lit_(conv & bac, a0) / lit_(conv, a0) * 100:.1f}% en {a0} a "
        f"{lit_(conv & bac, a1) / lit_(conv, a1) * 100:.1f}% en {a1}.")
    texto_malibu = ""
    fc = REP / "f_contribuciones.csv"
    if fc.exists():
        c = pd.read_csv(fc)
        c = c[(c.caso == "Malibu") & (c.dimension == "formato") & (c.categoria == "1.75 L o más")
              & (c.variable == "litros") & (c.delta > 0) & (c.hasta - c.desde < 13)]
        if len(c):
            r = c.sort_values("delta").iloc[-1]
            texto_malibu = (f" En la parte 4, el 1.75 L explicó {r.parte_pct:.0f}% del crecimiento en litros de Malibu "
                            f"de {r.desde} a {r.hasta}.")
    ev["1.75 L"] = (
        f"La botella de 1.75 L es {lit_(f175, a1) / ron.loc[ron['anio'] == a1, 'litros'].sum() * 100:.0f}% de los litros "
        f"del ron en {a1} y {lit_(f175 & bac, a1) / lit_(bac, a1) * 100:.0f}% de los de Bacardi.{texto_malibu}")
    return ev


# ---------- tablas ----------
def tabla_acciones(d):
    a = d["acciones"]
    filas = []
    for k, r in a.iterrows():
        filas.append({
            "Acción": r["nombre"], "Comparable (meta)": r["comparable"],
            "Bacardi hoy → meta (litros)": f"{pct(r.actual_litros)} → {pct(r.meta_litros)}",
            "Bacardi hoy → meta (dólares)": f"{pct(r.actual_venta_usd)} → {pct(r.meta_venta_usd)}",
            "Segmento en 2029": f"{usd(r.segmento_venta_usd)}; {lit(r.segmento_litros)}",
            "Valor de la meta en 2029": f"{usd(r.valor_meta_venta_usd)}; {lit(r.valor_meta_litros)}",
            "Valor esperado (efectividad)": f"{usd(r.valor_esperado_venta_usd)}; {lit(r.valor_esperado_litros)}",
            "% de la venta de Bacardi 2029": f"{r.pct_base_venta_usd:.1f}%",
            "Gasto máximo anual que se paga": usd(r.gasto_maximo)})
    return pd.DataFrame(filas)


def tabla_supuestos(d):
    s = d["supuestos"].set_index("supuesto")["valor"]
    return pd.DataFrame([{"Supuesto": NOMBRE_SUPUESTO[k], "Valor": f"{v:.0%}",
                          "Rango en la sensibilidad": f"{v * (1 - VARIACION):.0%} a {v * (1 + VARIACION):.0%}"
                          if k != "recargo_estado" else "fijo (tope de la ley)",
                          "Fuente": FUENTE_SUPUESTO[k]} for k, v in s.items()])


def tabla_sensibilidad(d):
    s = d["sensibilidad"]
    p = s.pivot_table(index="caso", columns="accion", values="gasto_maximo")
    o = s.pivot_table(index="caso", columns="accion", values="orden")
    orden = ["Central"] + list(CASOS)
    filas = []
    for c in orden:
        fila = {"Caso": CASOS.get(c, "Central")}
        for k in d["acciones"].index:
            fila[ACCIONES[k]["nombre"]] = f"{usd(p.loc[c, k])} (#{int(o.loc[c, k])})"
        filas.append(fila)
    return pd.DataFrame(filas)


# ---------- figuras ----------
def fig_acciones(d):
    a = d["acciones"].sort_values("valor_esperado_venta_usd")
    s = d["sensibilidad"]
    rango = s.groupby("accion")["valor_esperado_venta_usd"].agg(["min", "max"])
    fig = go.Figure()
    for k, r in a.iterrows():
        fig.add_bar(y=[r["nombre"]], x=[r.valor_esperado_venta_usd / 1e3], orientation="h", marker_color=COLOR[k],
                    showlegend=False, error_x=dict(type="data", symmetric=False,
                                                   array=[(rango.loc[k, "max"] - r.valor_esperado_venta_usd) / 1e3],
                                                   arrayminus=[(r.valor_esperado_venta_usd - rango.loc[k, "min"]) / 1e3],
                                                   color="#999999"))
    fig.update_layout(**ESTILO, height=300, xaxis_title="venta adicional en 2029, miles de dólares (precio del estado)",
                      margin=dict(l=230, r=20, t=10, b=50))
    return fig


def fig_puente(d):
    """De Bacardi 2025 a Bacardi 2029: la caída proyectada y lo que agregaría cada acción por separado."""
    c = d["contexto"].loc["venta_usd"]
    a = d["acciones"].sort_values("valor_esperado_venta_usd", ascending=False)
    x = [f"Bacardi {int(c.anio_base)}", f"Cambio proyectado a {int(c.anio_meta)}", f"Bacardi {int(c.anio_meta)} (parte 3)"]
    y = [c.bacardi_base / 1e6, (c.bacardi_meta - c.bacardi_base) / 1e6, c.bacardi_meta / 1e6]
    medida = ["absolute", "relative", "total"]
    fig = go.Figure(go.Waterfall(x=x, y=y, measure=medida, decreasing=dict(marker_color="#e34948"),
                                 totals=dict(marker_color="#257de0"), increasing=dict(marker_color="#00b894"),
                                 text=[f"{v:,.2f}" for v in y], textposition="outside", showlegend=False))
    for k, r in a.iterrows():
        fig.add_bar(x=[f"+ {minus(r['nombre'])}"], y=[r.valor_esperado_venta_usd / 1e6], marker_color=COLOR[k],
                    text=[f"+{r.valor_esperado_venta_usd / 1e6:,.2f}"], textposition="outside", showlegend=False)
    fig.update_layout(**ESTILO, height=380, yaxis_title="millones de dólares (precio del estado)",
                      margin=dict(l=60, r=20, t=20, b=80))
    return fig


# ---------- textos ----------
def textos(d):
    a = d["acciones"]
    c, cl = d["contexto"].loc["venta_usd"], d["contexto"].loc["litros"]
    a0, a1 = int(c.anio_base), int(c.anio_meta)
    orden_usd = a.sort_values("valor_esperado_venta_usd", ascending=False)
    orden_l = a.sort_values("valor_esperado_litros", ascending=False)
    s = d["sensibilidad"]
    estable = s.groupby("accion")["orden"].nunique().max() == 1
    caida = c.bacardi_base - c.bacardi_meta
    mayor, menor = orden_usd.iloc[0], orden_usd.iloc[-1]
    T = {}
    T["partida"] = (
        f"Según la parte 3 (escenario central), Bacardi pasa de {usd(c.bacardi_base)} en {a0} a {usd(c.bacardi_meta)} "
        f"en {a1} ({c.cambio_pct:+.1f}%; intervalo de 80%: {usd(c.bacardi_li_80)} a {usd(c.bacardi_ls_80)}). En litros, "
        f"de {lit(cl.bacardi_base)} a {lit(cl.bacardi_meta)} ({cl.cambio_pct:+.1f}%). Sin hacer nada, pierde "
        f"{usd(caida)} al año de venta del estado.")
    T["tamano"] = (
        f"Cada acción vale, con {SUPUESTOS['efectividad']:.0%} de efectividad, entre {usd(menor.valor_esperado_venta_usd)} y "
        f"{usd(mayor.valor_esperado_venta_usd)} de venta adicional en {a1}, o sea {menor.pct_base_venta_usd:.1f}% a "
        f"{mayor.pct_base_venta_usd:.1f}% de la venta de Bacardi. La más grande, sola, cubre "
        f"{mayor.valor_esperado_venta_usd / caida * 100:.0f}% de la caída proyectada. Para Bacardi eso es un gasto máximo "
        f"de {usd(menor.gasto_maximo)} a {usd(mayor.gasto_maximo)} al año por acción: si la acción cuesta más, no se paga.")
    T["orden"] = (
        "En dólares el orden es " + ", ".join(minus(r["nombre"]) for _, r in orden_usd.iterrows()) + ". "
        + ("No cambia en ningún caso de la sensibilidad, porque los supuestos mueven a todas las acciones en la misma "
           "proporción y el intervalo de la parte 3 no alcanza para voltearlo. " if estable else
           "Cambia en algunos casos de la sensibilidad (Tabla 5.3). ")
        + "En litros el orden es " + ", ".join(minus(r["nombre"]) for _, r in orden_l.iterrows())
        + ": el especiado pesa más en litros porque su comparable (Calypso) es una marca barata.")
    return T


def recomendacion(d, ev):
    a = d["acciones"]
    cl = d["contexto"].loc["litros"]
    brecha = a["brecha_litros"] * 100
    sab, f175, conv, esp = (a.loc[k] for k in ["saborizado", "1.75 L", "conveniencia", "especiado"])
    return [
        f"<b>1. Recuperar el saborizado, en 750 ml y 1.75 L.</b> Es la acción que más vale en dólares "
        f"({usd(sab.valor_esperado_venta_usd)} en 2029 con {SUPUESTOS['efectividad']:.0%} de efectividad) y la de meta más "
        f"creíble: es la participación que Bacardi ya tenía en 2019 ({pct(sab.meta_litros)} contra {pct(sab.actual_litros)} "
        "hoy). La parte 4 muestra que en esa línea sí se gana anaquel en las tiendas de siempre. Hacerla en 1.75 L junta "
        "la primera y la segunda acción.",
        f"<b>2. Cerrar la brecha en 1.75 L.</b> Vale {usd(f175.valor_esperado_venta_usd)} y es el formato más grande del ron; "
        f"Bacardi tiene {pct(f175.actual_litros)} ahí contra {pct(f175.meta_litros)} en el resto.",
        f"<b>3. Conveniencia, sin contar con que el canal crezca.</b> Vale {usd(conv.valor_esperado_venta_usd)}. El canal "
        "creció a largo plazo pero cae desde 2021: la meta es participación, no volumen del canal.",
        f"<b>4. No apostar al especiado.</b> Es la que menos vale en dólares ({usd(esp.valor_esperado_venta_usd)}), compite "
        "contra Captain Morgan y el relanzamiento de 2020 no despegó. En litros sí suma, pero a precio bajo.",
        f"<b>Lo que no cambia:</b> son ajustes de participación de {brecha.min():.0f} a {brecha.max():.0f} puntos en "
        f"litros. Ninguna acción, sola, revierte la caída proyectada de Bacardi ({cl.cambio_pct:+.1f}% en litros a "
        f"{int(cl.anio_meta)}), y sus valores no se suman porque se traslapan. Patrón (tequila), que también es de "
        "Bacardi, queda fuera de este análisis.",
    ]


CSS = """<style>body{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1150px;margin:2rem auto;
padding:0 1rem;line-height:1.5}h1{font-size:1.7rem}h2{margin-top:2.2rem;border-bottom:1px solid #e6e6e6;padding-bottom:.3rem}
table.t{border-collapse:collapse;font-size:.85rem;margin:.4rem 0 1rem}table.t th,table.t td{border-bottom:1px solid #e6e6e6;
padding:.3rem .55rem;text-align:left;vertical-align:top}table.t th{background:#f6f6f4}.cap{margin-bottom:.2rem}
.nota{color:#666;font-size:.85rem;margin-top:.2rem}.caja{background:#f6f8fb;border-left:4px solid #257de0;padding:.6rem 1rem}
li{margin:.3rem 0}</style>"""


def main():
    d = leer()
    T = textos(d)
    ev = evidencia(d)
    rec = recomendacion(d, ev)
    c = d["contexto"].loc["venta_usd"]
    a0, a1 = int(c.anio_base), int(c.anio_meta)
    ev_tabla = pd.DataFrame([{"Acción": ACCIONES[k]["nombre"], "Qué dice el dato": ev[k]} for k in ACCIONES])
    partes = [
        "<h1>Parte 5. Oportunidad y acciones para Bacardi</h1>",
        f"<p class='nota'>Valor en {a1} de cuatro acciones, cada una con un comparable del propio dato. Sale de "
        "<code>src/d_negocio/</code>; los números del texto se calculan de <code>reports/d_*.csv</code>.</p>",
        "<div class='caja'><b>Resumen.</b><ul>"
        + "".join(f"<li>{x}</li>" for x in [T["partida"], T["tamano"], rec[0], rec[-1]]) + "</ul></div>",
        "<h2>1. Punto de partida</h2>", f"<p>{T['partida']}</p>",
        figura(fig_puente(d), "5.1", f"Bacardi de {a0} a {a1} (parte 3, central) y lo que agregaría cada acción por "
               "separado (valor esperado)", "Las barras de las acciones no se apilan: se traslapan entre sí.", js=True),
        "<h2>2. Cómo se valora cada acción</h2>",
        f"<p><b>Meta.</b> Cada acción tiene una meta de participación de Bacardi en su segmento que ya se vio en el dato: "
        f"una marca que entró a la línea, la participación que Bacardi tuvo antes o la que tiene en el resto del ron. "
        f"<b>Valor de la meta</b> = (meta − participación de Bacardi en {a0}) × tamaño del segmento en {a1}. El tamaño "
        f"sale de la parte 3 (escenario central). La conveniencia no está proyectada: se usa el ron proyectado por la "
        f"parte del ron que se vendió en ese canal en {a0} (supuesto).</p>",
        "<p><b>De la venta a lo que gana Bacardi.</b> Los dólares del dato son el precio del estado a las tiendas. Lo que "
        "le llega a Bacardi es esa venta entre 1 + el recargo del estado, y lo que gana es eso por su margen. Esa "
        "contribución es el <b>gasto máximo anual</b> que la acción puede costar y aun así pagarse. No se inventa un costo: "
        "no hay datos de gasto comercial.</p>",
        f"<p><b>Supuesto de fondo.</b> Sin la acción, Bacardi conserva su participación de {a0} en cada segmento. Las "
        "acciones se traslapan (un saborizado de 1.75 L vendido en una gasolinera cuenta en tres), así que sus valores no "
        "se suman.</p>",
        tabla(tabla_supuestos(d), "5.1", "Supuestos y su fuente", escape=False),
        "<h2>3. Las cuatro acciones</h2>", f"<p>{T['tamano']}</p><p>{T['orden']}</p>",
        tabla(tabla_acciones(d), "5.2", f"Valor de cada acción en {a1} (dólares a precio del estado y litros)",
              "Participaciones: de Bacardi en el ron del segmento. Valor esperado = valor de la meta × efectividad. "
              "Gasto máximo = valor esperado en dólares ÷ (1 + recargo) × margen."),
        figura(fig_acciones(d), "5.2", f"Venta adicional esperada en {a1} por acción, con el rango de la sensibilidad"),
        "<h2>4. Sensibilidad</h2>",
        f"<p>Se mueve un factor a la vez: la efectividad, el margen y la brecha ±{VARIACION:.0%}; el tamaño del segmento, "
        "a los límites del intervalo de 80% de la parte 3 y a su escenario de tendencia reciente. Entre paréntesis, el "
        "lugar de la acción en ese caso.</p>",
        tabla(tabla_sensibilidad(d), "5.3", "Gasto máximo anual que se paga, por caso"),
        "<h2>5. Lo que dice el dato de cada acción</h2>",
        tabla(ev_tabla, "5.4", "Evidencia del dato y de la parte 4"),
        "<h2>6. Recomendación</h2>", "<ol style='list-style:none;padding-left:0'>"
        + "".join(f"<li>{x}</li>" for x in rec) + "</ol>",
        "<h2>7. Limitaciones</h2><ul>"
        "<li>Las metas son comparables del dato, no pruebas de que la acción funcione: lo que funcionó para otra marca o "
        "en otro momento puede no repetirse.</li>"
        "<li>La efectividad y el margen son supuestos. La sensibilidad muestra cuánto pesan, no cuál es el valor correcto.</li>"
        "<li>Es venta del estado a las tiendas (<i>sell-in</i>), solo de Iowa, sin bares ni restaurantes.</li>"
        f"<li>El tamaño de los segmentos en {a1} hereda la incertidumbre de la parte 3; la conveniencia, además, supone "
        "que el canal conserva su parte del ron.</li>"
        "<li>Las acciones se traslapan y no se suman.</li></ul>",
    ]
    SALIDA.write_text("<!DOCTYPE html><html lang='es'><head><meta charset='utf-8'>"
                      "<title>Parte 5. Oportunidad y acciones para Bacardi</title>" + CSS + "</head><body>"
                      + "\n".join(partes) + "</body></html>", encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
    for k in ["partida", "tamano", "orden"]:
        print("-", T[k])
    for k, x in ev.items():
        print(f"[{k}]", x)
    for x in rec:
        print("*", x.replace("<b>", "").replace("</b>", ""))


if __name__ == "__main__":
    main()
