"""Reporte escrito del proyecto final (15 secciones) -> reports/reporte_final.html

Arma el reporte que se entrega al profesor. No entrena nada: lee las tablas que dejan las
partes 1 a 5 y los datos de data/, y escribe cada cifra desde ahí, para que el reporte coincida
con lo que produce el código.

Entradas:
- data/iowa_mensual_marca.parquet, data/iowa_mensual_tienda_ron.parquet, data/cpi_fred.csv
- data/proyecciones_2029.parquet (parte 3, Ramsés) y data/proyecciones_2029_ron.parquet (parte 3, ron)
- reports/e_*.csv (validación y comparación de modelos de la parte 3)
- reports/f_*.csv (parte 4) y reports/d_*.csv (parte 5)

Uso, desde la raíz del repo (después de correr las partes 3 a 5):
    python src/reporte/reporte.py
"""
import html
import io
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
DATA, REP = RAIZ / "data", RAIZ / "reports"
SALIDA = REP / "reporte_final.html"

# ------------------------------------------------------------------ portada
TITULO = "¿Hacia dónde va el ron Bacardi en Iowa?"
SUBTITULO = ("Proyecciones a 2029 con aprendizaje de máquina, qué movió las tendencias del mercado "
             "y qué acciones le convienen a la marca")
INTEGRANTES = ["Carlos Iván Aguirre Martínez", "Mauricio Ramsés Naranjo Hernández", "Miranda Ramírez García",
               "Diego Santiago Muñoz"]  # por apellido
CURSO = "Aprendizaje de máquina – estadístico"
PROFESOR = "Prof. Braulio Piña Amaros"
INSTITUCION = "Instituto Tecnológico Autónomo de México (ITAM)"
SEMESTRE = "Semestre agosto–diciembre de 2026"
FECHA = "13 de diciembre de 2026"
REPO = "https://github.com/diegosantiagom20-blip/iowa-liquor-sales"
FILAS_DATO_COMPLETO = 35_287_710  # data/DICCIONARIO.md: líneas de factura después de quitar duplicados

# ------------------------------------------------------------------ estilo de las figuras
# Paleta categórica de referencia (orden fijo; skill de visualización): se asigna por entidad.
AZUL, NARANJA, AQUA, AMARILLO, MAGENTA, VERDE = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
ROJO = "#ec4647"
TXT, TXT2, REJILLA, GRIS = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.edgecolor": GRIS, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": REJILLA,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "svg.fonttype": "none", "svg.hashsalt": "iowa-reporte",
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False,
})
MENOS = "−"


# ------------------------------------------------------------------ formatos
def num(x, d=1):
    """Número con separador de miles y d decimales; signo menos tipográfico."""
    return f"{x:,.{d}f}".replace("-", MENOS)


def pct(x, d=1, signo=True):
    if round(x, d) == 0:
        return f"{0:.{d}f}%"
    s = f"{x:+,.{d}f}%" if signo else f"{x:,.{d}f}%"
    return s.replace("-", MENOS)


def pa(x, d=1):
    """Porcentaje sin signo, para frases con verbo de dirección («cayó 26%»)."""
    return pct(abs(x), d, False)


def usd_m(x, d=2):
    return f"${x / 1e6:,.{d}f} M".replace("-", MENOS)


def miles(x, d=0):
    return f"{x / 1e3:,.{d}f} mil".replace("-", MENOS)


def esc(s):
    return html.escape(str(s))


# ------------------------------------------------------------------ numeración de tablas y figuras
FIGURAS = ["indice", "tiendas", "cascada", "esquema", "temario", "mape_ron", "bacardi", "cambio_2029",
           "continuas", "acciones"]
TABLAS = ["eda", "lineas", "variables_dato", "limpieza", "variables_modelo", "modelos", "criterios", "embudo",
          "desc_mer_usd", "desc_ron_usd", "regla", "desc_mer_l", "desc_ron_l", "proyecciones", "cobertura",
          "metodos_intervalo", "quiebres", "calibracion_bic", "continuas", "acciones",
          # anexos
          "a_litros_proy", "a_pandemia", "a_cobertura_series",
          "a_sensibilidad", "a_scripts"]
F = {k: f"Figura {i + 1}" for i, k in enumerate(FIGURAS)}
T = {k: f"Tabla {i + 1}" for i, k in enumerate(TABLAS)}


def tabla(clave, titulo, encabezado, filas, nota="", alinear=None, destacar=None):
    """Tabla numerada. filas: lista de listas de textos ya formateados (se escapan aquí)."""
    alinear = alinear or (["l"] + ["r"] * (len(encabezado) - 1))
    destacar = destacar or set()
    cab = "".join(f"<th class='{a}'>{esc(c)}</th>" for c, a in zip(encabezado, alinear))
    cuerpo = ""
    for i, fila in enumerate(filas):
        cls = " class='destacada'" if i in destacar else ""
        if len(fila) == 1:  # encabezado de grupo: ocupa toda la fila
            cuerpo += f"<tr class='grupo'><td class='l' colspan='{len(encabezado)}'>{fila[0]}</td></tr>"
            continue
        cuerpo += f"<tr{cls}>" + "".join(f"<td class='{a}'>{c}</td>" for c, a in zip(fila, alinear)) + "</tr>"
    nota_html = f"<p class='nota'>{nota}</p>" if nota else ""
    return (f"<figure class='tabla' id='t-{clave}'><figcaption><b>{T[clave]}.</b> {titulo}</figcaption>"
            f"<table><thead><tr>{cab}</tr></thead><tbody>{cuerpo}</tbody></table>{nota_html}</figure>")


def svg(fig):
    """Figura de matplotlib como SVG en línea, con ancho fluido."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    s = buf.getvalue()
    s = s[s.index("<svg"):]
    return re.sub(r'width="[\d.]+pt" height="[\d.]+pt"', 'width="100%" preserveAspectRatio="xMidYMid meet"',
                  s, count=1)


def figura(clave, fig, titulo, nota=""):
    nota_html = f"<p class='nota'>{nota}</p>" if nota else ""
    return (f"<figure class='figura' id='f-{clave}'>{svg(fig)}"
            f"<figcaption><b>{F[clave]}.</b> {titulo}</figcaption>{nota_html}</figure>")


def separar_etiquetas(ys, minimo):
    """Mueve etiquetas para que no se encimen (en unidades de los datos), respetando el orden."""
    orden = np.argsort(ys)
    pos = np.array(ys, dtype=float)[orden]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + minimo)
    salida = np.empty_like(pos)
    salida[orden] = pos
    return salida


# =================================================================== datos
m = pd.read_parquet(DATA / "iowa_mensual_marca.parquet")
m["mes"] = pd.to_datetime(m["mes"])
m["anio"] = m["mes"].dt.year
t = pd.read_parquet(DATA / "iowa_mensual_tienda_ron.parquet")
t["mes"] = pd.to_datetime(t["mes"])
t["anio"] = t["mes"].dt.year
cpi = pd.read_csv(DATA / "cpi_fred.csv", parse_dates=["observation_date"])
cpi = cpi.groupby(cpi["observation_date"].dt.year)["CPIAUCSL"].mean()

MESES = pd.date_range(m["mes"].min(), m["mes"].max(), freq="MS")
por_anio = pd.Series(MESES.year).value_counts()
ANIOS = sorted(por_anio[por_anio == 12].index)
A0, A1 = ANIOS[0], ANIOS[-1]                          # 2012 y 2025
ULTIMO_MES = MESES[-1]
N_MESES = len(MESES)
LINEAS = ["Blanco", "Especiado", "Saborizado", "Oro / añejo"]
MESES_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
            "octubre", "noviembre", "diciembre"]

completo = m[m["anio"] <= A1]
mercado = completo.groupby("anio")[["venta_usd", "litros", "botellas"]].sum()
fam = completo.groupby(["familia", "anio"])[["venta_usd", "litros"]].sum()
ron = fam.loc["Ron"]
teq = fam.loc["Tequila/Mezcal"]
es_bac = (completo["familia"] == "Ron") & (completo["marca"] == "Bacardi")
bac = completo[es_bac].groupby("anio")[["venta_usd", "litros", "botellas"]].sum()


def cambio(s, a=A0, b=A1):
    return (s.loc[b] / s.loc[a] - 1) * 100


# --- indicadores del EDA
part_ron = ron["venta_usd"] / mercado["venta_usd"] * 100
part_bac = bac["venta_usd"] / ron["venta_usd"] * 100
anio_teq_rebasa = int(next(a for a in ANIOS if teq.loc[a, "venta_usd"] > ron.loc[a, "venta_usd"]))
precio_bac = bac["venta_usd"] / bac["litros"]
resto_ron = ron - bac[["venta_usd", "litros"]]
precio_resto = resto_ron["venta_usd"] / resto_ron["litros"]
inflacion = (cpi.loc[A1] / cpi.loc[A0] - 1) * 100
precio_bac_real = ((precio_bac.loc[A1] / precio_bac.loc[A0]) / (cpi.loc[A1] / cpi.loc[A0]) - 1) * 100

tb = t[(t["grupo_marca"] == "Bacardi") & (t["litros"] > 0) & (t["anio"] <= A1)]
tiendas_bac = tb.groupby("anio")["tienda"].nunique()
venta_tienda_bac = bac["venta_usd"] / tiendas_bac
litros_tienda_bac = bac["litros"] / tiendas_bac

ron_ml = completo[completo["familia"] == "Ron"]
L_ = ron_ml.groupby(["segmento_ron", "anio"])["litros"].sum().unstack("anio").reindex(LINEAS)
B_ = (ron_ml[ron_ml["marca"] == "Bacardi"].groupby(["segmento_ron", "anio"])["litros"].sum()
      .unstack("anio").reindex(LINEAS).fillna(0.0))


def partes_caida(a0, a1=A1):
    """Misma cuenta que el EDA (src/06_eda_exploracion.py): todo el ron, mezcla de líneas y participación."""
    b0, b1 = B_[a0].sum(), B_[a1].sum()
    parejo = b0 * L_[a1].sum() / L_[a0].sum()
    por_linea = (B_[a0] * L_[a1] / L_[a0]).sum()
    return dict(inicio=b0, fin=b1, ron=parejo - b0, mezcla=por_linea - parejo, dentro=b1 - por_linea)


caida = partes_caida(A0)
caida_tot = caida["fin"] - caida["inicio"]
caida_2019 = partes_caida(2019)
bac_blanco = B_.loc["Blanco", A1] / B_[A1].sum() * 100
esp_del_ron = L_.loc["Especiado", A1] / L_[A1].sum() * 100
bac_en_esp = B_.loc["Especiado", A1] / L_.loc["Especiado", A1] * 100

conv = ron_ml[ron_ml["canal"] == "Conveniencia / gasolinera"].groupby("anio")["litros"].sum()
conv_bac = ron_ml[(ron_ml["canal"] == "Conveniencia / gasolinera") & (ron_ml["marca"] == "Bacardi")] \
    .groupby("anio")["litros"].sum()
minis_mercado = (completo[completo["formato"] == "Mini (≤100 ml)"].groupby("anio")["botellas"].sum()
                 / mercado["botellas"] * 100)
minis_bac = (completo[es_bac & (completo["formato"] == "Mini (≤100 ml)")].groupby("anio")["botellas"].sum()
             / bac["botellas"] * 100)
mensual_mercado = m.groupby("mes")["venta_usd"].sum()
dic = mensual_mercado[mensual_mercado.index.year == A1]
dic_ratio = dic[dic.index.month == 12].iloc[0] / dic.mean()

# --- parte 3: proyecciones
p_mer = pd.read_parquet(DATA / "proyecciones_2029.parquet")
p_ron = pd.read_parquet(DATA / "proyecciones_2029_ron.parquet")
anual_usd = pd.read_csv(REP / "e_proyecciones_anual_venta_usd.csv")
anual_l = pd.read_csv(REP / "e_proyecciones_anual_litros.csv")
ron_proy = pd.read_csv(REP / "e_ron_proyecciones.csv")
NOMBRE_MER = {"mercado": "Mercado de destilados", "tequila": "Tequila / mezcal", "whisky": "Whisky",
              "vodka": "Vodka"}


def real_2025(variable):
    """Real de 2025 de las 17 series (4 de Ramsés y 13 del ron)."""
    a = anual_usd if variable == "venta_usd" else anual_l
    r1 = a[(a["anio"] == A1) & (a["escenario"] == "real")].set_index("serie")["valor"]
    r2 = ron_proy[ron_proy["variable"] == variable].drop_duplicates("serie").set_index("serie")["real_2025"]
    return pd.concat([r1, r2])


def proy(variable, escenario, anio=2029):
    d = pd.concat([p_mer, p_ron])
    return d[(d["variable"] == variable) & (d["escenario"] == escenario) & (d["anio"] == anio)].set_index("serie")


ORDEN_SERIES = (["mercado", "tequila", "whisky", "vodka", "Ron"]
                + [f"Ron {x.lower()}" for x in LINEAS]
                + ["Ron mini (≤100 ml)", "Ron 200–375 ml", "Ron 750 ml", "Ron 1 L", "Ron 1.75 L o más"]
                + ["Bacardi", "Captain Morgan", "Malibu"])


def nombre(s):
    return NOMBRE_MER.get(s, s)


r25_usd, r25_l = real_2025("venta_usd"), real_2025("litros")
c29_usd, c29_l = proy("venta_usd", "central"), proy("litros", "central")
bac_25, bac_29 = r25_usd["Bacardi"], c29_usd.loc["Bacardi", "valor"]
bac_li, bac_ls = c29_usd.loc["Bacardi", "li_80"], c29_usd.loc["Bacardi", "ls_80"]
cambio_29 = lambda s, v="venta_usd": ((c29_usd if v == "venta_usd" else c29_l).loc[s, "valor"]  # noqa: E731
                                      / (r25_usd if v == "venta_usd" else r25_l)[s] - 1) * 100
esc29 = {e: proy("venta_usd", e) for e in ["larga", "reciente"]}
esc29_l = {e: proy("litros", e) for e in ["larga", "reciente"]}
modelo_central = {v: {g: d[(d["variable"] == v) & (d["escenario"] == "central")]["modelo"].iloc[0]
                      for g, d in [("mercado", p_mer), ("ron", p_ron)]} for v in ["venta_usd", "litros"]}

# --- parte 3: validación
val_mer = pd.read_csv(REP / "e_validacion_resumen_venta_usd.csv")
val_mer = val_mer[(val_mer["serie"] == "(las 4)") & (val_mer["escenario"] == "larga")]
val_mer_l = pd.read_csv(REP / "e_validacion_resumen_litros.csv")
val_mer_l = val_mer_l[(val_mer_l["serie"] == "(las 4)") & (val_mer_l["escenario"] == "larga")]
vs_mer = pd.read_csv(REP / "e_validacion_vs_baseline_venta_usd.csv")
vs_mer_l = pd.read_csv(REP / "e_validacion_vs_baseline_litros.csv")
val_ron = pd.read_csv(REP / "e_ron_validacion_horizonte.csv")
vs_ron = pd.read_csv(REP / "e_ron_validacion_vs_baseline.csv")
rec_ron = pd.read_csv(REP / "e_ron_validacion_reciente.csv")
comp = pd.read_csv(REP / "e_comparacion_modelos_venta_usd.csv")
otros_ron = pd.read_csv(REP / "e_ron_otros_modelos.csv")
conf_ron = pd.read_csv(REP / "e_ron_conformal.csv")
conf_series = pd.read_csv(REP / "e_ron_conformal_series.csv")
cuant_mer = pd.read_csv(REP / "e_cuantiles_conformales_venta_usd.csv")
coef_var = pd.read_csv(REP / "e_coeficientes_var_venta_usd.csv", index_col=0)
var_pand = {v: pd.read_csv(REP / f"e_variantes_pandemia_{v}.csv") for v in ["venta_usd", "litros"]}
coherencia = pd.read_csv(REP / "e_ron_coherencia.csv")
tendencias = pd.read_csv(REP / "e_ron_tendencias.csv")

# --- partes 4 y 5
quiebres = pd.read_csv(REP / "f_quiebres.csv")
tramos = pd.read_csv(REP / "f_tramos.csv")
continuas = pd.read_csv(REP / "f_tiendas_continuas.csv")
descomp = pd.read_csv(REP / "f_descomposicion.csv")
calib = pd.read_csv(REP / "f_calibracion.csv")
series_f = pd.read_csv(REP / "f_series_anuales.csv")
acciones = pd.read_csv(REP / "d_acciones.csv")
sens = pd.read_csv(REP / "d_sensibilidad.csv")
contexto = pd.read_csv(REP / "d_contexto.csv").set_index("variable")
supuestos = pd.read_csv(REP / "d_supuestos.csv").set_index("supuesto")["valor"]

# =================================================================== cifras derivadas para el texto
def mape_tab(df, modelo, h, col="mape"):
    return df[(df["modelo"] == modelo) & (df["horizonte"] == h)][col].iloc[0]


def regla(vs, modelo, variable=None):
    """Mejora contra el baseline (puntos de MAPE) en h = 1..3, todos los cortes y desde 2020."""
    d = vs if variable is None else vs[vs["variable"] == variable]
    d = d[(d["modelo"] == modelo) & (d["horizonte"] > 0)]
    return d.set_index(["periodo", "horizonte"])


def cumple(vs, modelo, variable=None):
    r = regla(vs, modelo, variable)
    return len(r) == 6 and bool((r["mejora_pts"] > 0).all())


rv_ron = vs_ron[vs_ron["variable"] == "venta_usd"]
modelos_ron = ["lineal", "tendencia_larga", "ridge_boosting", "ventana_reciente", "ridge_var", "ensamble"]
modelos_mer = ["ridge_tendencia", "ridge_var", "gbm_var", "ensamble"]
cumplen_ron = [x for x in modelos_ron if cumple(rv_ron, x)]
cumplen_mer = [x for x in modelos_mer if cumple(vs_mer, x)]
assert modelo_central["venta_usd"]["ron"] in cumplen_ron and modelo_central["venta_usd"]["mercado"] in cumplen_mer

vr_usd = val_ron[val_ron["variable"] == "venta_usd"]
sesgo_reciente = rec_ron[(rec_ron["variable"] == "venta_usd") & (rec_ron["horizonte"] == 3)] \
    .pivot(index="modelo", columns="periodo", values="sesgo_pct")
cob_ens = conf_ron[(conf_ron["variable"] == "venta_usd") & (conf_ron["modelo"] == "ensamble")]
cob80, cob95 = cob_ens[cob_ens["nivel_pct"] == 80], cob_ens[cob_ens["nivel_pct"] == 95]
cs_ens = conf_series[(conf_series["variable"] == "venta_usd") & (conf_series["modelo"] == "ensamble")
                     & conf_series["cobertura_80_pct"].notna()]
rezago_max = coef_var[[c for c in coef_var.columns if c.startswith("g12_")]].abs().to_numpy().max()

ron_2125 = lambda s: (L_.loc[s, A1] / L_.loc[s, 2021] - 1) * 100  # noqa: E731
ron_l_2125 = (ron.loc[A1, "litros"] / ron.loc[2021, "litros"] - 1) * 100
bac_l_2125 = (bac.loc[A1, "litros"] / bac.loc[2021, "litros"] - 1) * 100

malibu_cont = continuas[(continuas["caso"] == "Malibu") & (continuas["desde"] == 2014) & (continuas["hasta"] == 2021)] \
    .set_index("serie")
cont_largo = continuas[(continuas["caso"] == "Malibu") & (continuas["desde"] == A0) & (continuas["hasta"] == A1)] \
    .set_index("serie")
tr = tramos.set_index(["serie", "variable", "tramo"]).sort_index()
q = quiebres.set_index(["serie", "variable"])
falsos = calib.set_index(["ruido", "params_por_quiebre"])
acc = acciones.set_index("accion")
ORDEN_ACC = acc["valor_esperado_venta_usd"].sort_values(ascending=False).index.tolist()
caida_bac_usd = contexto.loc["venta_usd", "bacardi_meta"] - contexto.loc["venta_usd", "bacardi_base"]
orden_fijo = sens.groupby("caso").apply(
    lambda d: tuple(d.sort_values("valor_esperado_venta_usd", ascending=False)["accion"]), include_groups=False)
orden_estable = orden_fijo.nunique() == 1
cobertura_bac = series_f[series_f["serie"] == "Bacardi"].set_index("anio")["cobertura"]
desc = descomp.set_index(["caso", "desde", "hasta", "serie", "factor"]).sort_index()

# =================================================================== figuras
figs = {}

# F1: índice 2012 = 100, en dólares
fig, ax = plt.subplots(figsize=(7.2, 3.6))
curvas = [("Tequila / mezcal", teq["venta_usd"], AQUA), ("Whisky", fam.loc["Whisky", "venta_usd"], AMARILLO),
          ("Mercado total", mercado["venta_usd"], TXT2), ("Vodka", fam.loc["Vodka", "venta_usd"], MAGENTA),
          ("Ron (todo)", ron["venta_usd"], NARANJA), ("Ron Bacardi", bac["venta_usd"], AZUL)]
finales = []
for etiqueta, s, color in curvas:
    idx = s.loc[A0:A1] / s.loc[A0] * 100
    ax.plot(idx.index, idx.values, color=color, lw=2.4 if "Bacardi" in etiqueta else 1.8,
            ls="--" if etiqueta == "Mercado total" else "-")
    finales.append((etiqueta, idx.iloc[-1], color))
pos = separar_etiquetas([f[1] for f in finales], 16)
for (etiqueta, v, color), y in zip(finales, pos):
    ax.annotate(f"{etiqueta}  {v:,.0f}", (A1, v), xytext=(A1 + 0.35, y), color=TXT, fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
ax.axhline(100, color=GRIS, lw=0.8)
ax.set_xlim(A0 - 0.3, A1 + 3.6)
ax.set_xticks(range(A0, A1 + 1, 2))
ax.set_ylabel(f"Índice, {A0} = 100")
figs["indice"] = figura("indice", fig, f"Venta en dólares corrientes por categoría, índice {A0} = 100 ({A0}–{A1}).",
                        "Fuente: elaboración propia con Iowa Liquor Sales (años completos).")

# F2: tiendas y litros por tienda de Bacardi
fig, ax = plt.subplots(figsize=(7.2, 3.0))
i_t = tiendas_bac.loc[A0:A1] / tiendas_bac.loc[A0] * 100
i_l = litros_tienda_bac.loc[A0:A1] / litros_tienda_bac.loc[A0] * 100
ax.plot(i_t.index, i_t.values, color=AZUL)
ax.plot(i_l.index, i_l.values, color=NARANJA)
ax.annotate(f"Tiendas que compran Bacardi  {i_t.iloc[-1]:,.0f}", (A1, i_t.iloc[-1]), xytext=(A1 + 0.3, i_t.iloc[-1]),
            fontsize=8, va="center", color=TXT)
ax.annotate(f"Litros por tienda  {i_l.iloc[-1]:,.0f}", (A1, i_l.iloc[-1]), xytext=(A1 + 0.3, i_l.iloc[-1]),
            fontsize=8, va="center", color=TXT)
ax.axhline(100, color=GRIS, lw=0.8)
ax.set_xlim(A0 - 0.3, A1 + 4.2)
ax.set_xticks(range(A0, A1 + 1, 2))
ax.set_ylabel(f"Índice, {A0} = 100")
figs["tiendas"] = figura("tiendas", fig, f"Ron Bacardi: tiendas que lo compran y litros por tienda, índice {A0} = 100.",
                         "Una tienda cuenta si compró al menos un litro de ron Bacardi en el año.")

# F3: cascada de la caída en litros
fig, ax = plt.subplots(figsize=(7.2, 3.2))
etq = [f"Bacardi {A0}", "Cayó todo\nel ron", "Sus líneas cayeron\nmás que el resto", "Participación\ndentro de sus líneas",
       f"Bacardi {A1}"]
vals = [caida["inicio"], caida["ron"], caida["mezcla"], caida["dentro"], caida["fin"]]
acum = caida["inicio"]
for i, (e, v) in enumerate(zip(etq, vals)):
    if i in (0, 4):
        ax.bar(i, v, color=TXT2, width=0.6)
        ax.text(i, v + 8e3, f"{v / 1e3:,.0f} mil L", ha="center", fontsize=8, color=TXT)
    else:
        base_ = acum + v if v < 0 else acum
        ax.bar(i, abs(v), bottom=base_, color=ROJO if v < 0 else AQUA, width=0.6)
        ax.text(i, acum + 8e3 if v < 0 else acum + v + 8e3,
                f"{v / 1e3:+,.0f} mil L\n({v / caida_tot * 100:,.0f}%)".replace("-", MENOS),
                ha="center", fontsize=8, color=TXT)
        acum += v
ax.set_xticks(range(5), etq)
ax.set_ylabel("Litros")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1e3:,.0f} mil"))
ax.set_ylim(0, caida["inicio"] * 1.2)
ax.grid(axis="x", visible=False)
figs["cascada"] = figura("cascada", fig, f"De dónde viene el cambio en litros de ron Bacardi, {A0}–{A1}.",
                         "Cuenta contable (no causal): primero se aplica a Bacardi el cambio de todo el ron, luego el de "
                         "cada una de sus líneas, y el resto es participación ganada o perdida dentro de ellas.")

# F4: esquema de la validación de origen móvil
fig, ax = plt.subplots(figsize=(7.2, 3.4))
cortes = list(range(2017, 2025))
for i, c in enumerate(cortes + [2026]):
    y = len(cortes) - i if c != 2026 else -0.6
    fin_ent = c + 10 / 12
    ax.barh(y, fin_ent - A0, left=A0, color=AZUL if c != 2026 else AQUA, height=0.55)
    for h in range(4):
        ini = c + 10 / 12 if h == 0 else c + h
        fin = c + 1 if h == 0 else c + h + 1
        if c != 2026 and c + h > A1:
            break
        ax.barh(y, fin - ini, left=ini, color=NARANJA if c != 2026 else AMARILLO, height=0.55,
                alpha=1 - 0.18 * h, edgecolor="white", linewidth=1)
        if h > 0:
            ax.text((ini + fin) / 2, y, f"h{h}", ha="center", va="center", fontsize=6.5,
                    color="white" if h < 2 else TXT)
    ax.text(A0 - 0.15, y, f"oct {c}" if c != 2026 else "oct 2026\n(proyección)", ha="right", va="center", fontsize=7.5,
            color=TXT)
ax.set_xlim(A0 - 1.4, 2030.2)
ax.set_yticks([])
ax.set_xticks(range(A0, 2031, 2))
ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
ax.text(2013, len(cortes) + 0.9, "Entrenamiento (enero de 2012 hasta el corte)", color=AZUL, fontsize=8)
ax.text(2021.6, len(cortes) + 0.9, "Años evaluados: h0 = nov–dic del año del corte, h1–h3", color=NARANJA, fontsize=8)
ax.set_ylim(-1.3, len(cortes) + 1.5)
figs["esquema"] = figura("esquema", fig, "Validación de origen móvil en la misma posición que la proyección real.",
                         "Cada fila es un corte: el modelo se entrena solo con los meses hasta octubre de ese año y se "
                         "evalúan los totales anuales siguientes hasta 2025. La última fila es la proyección que se entrega.")

# F5: MAPE por horizonte del ron, dólares
fig, ax = plt.subplots(figsize=(7.2, 4.2))
NOMBRE_MOD = {"baseline": "Baseline (repetir el último año)", "ingenuo": "Baseline (repetir el último año)",
              "lineal": "Regresión lineal", "tendencia_larga": "Ridge con tendencia desde 2012",
              "tendencia_reciente": "Ridge con quiebre en 2022", "ridge_boosting": "Ridge + boosting en residuos",
              "ventana_reciente": "Ridge, últimos 5 años", "ridge_var": "Ridge sobre crecimientos (ridge_var)",
              "ensamble": "Ensamble: baseline + ridge_var", "ridge_tendencia": "Ridge con tendencia",
              "gbm_var": "Boosting sobre crecimientos (gbm_var)"}
serie_f5 = [("baseline", GRIS), ("tendencia_larga", NARANJA), ("ventana_reciente", AMARILLO),
            ("ridge_var", AQUA), ("ensamble", AZUL)]
fin_f5 = []
for mod, color in serie_f5:
    d = vr_usd[vr_usd["modelo"] == mod].sort_values("horizonte")
    ax.plot(d["horizonte"], d["mape"], color=color, marker="o", ms=6, mec="white", mew=1.2,
            lw=2.6 if mod == "ensamble" else 1.8, ls="--" if mod == "baseline" else "-")
    fin_f5.append((NOMBRE_MOD[mod], d["mape"].iloc[-1], color))
pos = separar_etiquetas([f[1] for f in fin_f5], 0.95)
for (e, v, color), y in zip(fin_f5, pos):
    ax.annotate(f"{e}  {v:,.1f}%", (3, v), xytext=(3.12, y), fontsize=8, va="center", color=TXT,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
ax.set_xticks(range(4), ["h0\n(cierre del año)", "h1\n(1 año)", "h2\n(2 años)", "h3\n(3 años = 2029)"])
ax.set_xlim(-0.2, 4.9)
ax.set_ylabel("MAPE del total anual (%)")
figs["mape_ron"] = figura("mape_ron", fig, "Error de validación por horizonte en las 12 series del ron, en dólares.",
                          "MAPE promedio sobre series y cortes (8 cortes a h0–h1, 7 a h2 y 6 a h3). Minis fuera por su "
                          "cambio de registro.")

# F6: comparación de los modelos del temario (mercado, tequila, whisky y vodka, dólares)
NOMBRE_TEMARIO = {"pcr": ("PCA + regresión", "13"), "elastic_net": ("Elastic Net", "04"), "lasso": ("Lasso", "04"),
                  "ridge": ("Ridge", "04"), "regresion_lineal": ("Regresión lineal", "02"),
                  "svr": ("SVR, kernel RBF", "11"), "extra_trees": ("Extra Trees", "16"),
                  "knn": ("KNN en crecimientos", "06"), "hist_gbm": ("HistGradientBoosting", "16"),
                  "lightgbm": ("LightGBM", "16"), "random_forest": ("Random Forest", "16"),
                  "arbol": ("Árbol de regresión", "08"), "ingenuo": ("Baseline: repetir el último año", "01"),
                  "knn_niveles": ("KNN en niveles", "06"), "mlp": ("Red neuronal MLP", "17")}
cmp = comp.sort_values("mape_h3", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
y = np.arange(len(cmp))
for i, r in cmp.iterrows():
    ax.plot([r["mape_h3"], r["mape_desde2020_h3"]], [i, i], color=REJILLA, lw=2, zorder=1)
ax.scatter(cmp["mape_h3"], y, color=AZUL, s=42, zorder=3, edgecolor="white", linewidth=1.2, label="Todos los cortes (2017–2022)")
ax.scatter(cmp["mape_desde2020_h3"], y, color=NARANJA, s=42, zorder=3, edgecolor="white", linewidth=1.2,
           label="Cortes de 2020 en adelante (2020–2022)")
base_h3 = cmp.loc[cmp["modelo"] == "ingenuo"].iloc[0]
ax.axvline(base_h3["mape_desde2020_h3"], color=NARANJA, lw=0.8, ls=":")
ax.axvline(base_h3["mape_h3"], color=AZUL, lw=0.8, ls=":")
ax.set_yticks(y, [f"{NOMBRE_TEMARIO[x][0]} (nb {NOMBRE_TEMARIO[x][1]})" for x in cmp["modelo"]])
for lbl, mod in zip(ax.get_yticklabels(), cmp["modelo"]):
    if mod == "ingenuo":
        lbl.set_fontweight("bold")
ax.set_xlabel("MAPE del total anual a 3 años (%)")
ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, fontsize=8)
ax.grid(axis="y", visible=False)
figs["temario"] = figura("temario", fig, "Modelos de regresión del temario en las series del mercado, a 3 años, en dólares.",
                         "Panel de mercado, tequila, whisky y vodka; crecimiento interanual como objetivo; hiperparámetros "
                         "con GridSearchCV y validación temporal dentro de cada corte. Las líneas punteadas marcan el "
                         "baseline en cada periodo. «nb» es el notebook del curso.")

# F7: Bacardi en dólares, historia y proyección
fig, ax = plt.subplots(figsize=(7.2, 3.4))
hist = bac["venta_usd"].loc[A0:A1]
ax.plot(hist.index, hist.values / 1e6, color=TXT, lw=2)
cen = p_ron[(p_ron["serie"] == "Bacardi") & (p_ron["variable"] == "venta_usd")]
c = cen[cen["escenario"] == "central"].sort_values("anio")
xs = [A1] + c["anio"].tolist()
ax.fill_between(xs, [hist.loc[A1] / 1e6] + (c["li_80"] / 1e6).tolist(), [hist.loc[A1] / 1e6] + (c["ls_80"] / 1e6).tolist(),
                color=AZUL, alpha=0.15, lw=0)
ax.plot(xs, [hist.loc[A1] / 1e6] + (c["valor"] / 1e6).tolist(), color=AZUL, lw=2.4)
fin7 = [("Central (ensamble)", c["valor"].iloc[-1] / 1e6, AZUL)]
for e, color, nom in [("larga", NARANJA, "Escenario ritmo 2012–2026"), ("reciente", AQUA, "Escenario ritmo desde 2022")]:
    d = cen[cen["escenario"] == e].sort_values("anio")
    ax.plot(xs, [hist.loc[A1] / 1e6] + (d["valor"] / 1e6).tolist(), color=color, lw=1.6, ls="--")
    fin7.append((nom, d["valor"].iloc[-1] / 1e6, color))
pos = separar_etiquetas([f[1] for f in fin7], 0.17)
for (e, v, color), yy in zip(fin7, pos):
    ax.annotate(f"{e}  ${v:,.2f} M", (2029, v), xytext=(2029.3, yy), fontsize=8, va="center", color=TXT,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
ax.text(A0 + 0.2, hist.loc[A0] / 1e6 + 0.15, f"Real: ${hist.loc[A0] / 1e6:,.2f} M en {A0}", fontsize=8, color=TXT)
ax.axvline(A1 + 0.5, color=GRIS, lw=0.8, ls=":")
ax.set_xlim(A0 - 0.3, 2033.6)
ax.set_xticks(list(range(A0, 2030, 2)))
ax.set_ylabel("Millones de dólares")
figs["bacardi"] = figura("bacardi", fig, f"Ron Bacardi: venta real {A0}–{A1} y proyección 2026–2029, en dólares.",
                         "La banda es el intervalo conformal al 80% de la central. Los escenarios no llevan intervalo: "
                         "dicen «qué pasa si», no «qué es lo más probable».")

# F8: cambio 2029 contra 2025 por serie, dólares, con intervalo
fig, ax = plt.subplots(figsize=(7.2, 5.0))
filas8 = [s for s in ORDEN_SERIES][::-1]
for i, s in enumerate(filas8):
    v = cambio_29(s)
    lo = (c29_usd.loc[s, "li_80"] / r25_usd[s] - 1) * 100
    hi = (c29_usd.loc[s, "ls_80"] / r25_usd[s] - 1) * 100
    ax.plot([lo, hi], [i, i], color=AZUL, alpha=0.35, lw=3, solid_capstyle="round")
    ax.scatter([v], [i], color=AZUL, s=40, zorder=3, edgecolor="white", linewidth=1.2)
    ax.text(hi + 2, i, pct(v), va="center", fontsize=7.5, color=TXT)
ax.axvline(0, color=TXT2, lw=0.9)
ax.set_yticks(range(len(filas8)), [nombre(s) for s in filas8])
for lbl, s in zip(ax.get_yticklabels(), filas8):
    if s == "Bacardi":
        lbl.set_fontweight("bold")
for corte in [3, 8, 12, 13]:  # separadores de grupo: marcas | formatos | líneas | ron | mercado
    ax.axhline(corte - 0.5 + 0, color=REJILLA, lw=1)
ax.set_xlabel("Cambio de 2025 a 2029 en dólares, proyección central (%) e intervalo al 80%")
ax.grid(axis="y", visible=False)
figs["cambio_2029"] = figura("cambio_2029", fig, "Cambio proyectado de 2025 a 2029 en dólares, por serie.",
                             "Mercado, tequila, whisky y vodka: modelos de la parte 3 (Ramsés); ron, líneas, formatos y "
                             "marcas: parte 3 del ron. En las dos partes la central en dólares es el ensamble.")

# F9: litros en las mismas tiendas, 2014–2021
fig, ax = plt.subplots(figsize=(7.2, 2.4))
orden9 = ["Malibu", "Captain Morgan", "Ron", "Bacardi"]
vals9 = [malibu_cont.loc[s, "cambio_continuas_pct"] for s in orden9]
for i, (s, v) in enumerate(zip(orden9, vals9)):
    ax.barh(len(orden9) - 1 - i, v, color=AZUL if v >= 0 else ROJO, height=0.55)
    ax.text(v + (2 if v >= 0 else -2), len(orden9) - 1 - i, pct(v), va="center", ha="left" if v >= 0 else "right",
            fontsize=8, color=TXT)
ax.set_yticks(range(len(orden9)), [("Ron (todo)" if s == "Ron" else s) for s in orden9][::-1])
ax.axvline(0, color=TXT2, lw=0.9)
ax.set_xlim(min(vals9) - 18, max(vals9) + 15)
ax.set_xlabel("Cambio en litros, 2014–2021, en las mismas tiendas (%)")
ax.grid(axis="y", visible=False)
figs["continuas"] = figura("continuas", fig,
                           f"Cambio en litros entre 2014 y 2021 en las {int(malibu_cont['tiendas_continuas'].iloc[0]):,} "
                           "tiendas que compraban ron en los dos años.",
                           "Fuente: parte 4 (src/f_tendencias). Quitar las tiendas que entran y salen aísla lo que pasó "
                           "dentro de la misma tienda.")

# F10: acciones de la parte 5
fig, ax = plt.subplots(figsize=(7.2, 2.6))
rng = sens.groupby("accion")["valor_esperado_venta_usd"].agg(["min", "max"])
for i, a in enumerate(ORDEN_ACC[::-1]):
    v = acc.loc[a, "valor_esperado_venta_usd"]
    ax.barh(i, v / 1e3, color=AZUL, height=0.5)
    ax.plot([rng.loc[a, "min"] / 1e3, rng.loc[a, "max"] / 1e3], [i, i], color=TXT, lw=1.2)
    ax.text(rng.loc[a, "max"] / 1e3 + 4, i, f"${v / 1e3:,.0f} mil", va="center", fontsize=8, color=TXT)
ax.set_yticks(range(len(ORDEN_ACC)), [acc.loc[a, "nombre"] for a in ORDEN_ACC[::-1]])
ax.set_xlabel("Venta adicional esperada de Bacardi en 2029 (miles de dólares)")
ax.grid(axis="y", visible=False)
figs["acciones"] = figura("acciones", fig, "Valor esperado de cada acción en 2029, con el rango de la sensibilidad.",
                          f"Supuestos marcados: efectividad {supuestos['efectividad']:.0%} y margen "
                          f"{supuestos['margen_bacardi']:.0%}. La línea negra va del caso más bajo al más alto del "
                          "análisis de sensibilidad (un factor a la vez). Las acciones se traslapan: no se suman.")

# =================================================================== tablas
tabs = {}

# T: indicadores del EDA
filas = [
    ["Mercado total de destilados (dólares)", usd_m(mercado.loc[A0, "venta_usd"], 0), usd_m(mercado.loc[A1, "venta_usd"], 0),
     pct(cambio(mercado["venta_usd"]), 0)],
    ["Mercado total de destilados (litros)", miles(mercado.loc[A0, "litros"]), miles(mercado.loc[A1, "litros"]),
     pct(cambio(mercado["litros"]), 0)],
    ["Ron como % del mercado (dólares)", pct(part_ron.loc[A0], 1, False), pct(part_ron.loc[A1], 1, False),
     f"{num(part_ron.loc[A1] - part_ron.loc[A0])} pts"],
    ["Tequila / mezcal (litros)", miles(teq.loc[A0, "litros"]), miles(teq.loc[A1, "litros"]), pct(cambio(teq["litros"]), 0)],
    ["Ron Bacardi (dólares)", usd_m(bac.loc[A0, "venta_usd"]), usd_m(bac.loc[A1, "venta_usd"]), pct(cambio(bac["venta_usd"]), 0)],
    ["Ron Bacardi (litros)", miles(bac.loc[A0, "litros"]), miles(bac.loc[A1, "litros"]), pct(cambio(bac["litros"]), 0)],
    ["Participación de Bacardi en el ron (dólares)", pct(part_bac.loc[A0], 1, False), pct(part_bac.loc[A1], 1, False),
     f"{num(part_bac.loc[A1] - part_bac.loc[A0])} pts"],
    ["Precio por litro de Bacardi (dólares corrientes)", f"${precio_bac.loc[A0]:,.2f}", f"${precio_bac.loc[A1]:,.2f}",
     pct(cambio(precio_bac), 0)],
    ["Tiendas que compran ron Bacardi", f"{tiendas_bac.loc[A0]:,}", f"{tiendas_bac.loc[A1]:,}", pct(cambio(tiendas_bac), 0)],
    ["Venta de Bacardi por tienda (dólares)", f"${venta_tienda_bac.loc[A0]:,.0f}", f"${venta_tienda_bac.loc[A1]:,.0f}",
     pct(cambio(venta_tienda_bac), 0)],
]
tabs["eda"] = tabla("eda", f"Punto de partida: indicadores de {A0} y {A1}.", ["Indicador", str(A0), str(A1), "Cambio"],
                    filas, f"Inflación (CPI de EE. UU., promedio anual) de {A0} a {A1}: {pct(inflacion, 0)}. "
                           "Fuente: elaboración propia con Iowa Liquor Sales y FRED.")

# T: líneas de ron
filas = []
for x in LINEAS:
    sin_b = L_.loc[x] - B_.loc[x]
    filas.append([x, miles(L_.loc[x, A0]), miles(L_.loc[x, A1]), pct(cambio(L_.loc[x]), 0),
                  pct(cambio(sin_b), 0), pct(cambio(B_.loc[x]), 0) if B_.loc[x, A0] > 0 else "s/d",
                  pct(B_.loc[x, A0] / L_.loc[x, A0] * 100, 1, False), pct(B_.loc[x, A1] / L_.loc[x, A1] * 100, 1, False)])
tabs["lineas"] = tabla("lineas", f"Las cuatro líneas de ron, en litros, {A0} y {A1}.",
                       ["Línea", f"Litros {A0}", f"Litros {A1}", "Cambio de la línea", "Sin Bacardi", "Bacardi",
                        f"Parte de Bacardi {A0}", f"Parte de Bacardi {A1}"], filas,
                       f"El {num(bac_blanco, 0)}% de los litros de Bacardi en {A1} es ron blanco.")

# T: variables del dato
filas = [[f"<code>{a}</code>", b] for a, b in [
    ("ordered_on", "Fecha del pedido de la tienda al estado (se trunca a mes)."),
    ("store_no, store_name", "Tienda (cuenta). De su nombre sale el canal."),
    ("county_name", "Condado (99 en Iowa)."),
    ("category_name", "Categoría fina. Cambió de esquema en 2016; de ella salen familia y línea de ron."),
    ("vendor_name", "Proveedor (Diageo, Bacardi USA, Pernod Ricard…)."),
    ("item_no, im_desc", "Producto y descripción. De la descripción sale la marca (lista curada de 100 marcas)."),
    ("bottle_volume_ml", "Tamaño de botella. De él sale el formato."),
    ("sales_bottles, sales_dollars", "Botellas y dólares vendidos a la tienda."),
    ("sales_liters", "Litros; viene redondeado y se recalcula (ver Tabla de limpieza)."),
]]
tabs["variables_dato"] = tabla("variables_dato", "Variables del conjunto de datos original que usa el proyecto.",
                               ["Columna", "Descripción y uso"], filas, alinear=["l", "l"])

# T: limpieza
filas = [
    ["Filas duplicadas exactas en los exports de 2021 y 2025 (~15–18%)", "Se eliminan.", "Duplicarían la venta de esos años."],
    ["<code>sales_liters</code> redondeado", "<code>litros_calc</code> = botellas × ml / 1000.", "Los litros de botellas chicas se distorsionan."],
    ["Precio por botella vacío de 2012 a mediados de 2025", "Precio = dólares / litros.", "Es la única medida de precio completa."],
    ["Condado faltante en algunas líneas", "Último condado conocido de la tienda.", "Una tienda no cambia de condado."],
    ["Esquema de categorías cambia en 2016", "Se agrupan en familia y línea de ron con un mapeo fijo.", "Filtrar por la categoría cruda rompe la serie en 2016."],
    ["Minis registrados como paquetes hasta julio de 2019", "Indicadora <code>registro_minis</code>; los minis se validan solo desde 2020.",
     "La serie mensual cae ~90% en agosto de 2019 por el registro, no por la venta."],
    ["Patrón aparece con otro proveedor antes de 2020", "Se analiza por marca, no por proveedor.", "El proveedor no es estable en el tiempo."],
    [f"{MESES_ES[ULTIMO_MES.month - 1].capitalize()} de {ULTIMO_MES.year} es el último mes", f"{ULTIMO_MES.year} no se compara como año completo; se modela por mes.",
     "Comparar un año incompleto sesga a la baja."],
    ["Meses sin venta o faltantes", "No hay en las series; si los hubiera, el código se detiene. No se interpola.",
     "Interpolar fabrica autocorrelación que el modelo después «aprende»."],
]
tabs["limpieza"] = tabla("limpieza", "Problemas de calidad encontrados y su tratamiento.", ["Problema", "Tratamiento", "Por qué"],
                         filas, alinear=["l", "l", "l"])

# T: variables de los modelos
filas = [
    ["<code>tendencia</code>", "Años desde enero de 2012.", "Tendencia; en log, su coeficiente es un % anual.", "Sí"],
    ["<code>t_post</code>", "Años desde enero de 2022 (0 antes).", "Quiebre de tendencia después de la pandemia (escenario reciente).", "Sí"],
    ["<code>mes_2 … mes_12</code>", "Indicadoras del mes (enero = referencia).", "Estacionalidad.", "Sí"],
    ["<code>dias_habiles</code>, <code>festivos</code>", "Lunes a viernes menos festivos federales.", "El estado surte en días hábiles.", "Sí"],
    ["<code>pandemia</code>", "1 de marzo de 2020 a diciembre de 2021.", "Salto temporal; vale 0 en el futuro.", "Sí"],
    ["<code>registro_minis</code>", "1 desde agosto de 2019 (solo minis).", "Cambio de registro.", "Sí"],
    ["<code>g12_&lt;serie&gt;</code>", "Crecimiento interanual de hace 12 meses de cada serie.", "Rezagos propios y cruzados (idea de un VAR).",
     "Real antes del corte; proyectado después"],
    ["<code>cambio_pandemia</code>, <code>cambio_dias</code>", "Diferencias a 12 meses de pandemia y días hábiles.",
     "Las mismas variables, para los modelos de crecimiento.", "Sí"],
]
tabs["variables_modelo"] = tabla("variables_modelo", "Variables construidas para los modelos (ingeniería de variables).",
                                 ["Variable", "Definición", "Qué captura", "¿Se conoce a futuro?"], filas,
                                 "Objetivo: log de la venta mensual (o su crecimiento interanual). Todas las variables se "
                                 "conocen al momento de proyectar, así que no introducen fuga de información.",
                                 alinear=["l", "l", "l", "l"])

# T: modelos
filas = [
    ["Baseline: repetir el último año", "01", "Cada mes futuro = el mismo mes de los últimos 12 observados.", "Referencia"],
    ["Regresión lineal", "02", "Mínimos cuadrados sobre log(y) con las variables de la tabla anterior.", "Candidato"],
    ["Ridge con tendencia (desde 2012, últimos 5 años, con quiebre)", "04, 05, 09",
     "RSS + α‖β‖²; <code>Pipeline(StandardScaler, Ridge)</code>; α por <code>GridSearchCV</code> + <code>TimeSeriesSplit</code>.",
     "Candidato y escenarios"],
    ["Ridge + Gradient Boosting en residuos", "08, 16", "El boosting solo aprende el residuo de la Ridge con calendario; no extrapola.", "Candidato"],
    ["Ridge sobre crecimientos (<code>ridge_var</code>)", "04, 09", "Predice g = log yₜ − log yₜ₋₁₂ con los g de hace 12 meses de todas las series; proyección recursiva.", "Candidato"],
    ["Boosting sobre crecimientos (<code>gbm_var</code>)", "16", "Mismas variables con <code>HistGradientBoostingRegressor</code> en panel.", "Candidato"],
    ["Ensamble", "16", "Promedio mes a mes del baseline y del <code>ridge_var</code>.", "Candidato (central en dólares)"],
    ["Otros 13 modelos del temario", "02–17", "Lasso, Elastic Net, PCR, polinomial, KNN, árbol, Random Forest, Extra Trees, boosting, LightGBM, SVR y MLP.",
     "Comparación"],
    ["Regresión lineal por tramos con BIC", "02, 07", "Año de quiebre de la tendencia (0 a 2 quiebres), parte 4.", "Análisis"],
]
tabs["modelos"] = tabla("modelos", "Modelos y métodos utilizados, con el notebook del curso de donde salen.",
                        ["Modelo", "Notebook", "Qué hace", "Papel"], filas, alinear=["l", "c", "l", "l"])

NOMBRE_OTROS = {"baseline": "Baseline", "lineal": "Regresión lineal", "tendencia_larga": "Ridge desde 2012",
                "ventana_reciente": "Ridge últimos 5 años", "lasso": "Lasso", "elastic_net": "Elastic Net",
                "pcr": "PCA + regresión", "polinomial": "Ridge con tendencia²", "svr": "SVR, kernel RBF",
                "knn": "KNN directo", "arbol": "Árbol directo", "random_forest": "Random Forest directo",
                "extra_trees": "Extra Trees directo", "gbm": "Gradient Boosting directo", "mlp": "Red neuronal MLP directa",
                "ridge_knn": "Ridge + KNN en residuos", "ridge_arbol": "Ridge + árbol en residuos",
                "ridge_rf": "Ridge + Random Forest en residuos", "ridge_boosting": "Ridge + boosting en residuos",
                "ridge_mlp": "Ridge + MLP en residuos"}

# T: medidas para descartar modelos (sección 9)
filas = [
    ["1. Cortes disponibles", "Número de cortes de validación en cada horizonte y periodo.",
     "Le falta algún horizonte de 1 a 3 años en alguno de los dos periodos.",
     "Elegir con evidencia de uno o dos años."],
    ["2. Mejora contra el baseline, todos los cortes",
     "En cada corte: APE medio del baseline − APE medio del modelo (en puntos de MAPE); se promedia entre cortes, "
     "por horizonte (h1, h2, h3).", "Mejora ≤ 0 en cualquiera de los tres horizontes.",
     "Un modelo que no le gana a repetir el último año no aporta nada."],
    ["3. Mejora contra el baseline, cortes de 2020 en adelante", "Igual que la anterior, solo con los cortes de 2020 a 2024.",
     "Mejora ≤ 0 en cualquiera de los tres horizontes.",
     "Cambio de régimen: modelos que funcionaban antes de la caída y ya no."],
    ["4. Origen del modelo", "Si el modelo se definió antes de ver los resultados (candidato) o se agregó para comparar.",
     "Los de comparación no pueden ser la central aunque cumplan 2 y 3.",
     "Comparaciones múltiples: entre 15 modelos más, alguno gana por suerte."],
    ["5. Mejora promedio en los 6 casos", "Promedio de las seis mejoras (h1–h3 en los dos periodos).",
     "Desempate: entre los candidatos que cumplen, gana el mayor.", "Elegir un solo modelo por predicción."],
    ["MAPE por horizonte", "Promedio de |proyectado / real − 1| sobre series y cortes.",
     "No descarta: ordena y mide el tamaño del error.", "Comparar modelos en una escala común."],
    ["Sesgo", "Promedio del error con signo a 3 años (positivo = sobreestimó).", "No descarta: se reporta.",
     "Distinguir un modelo impreciso de uno sistemáticamente optimista."],
    ["Cobertura del intervalo", "% de totales reales dentro del intervalo, recalculándolo sin el corte que se evalúa.",
     "Se descarta el método de intervalo que más se aleja del nivel nominal (80% y 95%), en promedio o por serie.",
     "Intervalos que digan la verdad sobre la incertidumbre."],
    ["BIC (parte 4)", "n·ln(RSS/n) + k·ln(n), con 3 parámetros por quiebre (penalización calibrada por simulación).",
     "Se descarta un quiebre si no baja el BIC.", "Quiebres falsos: ver una tendencia nueva donde solo hay ruido."],
]
tabs["criterios"] = tabla("criterios", "Medidas para evaluar y descartar modelos, y el umbral de cada una.",
                          ["Medida", "Cómo se calcula", "Cuándo descarta", "Contra qué protege"], filas,
                          "Las medidas 1 a 5 son la regla de selección (<code>elegir_central</code>) y se aplican en ese orden. "
                          "Las demás describen el error o eligen el método de intervalo y el número de quiebres.",
                          alinear=["l", "l", "l", "l"])

# T: modelos probados en cada predicción y por qué se descartaron
MINIS = "Ron mini (≤100 ml)"
CASOS = [(p, h) for p in ("todos", "2020") for h in (1, 2, 3)]


def evaluar_modelos(det, corte, base):
    """MAPE, sesgo y mejora contra el baseline de cada modelo, igual que validacion.comparar_con_baseline:
    el corte es la unidad (en cada corte se promedia el error absoluto de las series) y
    mejora = APE del baseline − APE del modelo, por horizonte, con todos los cortes y desde 2020."""
    d = det[det["horizonte"].between(1, 3)].assign(ape=lambda x: x["error_pct"].abs())
    r = d.groupby(["modelo", "horizonte"])["ape"].mean().unstack().add_prefix("mape_h")
    r["sesgo_h3"] = d[d["horizonte"] == 3].groupby("modelo")["error_pct"].mean()
    pc = d.groupby(["modelo", "horizonte", corte])["ape"].mean().unstack("modelo")
    for p, desde in (("todos", 0), ("2020", 2020)):
        sub = pc[pc.index.get_level_values(corte) >= desde]
        g = sub.rsub(sub[base], axis=0).groupby(level="horizonte")
        media, n = g.mean(), g.count()
        for h in (1, 2, 3):
            r[f"m_{p}_h{h}"], r[f"n_{p}_h{h}"] = media.loc[h], n.loc[h]
    m = r[[f"m_{p}_h{h}" for p, h in CASOS]]
    r["evaluable"] = (r[[f"n_{p}_h{h}" for p, h in CASOS]] > 0).all(axis=1)
    r["gana"] = (m > 0).sum(axis=1)
    r["peor"], r["promedio"] = m.min(axis=1), m.mean(axis=1)
    r["cumple"] = r["evaluable"] & (r["gana"] == 6)
    return r


def central_por_regla(r, base, candidatos):
    ok = r[r.index.isin(candidatos) & r["cumple"]]
    return ok["promedio"].idxmax() if len(ok) else base


def pierde_en(x, corto=False):
    """Casos de la regla en que el modelo no le gana al baseline."""
    if not x["evaluable"]:
        return "Sin cortes a 3 años"
    partes = []
    for p, etq in (("todos", "Todos"), ("2020", "Desde 2020")):
        hs = [h for h in (1, 2, 3) if x[f"m_{p}_h{h}"] <= 0]
        if hs:
            hs_txt = "h1–h3" if hs == [1, 2, 3] else ", ".join(f"h{h}" for h in hs)
            partes.append(f"{hs_txt} ({etq.lower()})" if corto else f"<span class='nw'>{etq}: {hs_txt}</span>")
    return ("; " if corto else "<br>").join(partes) or "—"


def tabla_descarte(clave, titulo, r, base, candidatos, nombres, nota):
    central = central_por_regla(r, base, candidatos)
    r = r.assign(orden=r["promedio"].where(r["evaluable"], -1e9))

    def decision(mod, x):
        if mod == base:
            return "Referencia"
        if not x["evaluable"]:
            return "Solo escenario"
        if mod == central:
            return "<b>Central</b>"
        if x["cumple"]:
            return "Cumple; menor mejora" if mod in candidatos else "Cumple; no elegible"
        return "Descartado"

    def fila(mod):
        x = r.loc[mod]
        if mod == base:
            return [nombres[mod], num(x["mape_h1"], 2), num(x["mape_h3"], 2), pct(x["sesgo_h3"]), "—", "—", "—", "—",
                    "Referencia"]
        f = lambda v: "—" if pd.isna(v) else num(v, 2)  # noqa: E731
        return [nombres[mod], f(x["mape_h1"]), f(x["mape_h3"]), "—" if pd.isna(x["sesgo_h3"]) else pct(x["sesgo_h3"]),
                f(x["promedio"]) if x["evaluable"] else "—", f(x["peor"]) if x["evaluable"] else "—",
                f"{int(x['gana'])}/6" if x["evaluable"] else "—", pierde_en(x), decision(mod, x)]

    cand = r[r.index.isin(candidatos)].sort_values("orden", ascending=False).index
    comp_ = r[~r.index.isin(list(candidatos) + [base])].sort_values("orden", ascending=False).index
    filas = [fila(base), [f"<b>Candidatos a la central ({len(cand)}, definidos antes de ver los resultados)</b>"]]
    filas += [fila(m) for m in cand]
    if len(comp_):
        filas += [[f"<b>Comparación: modelos del temario ({len(comp_)})</b>"]]
        filas += [fila(m) for m in comp_]
    dest = {i for i, f in enumerate(filas) if f[-1] == "<b>Central</b>"}
    if central == base:
        dest = {0}
        filas[0][-1] = "<b>Central</b> (nadie cumple)"
    return central, tabla(clave, titulo, ["Modelo", "MAPE h1", "MAPE h3", "Sesgo h3", "Mejora promedio",
                                          "Peor mejora", "Gana", "Pierde contra el baseline en", "Decisión"], filas,
                          "MAPE y sesgo en %, con todos los cortes; mejoras en puntos de MAPE contra el baseline, con el corte "
                          "como unidad. «Gana» cuenta en cuántos de los 6 casos de la regla (h1–h3, todos los cortes y desde 2020) la "
                          "mejora es positiva. " + nota,
                          alinear=["l", "r", "r", "r", "r", "r", "c", "l", "l"], destacar=dest)


# Detalle de la validación: los modelos que aparecen en dos archivos dan exactamente los mismos errores.
det_mer = {}
for v in ["venta_usd", "litros"]:
    propios = pd.read_csv(REP / f"e_validacion_detalle_{v}.csv")
    otros = pd.read_csv(REP / f"e_comparacion_modelos_detalle_{v}.csv")
    det_mer[v] = pd.concat([propios[propios["escenario"] == "larga"], otros[otros["modelo"] != "ingenuo"]])
det_ron = pd.concat([pd.read_csv(REP / "e_ron_validacion_detalle.csv"),
                     pd.read_csv(REP / "e_ron_modelos_ramses_detalle.csv")
                     .query("modelo in ['ridge_tendencia_ramses', 'gbm_var_ramses']"),
                     pd.read_csv(REP / "e_ron_otros_modelos_detalle.csv")])
det_ron = det_ron[det_ron["serie"] != MINIS]

CAND_MER = ["ridge_tendencia", "ridge_var", "gbm_var", "ensamble"]
CAND_RON = ["lineal", "tendencia_larga", "tendencia_reciente", "ridge_boosting", "ventana_reciente", "ridge_var",
            "ensamble", "ridge_tendencia_ramses", "gbm_var_ramses"]
NOMBRE_DESC = dict(NOMBRE_MOD)
NOMBRE_DESC.update({k: n for k, n in NOMBRE_OTROS.items() if k not in NOMBRE_MOD})
NOMBRE_DESC.update({"ridge_tendencia_ramses": "Ridge con tendencia (código del mercado)",
                    "gbm_var_ramses": "Boosting sobre crecimientos (gbm_var)"})
# en el mercado, los modelos del temario predicen crecimientos en un panel (otro marco que en el ron)
NOMBRE_DESC_MER = dict(NOMBRE_MOD)
NOMBRE_DESC_MER.update({k: f"{n} [{nb}]" for k, (n, nb) in NOMBRE_TEMARIO.items() if k != "ingenuo"})
# nombres cortos para el texto corrido
NOMBRE_CORTO = {"ensamble": "el ensamble", "ridge_var": "el <code>ridge_var</code>",
                "ventana_reciente": "la Ridge de los últimos 5 años", "pcr": "PCA + regresión",
                "lineal": "la regresión lineal", "tendencia_larga": "la Ridge desde 2012",
                "ridge_boosting": "la Ridge + boosting en residuos", "ridge_tendencia_ramses": "la Ridge con tendencia del mercado",
                "gbm_var_ramses": "el <code>gbm_var</code>", "gbm_var": "el <code>gbm_var</code>",
                "ridge_tendencia": "la Ridge con tendencia"}

ev = {("mercado", v): evaluar_modelos(det_mer[v], "anio_corte", "ingenuo") for v in ["venta_usd", "litros"]}
ev.update({("ron", v): evaluar_modelos(det_ron[det_ron["variable"] == v], "origen", "baseline")
           for v in ["venta_usd", "litros"]})

# Las mejoras recalculadas coinciden con las de los CSV oficiales.
for (grupo, v), oficial in [(("mercado", "venta_usd"), vs_mer), (("mercado", "litros"), vs_mer_l),
                            (("ron", "venta_usd"), vs_ron[vs_ron["variable"] == "venta_usd"]),
                            (("ron", "litros"), vs_ron[vs_ron["variable"] == "litros"])]:
    for _, o in oficial[oficial["horizonte"] > 0].iterrows():
        p = "todos" if o["periodo"] == "todos los cortes" else "2020"
        assert abs(ev[(grupo, v)].loc[o["modelo"], f"m_{p}_h{int(o['horizonte'])}"] - o["mejora_pts"]) < 1e-2, (grupo, v, o["modelo"])

central_regla = {}
for (grupo, v), clave, titulo, nota in [
    (("mercado", "venta_usd"), "desc_mer_usd",
     "Modelos probados para proyectar el mercado, el tequila, el whisky y el vodka, en dólares, y por qué se descartaron.",
     "Los modelos de comparación predicen el crecimiento interanual en un panel con las 4 series; entre corchetes, el "
     "notebook del curso. Fuente: reports/e_validacion_detalle_venta_usd.csv y e_comparacion_modelos_detalle_venta_usd.csv."),
    (("ron", "venta_usd"), "desc_ron_usd",
     "Modelos probados para proyectar las 12 series del ron, en dólares, y por qué se descartaron.",
     "La Ridge con quiebre en 2022 solo tiene los cortes de 2023 y 2024 (h1 y h2): se usa como escenario «ritmo desde "
     "2022», no puede ser central. Los modelos del temario se corrieron en el ron solo en litros (Tabla siguiente). "
     "Fuente: reports/e_ron_validacion_detalle.csv y e_ron_modelos_ramses_detalle.csv."),
    (("mercado", "litros"), "desc_mer_l",
     "Modelos probados para proyectar el mercado, el tequila, el whisky y el vodka, en litros.",
     "Ningún modelo le gana al baseline en los 6 casos: la central en litros es el baseline. Fuente: "
     "reports/e_validacion_detalle_litros.csv y e_comparacion_modelos_detalle_litros.csv."),
    (("ron", "litros"), "desc_ron_l",
     "Modelos probados para proyectar las 12 series del ron, en litros.",
     "Los del temario son directos (sobre log(litros) con variables de calendario) o aprenden el residuo de la Ridge "
     "(«en residuos»). Fuente: reports/e_ron_validacion_detalle.csv, e_ron_modelos_ramses_detalle.csv y "
     "e_ron_otros_modelos_detalle.csv.")]:
    base = "ingenuo" if grupo == "mercado" else "baseline"
    cand = CAND_MER if grupo == "mercado" else CAND_RON
    central, tabs[clave] = tabla_descarte(clave, titulo, ev[(grupo, v)], base, cand,
                                          NOMBRE_DESC_MER if grupo == "mercado" else NOMBRE_DESC, nota)
    # la regla aplicada aquí elige el mismo modelo que la proyección oficial
    oficial = modelo_central[v][grupo]
    assert central == oficial or (central == base and oficial in ("ingenuo", "baseline")), (grupo, v, central, oficial)
    central_regla[(grupo, v)] = central

# T: embudo de la selección
filas = []
for (grupo, v), etq, n_series in [(("mercado", "venta_usd"), "Mercado, tequila, whisky y vodka (dólares)", 4),
                                  (("ron", "venta_usd"), "Ron, líneas, formatos y marcas (dólares)", 12),
                                  (("mercado", "litros"), "Mercado, tequila, whisky y vodka (litros)", 4),
                                  (("ron", "litros"), "Ron, líneas, formatos y marcas (litros)", 12)]:
    r = ev[(grupo, v)]
    base = "ingenuo" if grupo == "mercado" else "baseline"
    cand = CAND_MER if grupo == "mercado" else CAND_RON
    r = r.drop(index=base)
    es_cand = r.index.isin(cand)
    gana_todos = r[r["evaluable"] & (r[[f"m_todos_h{h}" for h in (1, 2, 3)]] > 0).all(axis=1)]
    cumplen = r[r["cumple"]]
    central = central_regla[(grupo, v)]
    filas.append([etq, str(n_series), f"{es_cand.sum()} + {(~es_cand).sum()}",
                  f"{gana_todos.index.isin(cand).sum()} + {(~gana_todos.index.isin(cand)).sum()}",
                  f"{cumplen.index.isin(cand).sum()} + {(~cumplen.index.isin(cand)).sum()}",
                  NOMBRE_MOD[central] if central != base else "Baseline (ningún candidato cumple)",
                  "—" if central == base else num(r.loc[central, "promedio"], 2)])
tabs["embudo"] = tabla("embudo", "Cuántos modelos se probaron en cada predicción y cuántos pasaron cada filtro de la regla.",
                       ["Predicción", "Series", "Modelos probados", "Le ganan al baseline (todos los cortes)",
                        "Además desde 2020 (cumplen)", "Central elegida", "Mejora promedio (pts)"], filas,
                       "Cada celda «a + b» separa candidatos (definidos antes de ver los resultados) y modelos de comparación. "
                       "«Le ganan» = mejora positiva en h1, h2 y h3. Además, en todas las predicciones se probó el baseline, "
                       "que es la referencia.", alinear=["l", "c", "c", "c", "c", "l", "r"])


def fila_regla(vs, mod, variable=None):
    r = regla(vs, mod, variable)
    celdas = []
    for periodo in ["todos los cortes", "cortes de 2020 en adelante"]:
        for h in [1, 2, 3]:
            x = r.loc[(periodo, h)]
            celdas.append(f"{num(x['mejora_pts'])} ± {num(x['mejora_de'])}")
    return [NOMBRE_MOD[mod]] + celdas + ["Sí" if cumple(vs, mod, variable) else "No"]


filas = [["<b>Mercado, tequila, whisky y vodka</b>"]]
filas += [fila_regla(vs_mer, x) for x in modelos_mer]
filas += [["<b>Ron, líneas, formatos y marcas</b>"]]
filas += [fila_regla(vs_ron, x, "venta_usd") for x in modelos_ron]
dest = {i for i, f in enumerate(filas) if f[0] == NOMBRE_MOD["ensamble"]}
tabs["regla"] = tabla("regla", "Mejora contra el baseline en puntos de MAPE (promedio ± desviación entre cortes), en dólares.",
                      ["Modelo", "Todos h1", "Todos h2", "Todos h3", "Desde 2020 h1", "Desde 2020 h2", "Desde 2020 h3",
                       "¿Cumple la regla?"], filas,
                      "La unidad es el corte: en cada corte se promedia el error de las series del grupo. Regla fijada "
                      "antes de ver los resultados: un modelo reemplaza al baseline solo si mejora en los seis casos.",
                      destacar=dest)

# T: proyecciones 2029 en dólares
filas = []
for s in ORDEN_SERIES:
    cc = c29_usd.loc[s]
    filas.append([nombre(s), usd_m(r25_usd[s]), usd_m(cc["valor"]), pct(cambio_29(s)),
                  f"{usd_m(cc['li_80'])} – {usd_m(cc['ls_80'])}",
                  pct((esc29["larga"].loc[s, "valor"] / r25_usd[s] - 1) * 100),
                  pct((esc29["reciente"].loc[s, "valor"] / r25_usd[s] - 1) * 100)])
dest = {ORDEN_SERIES.index("Bacardi")}
tabs["proyecciones"] = tabla("proyecciones", "Proyección a 2029 en dólares corrientes: central, intervalo al 80% y escenarios.",
                             ["Serie", f"Real {A1}", "Central 2029", "Cambio", "Intervalo 80%", "Ritmo 2012–2026",
                              "Ritmo desde 2022"], filas,
                             "Central: ensamble en las dos partes. Los escenarios son de modelos Ridge y no llevan intervalo. "
                             "Fuentes: data/proyecciones_2029.parquet y data/proyecciones_2029_ron.parquet.",
                             destacar=dest)

# T: cobertura conformal (ron, dólares, ensamble)
filas = []
for h in range(4):
    a = cob80[cob80["horizonte"] == h].iloc[0]
    b = cob95[cob95["horizonte"] == h].iloc[0]
    filas.append([f"h{h}" + (" (2029)" if h == 3 else ""), str(int(a["n_scores"])), f"±{num(a['q_relativo_pct'])}%",
                  pct(a["cobertura_pct"], 0, False), pct(a["cobertura_ramses_pct"], 0, False),
                  f"±{num(b['q_relativo_pct'])}%", pct(b["cobertura_pct"], 0, False)])
tabs["cobertura"] = tabla("cobertura", "Intervalo conformal del ron (central en dólares): ancho y cobertura dejando un corte fuera.",
                          ["Horizonte", "Scores", "Ancho 80% (f = 1)", "Cobertura 80%", "Cobertura 80%, cuantil por serie",
                           "Ancho 95%", "Cobertura 95%"], filas,
                          "El ancho de cada serie es el de la tabla por su factor f (Anexo). La cobertura se mide "
                          "recalculando q y f sin el corte que se evalúa.")

# T: quiebres
filas = []
for s in ["Malibu", "Tequila", "Bacardi", "Captain Morgan", "Ron"]:
    r = q.loc[(s, "litros")]
    tr_s = tr.loc[(s, "litros")]
    ritmos = "<br>".join(f"<span class='nw'>{int(x['desde'])}–{int(x['hasta'])}: {pct(x['crecimiento_anual_pct'])}</span>"
                         for _, x in tr_s.iterrows())
    alt = r["alternativas"] if isinstance(r["alternativas"], str) else "—"
    filas.append([s if s != "Ron" else "Ron (todo)", str(r["quiebres"]), num(r["bic_sin_quiebre"]), num(r["bic"]),
                  num(r["mejora_bic"]), alt, ritmos])
tabs["quiebres"] = tabla("quiebres", "Años de quiebre y ritmo anual de cada tramo, en litros (regresión por tramos con BIC).",
                         ["Serie", "Quiebres elegidos", "BIC sin quiebre", "BIC elegido", "Mejora de BIC",
                          "Alternativas a menos de 2 de BIC", "Crecimiento anual por tramo"], filas,
                         f"Cada quiebre cuenta como 3 parámetros: con ruido de 2%, la simulación da quiebres falsos en "
                         f"{num(falsos.loc[(0.02, 3), 'falsos_pct'], 0)}% de las rectas (contra "
                         f"{num(falsos.loc[(0.02, 2), 'falsos_pct'], 0)}% con 2 parámetros). Fuente: reports/f_quiebres.csv "
                         "y f_tramos.csv. Se probaron 0, 1 y 2 quiebres en todos los años posibles (al menos 3 años por tramo); "
                         "menor BIC es mejor.", alinear=["l", "c", "r", "r", "r", "c", "l"])

# T: calibración de la penalización del BIC
filas = []
for (ruido, k), x in falsos.sort_index().iterrows():
    filas.append([pct(ruido * 100, 0, False), str(k), pct(x["falsos_pct"], 0, False), pct(x["exacto_pct"], 0, False),
                  pct(x["cerca_pct"], 0, False),
                  "<b>Elegida</b>" if k == 3 else ("Descartada: muchos falsos" if x["falsos_pct"] > 20 else "Descartada")])
tabs["calibracion_bic"] = tabla("calibracion_bic", "Penalizaciones del BIC probadas por simulación: quiebres falsos y detección de quiebres verdaderos.",
                                ["Ruido anual", "Parámetros por quiebre", "Rectas con quiebre falso",
                                 "Quiebres verdaderos exactos", "A un año o menos", "Decisión"], filas,
                                "Rectas de 14 años sin quiebre (2% anual) y series con quiebres verdaderos en 2014 y 2020, como "
                                "Malibu, con ruido normal en logaritmos. 3 parámetros baja los falsos sin perder detección. "
                                "Fuente: reports/f_calibracion.csv.", alinear=["c", "c", "r", "r", "r", "l"],
                                destacar={i for i, k in enumerate(falsos.sort_index().index) if k[1] == 3})

# T: métodos de intervalo probados (ron, dólares, central)
filas = []
for col, col_s, nombre_m, dec in [
        ("cobertura_pct", "cobertura_80_pct", "Normalizado por serie (cuantil común × factor f de la serie)", "<b>Elegido</b>"),
        ("cobertura_comun_pct", "cobertura_comun_80_pct", "Ancho común para todas las series", "Descartado: falla por serie"),
        ("cobertura_ramses_pct", "cobertura_ramses_80_pct", "Cuantil con los errores de cada serie", "Descartado: cubre de más")]:
    c80, c95 = cob80[col], cob95[col]
    filas.append([nombre_m, f"{num(c80.min(), 0)}–{num(c80.max(), 0)}%", f"{num(cs_ens[col_s].min(), 0)}–{num(cs_ens[col_s].max(), 0)}%",
                  "100% (intervalo infinito)" if c95.min() >= 100 else f"{num(c95.min(), 0)}–{num(c95.max(), 0)}%", dec])
tabs["metodos_intervalo"] = tabla("metodos_intervalo", "Métodos de intervalo probados para la central del ron (dólares): cobertura dejando un corte fuera.",
                                  ["Método", "Cobertura 80%, por horizonte", "Cobertura 80%, por serie", "Cobertura 95%, por horizonte",
                                   "Decisión"], filas,
                                  "Nominal: 80% y 95%. Con 6 a 8 errores por serie, el cuantil al 80% es el error máximo y el del "
                                  "95% no existe. Fuente: reports/e_ron_conformal.csv y e_ron_conformal_series.csv.",
                                  alinear=["l", "c", "c", "c", "l"], destacar={0})

# T: tiendas continuas
filas = []
for s in ["Malibu", "Captain Morgan", "Ron", "Bacardi"]:
    r = malibu_cont.loc[s]
    filas.append([s if s != "Ron" else "Ron (todo)", miles(r["litros_inicio"]), miles(r["litros_fin"]),
                  pct(r["cambio_continuas_pct"]), miles(r["aporte_nuevas"]), miles(-r["perdida_salen"])])
tabs["continuas"] = tabla("continuas", "De dónde vino el cambio en litros de 2014 a 2021: tiendas continuas, nuevas y que salen.",
                          ["Serie", "Litros 2014", "Litros 2021", "Cambio en tiendas continuas", "Litros de tiendas nuevas",
                           "Litros de tiendas que salen"], filas,
                          f"Una tienda nueva compra en promedio {num(malibu_cont['ron_por_tienda_nueva'].iloc[0], 0)} L de ron al "
                          f"año, contra {num(malibu_cont['ron_por_tienda_continua'].iloc[0], 0)} L de una continua.")

# T: acciones
filas = []
for a in ORDEN_ACC:
    r = acc.loc[a]
    filas.append([r["nombre"], esc(r["comparable"]), pct(r["actual_venta_usd"] * 100, 1, False),
                  pct(r["meta_venta_usd"] * 100, 1, False), usd_m(r["segmento_venta_usd"]),
                  f"${r['valor_esperado_venta_usd'] / 1e3:,.0f} mil",
                  pct(r["pct_base_venta_usd"], 1, False), f"${r['gasto_maximo'] / 1e3:,.0f} mil"])
tabs["acciones"] = tabla("acciones", "Acciones para Bacardi: meta, tamaño del segmento en 2029 y valor esperado (dólares).",
                         ["Acción", "Comparable del dato (meta)", "Participación actual", "Meta", "Segmento 2029",
                          "Valor esperado 2029", "% de Bacardi 2029", "Gasto máximo anual"], filas,
                         "Valor esperado = (meta − participación actual) × segmento 2029 × efectividad (supuesto, "
                         f"{supuestos['efectividad']:.0%}). Gasto máximo = valor esperado / (1 + recargo del estado, Iowa Code "
                         f"§ 123.24) × margen (supuesto, {supuestos['margen_bacardi']:.0%}).",
                         alinear=["l", "l"] + ["r"] * 6)

# ---------- anexos
filas = []
for s in ORDEN_SERIES:
    cc = c29_l.loc[s]
    filas.append([nombre(s), miles(r25_l[s]), miles(cc["valor"]), pct(cambio_29(s, "litros")),
                  f"{miles(cc['li_80'])} – {miles(cc['ls_80'])}",
                  pct((esc29_l["larga"].loc[s, "valor"] / r25_l[s] - 1) * 100),
                  pct((esc29_l["reciente"].loc[s, "valor"] / r25_l[s] - 1) * 100)])
tabs["a_litros_proy"] = tabla("a_litros_proy", "Proyección a 2029 en litros (vista alternativa).",
                              ["Serie", f"Real {A1} (L)", "Central 2029 (L)", "Cambio", "Intervalo 80% (L)",
                               "Ritmo 2012–2026", "Ritmo desde 2022"], filas,
                              f"Central en litros: {modelo_central['litros']['mercado']} (baseline) en el mercado, tequila, "
                              f"whisky y vodka, donde ningún modelo cumple la regla; {modelo_central['litros']['ron']} en el ron.",
                              destacar={ORDEN_SERIES.index("Bacardi")})

filas = []
NOMBRE_VAR = {"actual": "Actual: marzo de 2020 a diciembre de 2021", "sin_pandemia": "Sin indicadora",
              "anios_completos": "Años completos 2020–2021", "2020_y_2021_separadas": "2020 y 2021 por separado",
              "con_resaca_2022": "Actual + resaca en 2022"}
for v, d in var_pand.items():
    d = d[d["horizonte"].between(1, 3)].copy()
    d["ape"] = d["error_pct"].abs()
    tab = d.groupby(["variante", "modelo", "horizonte"])["ape"].mean().groupby(["variante", "modelo"]).mean().unstack("modelo")
    filas.append([f"<b>{'Dólares' if v == 'venta_usd' else 'Litros'}</b>"] + [""] * 4)
    for var in NOMBRE_VAR:
        filas.append([NOMBRE_VAR.get(var, var)] + [num(tab.loc[var, x], 2) for x in ["ensamble", "ridge_var", "ridge_tendencia", "gbm_var"]])
tabs["a_pandemia"] = tabla("a_pandemia", "Sensibilidad a cómo entra la pandemia: MAPE promedio a 1–3 años, mercado, tequila, whisky y vodka.",
                           ["Variante", "Ensamble", "ridge_var", "Ridge tendencia", "gbm_var"], filas,
                           "No se cambió la variante oficial: elegirla después de ver estos cortes sería ajustar a la validación.")

filas = []
for _, r in cs_ens.sort_values("factor", ascending=False).iterrows():
    filas.append([r["serie"], num(r["factor"], 2), pct(r["cobertura_80_pct"], 0, False), pct(r["cobertura_95_pct"], 0, False),
                  pct(r["cobertura_comun_80_pct"], 0, False), pct(r["cobertura_ramses_80_pct"], 0, False)])
tabs["a_cobertura_series"] = tabla("a_cobertura_series", "Intervalo conformal normalizado por serie (ron, dólares): factor y cobertura.",
                                   ["Serie", "Factor f", "Cobertura 80%", "Cobertura 95%", "80%, ancho común",
                                    "80%, cuantil por serie"], filas)

sp = sens.pivot_table(index="caso", columns="accion", values="valor_esperado_venta_usd")[ORDEN_ACC]
orden_casos = ["Central", "efectividad baja", "efectividad alta", "margen_bacardi baja", "margen_bacardi alta",
               "brecha baja", "brecha alta", "segmento li_80", "segmento ls_80", "segmento escenario reciente"]
NOMBRE_CASO = {"Central": "Central", "efectividad baja": "Efectividad −50%", "efectividad alta": "Efectividad +50%",
               "margen_bacardi baja": "Margen −50%", "margen_bacardi alta": "Margen +50%", "brecha baja": "Brecha −50%",
               "brecha alta": "Brecha +50%", "segmento li_80": "Segmento en el límite inferior (80%)",
               "segmento ls_80": "Segmento en el límite superior (80%)", "segmento escenario reciente": "Segmento con el ritmo desde 2022"}
filas = [[NOMBRE_CASO[cn]] + [f"${sp.loc[cn, a] / 1e3:,.0f} mil" for a in ORDEN_ACC] for cn in orden_casos if cn in sp.index]
tabs["a_sensibilidad"] = tabla("a_sensibilidad", "Sensibilidad del valor esperado de cada acción en 2029 (dólares).",
                               ["Caso"] + [acc.loc[a, "nombre"] for a in ORDEN_ACC], filas,
                               "El margen cambia el gasto máximo, no el valor esperado.")

filas = [[f"<code>{a}</code>", b, c] for a, b, c in [
    ("src/00_descargar.py → 01_convertir_parquet.py → 05_exportar_dataset.py", "Descarga, limpieza y tablas mensuales de data/",
     "Necesita el dato completo (~35 M filas, fuera del repo)"),
    ("src/06_eda_exploracion.py", "Parte 1: EDA → reports/eda_exploracion.html", "Solo data/"),
    ("src/e_proyecciones/ (validacion → proyeccion → comparar_modelos → graficas)", "Parte 3: mercado, tequila, whisky y vodka", "~1 min"),
    ("src/e_proyecciones_ron/ (validacion → proyeccion → otros_modelos → modelos_ramses → graficas → informe)",
     "Parte 3: ron, líneas, formatos y marcas", "~10 min"),
    ("src/f_tendencias/ (tendencias → informe)", "Parte 4: qué movió las tendencias", "~10 s"),
    ("src/d_negocio/ (acciones → informe)", "Parte 5: acciones para Bacardi", "~5 s"),
    ("src/reporte/reporte.py", "Este reporte → reports/reporte_final.html", "~10 s"),
    ("python -m pytest", "Pruebas automáticas (sin fuga, identidades, contratos)", "~3 min"),
]]
tabs["a_scripts"] = tabla("a_scripts", "Cómo se reproduce cada parte (desde la raíz del repositorio).",
                          ["Script", "Qué produce", "Notas"], filas, alinear=["l", "l", "l"])

# =================================================================== texto
c_ron, c_mer = modelo_central["venta_usd"]["ron"], modelo_central["venta_usd"]["mercado"]
r_ens = regla(rv_ron, "ensamble")
r_ens_mer = regla(vs_mer, "ensamble")
pt_caida_ron = caida["ron"] / caida_tot * 100
pt_caida_mez = caida["mezcla"] / caida_tot * 100
pt_caida_den = caida["dentro"] / caida_tot * 100
mal_tr = tr.loc[("Malibu", "litros")]
teq_tr = tr.loc[("Tequila", "litros")]
teq_desc = desc.loc[("Tequila", A0, A1, "Tequila")]
v_acc = {a: acc.loc[a, "valor_esperado_venta_usd"] for a in ORDEN_ACC}
min_ga, max_ga = acc["gasto_maximo"].min(), acc["gasto_maximo"].max()
ron_mapes = {mod: mape_tab(vr_usd, mod, 3) for mod in ["baseline", "ensamble"]}

portada = f"""
<section class="portada">
  <p class="inst">{INSTITUCION}</p>
  <p class="curso">{CURSO}<br>{PROFESOR}</p>
  <h1>{TITULO}</h1>
  <p class="subtitulo">{SUBTITULO}</p>
  <p class="tipo">Proyecto final · Reporte escrito</p>
  <div class="integrantes"><p class="etq">Integrantes del equipo</p>
  {''.join(f'<p>{esc(n)}</p>' for n in INTEGRANTES)}</div>
  <p class="fecha">{SEMESTRE}<br>{FECHA}</p>
  <p class="repo">Repositorio: <a href="{REPO}">{REPO}</a></p>
</section>"""

indice = """
<nav class="indice"><h2>Contenido</h2><ol>
<li><a href="#s2">Resumen ejecutivo</a></li><li><a href="#s3">Introducción y contexto del problema</a></li>
<li><a href="#s4">Formulación del problema y objetivos</a></li><li><a href="#s5">Descripción de las fuentes de datos</a></li>
<li><a href="#s6">Análisis exploratorio</a></li><li><a href="#s7">Preparación e ingeniería de variables</a></li>
<li><a href="#s8">Metodología y modelos utilizados</a></li><li><a href="#s9">Estrategia de evaluación y validación</a></li>
<li><a href="#s10">Resultados y comparación de modelos</a></li><li><a href="#s11">Interpretación y discusión</a></li>
<li><a href="#s12">Conclusiones y recomendaciones</a></li><li><a href="#s13">Limitaciones y posibles extensiones</a></li>
<li><a href="#s14">Referencias bibliográficas</a></li><li><a href="#s15">Anexos</a></li></ol>
<p class="nota">La numeración de las secciones sigue la estructura sugerida en los lineamientos del proyecto
(la sección 1 es la portada).</p></nav>"""

s2 = f"""
<section id="s2"><h2>2. Resumen ejecutivo</h2>
<p><b>Problema.</b> El ron Bacardi pierde terreno en Iowa: de {A0} a {A1} su venta pasó de {usd_m(bac.loc[A0, 'venta_usd'])}
a {usd_m(bac.loc[A1, 'venta_usd'])} ({pct(cambio(bac['venta_usd']), 0)}) mientras el mercado de destilados creció
{pct(cambio(mercado['venta_usd']), 0)}. La pregunta que contestamos, con enfoque de consultoría, es hacia dónde va la marca
y lo que la rodea de aquí a 2029, qué movió las tendencias y qué acciones le convienen.</p>
<p><b>Datos.</b> Iowa Liquor Sales: cada venta del estado, único mayorista de destilados, a cada tienda, de enero de {A0}
a {MESES_ES[ULTIMO_MES.month - 1]} de {ULTIMO_MES.year} ({num(FILAS_DATO_COMPLETO / 1e6, 1)} millones de líneas de factura
después de limpiar), resumidas en series mensuales del mercado, las categorías, el ron, sus líneas, sus formatos y sus marcas.</p>
<p><b>Método.</b> Planteamos la proyección como un problema de regresión supervisada con variables temporales (tendencia,
estacionalidad, días hábiles, pandemia y rezagos a 12 meses). Comparamos un baseline (repetir el último año), los modelos
propios y los 14 modelos de regresión del temario con una validación de origen móvil en la misma posición que la proyección
real (cortes en octubre de 2017 a 2024, horizontes de 0 a 3 años). Elegimos la proyección central con una regla fijada antes
de ver los resultados y la acompañamos de intervalos conformales al 80%.</p>
<p><b>Resultados.</b></p>
<ul>
<li><b>Bacardi seguirá cayendo:</b> de {usd_m(bac_25)} en {A1} a <b>{usd_m(bac_29)} en 2029 ({pct(cambio_29('Bacardi'))})</b>,
con un intervalo al 80% de {usd_m(bac_li)} a {usd_m(bac_ls)}. En litros la caída es mayor ({pct(cambio_29('Bacardi', 'litros'))}).
El ron en conjunto baja {pa(cambio_29('Ron'))} en dólares, mientras el mercado sube {pct(cambio_29('mercado'))} y el tequila
{pct(cambio_29('tequila'))}.</li>
<li><b>La caída es de categoría y de línea, no de precio ni de distribución.</b> Bacardi está en más tiendas que nunca
({pct(cambio(tiendas_bac), 0)} desde {A0}), pero vive en el ron blanco ({num(bac_blanco, 0)}% de sus litros), la línea que más se encoge,
y casi no está en el especiado, donde está el {num(esp_del_ron, 0)}% del ron.</li>
<li><b>El modelo que mejor predice es simple.</b> Ningún modelo flexible (árboles, boosting, SVR, KNN, redes) le gana al
baseline desde 2020; la central en dólares es el promedio del baseline y una Ridge sobre crecimientos, que en la práctica
«crece a la mitad del ritmo histórico». Su ventaja sobre el baseline es pequeña frente a la dispersión entre cortes.</li>
<li><b>Malibu creció quitándole litros a otras marcas en las mismas tiendas</b> ({pct(malibu_cont.loc['Malibu', 'cambio_continuas_pct'], 0)}
de 2014 a 2021, contra {pct(malibu_cont.loc['Bacardi', 'cambio_continuas_pct'], 0)} de Bacardi).</li>
</ul>
<p><b>Recomendación.</b> Ninguna acción sola compensa la caída proyectada ({usd_m(abs(caida_bac_usd))} menos que en {A1}). La que más vale es
<b>recuperar el ron saborizado</b> (${v_acc['saborizado'] / 1e3:,.0f} mil de venta esperada en 2029, con 50% de efectividad
supuesta), seguida de la <b>botella de 1.75 L</b> (${v_acc['1.75 L'] / 1e3:,.0f} mil) y la <b>conveniencia</b>
(${v_acc['conveniencia'] / 1e3:,.0f} mil). No recomendamos apostar al especiado. El orden no cambia en ningún caso del
análisis de sensibilidad.</p>
<p><b>Advertencia principal.</b> En la validación de 2023–2025 todos los modelos sobreestimaron: a 3 años, la central del ron
se pasó {pct(sesgo_reciente.loc['ensamble', '2023-2025'], 0)}. Si la caída reciente continúa, la cifra de 2029 se queda corta
y el escenario relevante es el de «ritmo desde 2022» (Bacardi {pct((esc29['reciente'].loc['Bacardi', 'valor'] / bac_25 - 1) * 100)}).</p>
</section>"""

s3 = f"""
<section id="s3"><h2>3. Introducción y contexto del problema</h2>
<p>Iowa es uno de los estados de control de Estados Unidos: el estado, a través de la Iowa Alcoholic Beverages Division
(ABD), es el único mayorista de destilados y publica cada venta que hace a cada tienda con licencia Clase E. Eso convierte a
Iowa en un laboratorio poco común: se puede seguir, mes a mes y tienda por tienda, la venta de cada marca durante más de una
década, algo que en el resto del país solo se ve en estimaciones de la industria [11].</p>
<p>El mercado de destilados de Iowa creció {pct(cambio(mercado['venta_usd']), 0)} en dólares de {A0} a {A1}, pero en litros
solo {pct(cambio(mercado['litros']), 0)}: buena parte del crecimiento es precio (Figura 1). Dentro de ese mercado el ron va en
sentido contrario: su participación en dólares bajó de {num(part_ron.loc[A0])}% a {num(part_ron.loc[A1])}% y desde {anio_teq_rebasa}
el tequila lo rebasa en dólares. La caída no es local: el volumen de ron en Estados Unidos cayó cerca de 21% entre 2021 y 2025,
concentrada en el ron blanco que se vende para llevar [21], la misma categoría que miden estos datos.</p>
<p>Bacardi es la marca histórica del ron blanco. En Iowa su venta bajó {pa(cambio(bac['venta_usd']), 0)} en dólares y
{pa(cambio(bac['litros']), 0)} en litros desde {A0}, y su participación dentro del ron pasó de {num(part_bac.loc[A0])}% a
{num(part_bac.loc[A1])}%. Para quien administra la marca, la pregunta relevante no es solo cuánto venderá, sino si la caída
es de la marca o del segmento donde compite, y en qué segmentos vale la pena invertir.</p>
<p><b>Relevancia.</b> Una proyección validada, con su incertidumbre, sirve para dimensionar cuánto vale cada acción posible
antes de gastar en ella. El proyecto se plantea como un ejercicio de consultoría analítica: diagnosticar, proyectar,
explicar y recomendar con evidencia del propio dato.</p>
<p><b>Evolución del planteamiento.</b> El plan inicial suponía que la caída se debía a la ejecución en tienda y proponía un
pronóstico mensual de 2027 y un clasificador de tiendas en riesgo. El análisis exploratorio mostró que la caída se explica
casi toda por la categoría y por la línea de ron (sección 6), así que el equipo replanteó el problema hacia las proyecciones
por segmento. Los modelos del plan inicial se conservan en el historial del repositorio.</p>
</section>"""

s4 = f"""
<section id="s4"><h2>4. Formulación del problema y objetivos</h2>
<p><b>Objetivo general.</b> Proyectar a 2029 la venta en dólares del ron Bacardi y de los segmentos que lo rodean, con un
modelo validado fuera de muestra y con intervalos de incertidumbre, y traducir esas proyecciones en acciones dimensionadas
para la marca.</p>
<p><b>Objetivos específicos.</b></p>
<ol>
<li>Diagnosticar de dónde viene la caída de Bacardi: precio, distribución, rotación, categoría o línea (sección 6).</li>
<li>Proyectar 2026–2029 el mercado, el tequila, el whisky, el vodka, el ron, sus cuatro líneas, sus cinco formatos y tres
marcas (Bacardi, Captain Morgan y Malibu): 17 series en total (secciones 8 a 10).</li>
<li>Elegir la proyección central con una regla objetiva fijada antes de ver los resultados, y cuantificar su incertidumbre
con intervalos conformales.</li>
<li>Ubicar cuándo y por dónde cambiaron las tendencias de Malibu y del tequila, las dos historias de crecimiento del periodo.</li>
<li>Dimensionar en dólares de 2029 cuatro acciones para Bacardi, con supuestos explícitos y análisis de sensibilidad.</li>
</ol>
<p><b>Preguntas.</b> P1: ¿la caída de Bacardi es de la marca o del segmento? P2: ¿cuánto venderá Bacardi en 2029 y con qué
incertidumbre? P3: ¿qué movió las tendencias que sí crecieron? P4: ¿qué acción vale más y cuánto se puede gastar en ella?</p>
<p><b>Formulación como problema de aprendizaje.</b> Para cada serie <i>i</i> y mes <i>t</i>, el objetivo es
y<sub>i,t</sub> = venta en dólares (o su logaritmo, o su crecimiento interanual), y las variables explicativas son funciones
del calendario y de la historia conocida hasta el corte. Es aprendizaje supervisado de regresión: se aprende
f(x<sub>t</sub>) ≈ y<sub>t</sub> con los meses hasta el corte y se evalúa en los años siguientes. Lo que se entrega es el total
anual de 2026 a 2029.</p>
<p><b>Por qué aprendizaje de máquina.</b> Extrapolar a ojo la tendencia de cada serie no dice qué tan confiable es ni contra
qué se compara. El enfoque de aprendizaje estadístico aporta tres cosas: (1) un baseline explícito contra el que cualquier
modelo tiene que ganar; (2) la selección de modelo por error fuera de muestra, en las mismas condiciones en que se usará, y no
por ajuste dentro de muestra; y (3) intervalos con cobertura medida (predicción conformal). Por el principio de «no hay
almuerzo gratis» [8], no se supone de antemano qué familia de modelos funciona: se comparan con la misma validación.</p>
<p><b>Variable principal: dólares.</b> El caso de negocio se mide en dinero, así que el titular está en dólares corrientes.
Los litros se proyectan igual y aparecen como comparación y en el Anexo A, porque los dólares mezclan volumen y precio.</p>
<p><b>Horizonte: 2029.</b> Se proyecta el cierre de 2026 y los años 2027 a 2029. Un horizonte a 2030 dejaba solo 4 cortes de
validación a 4 o 5 años, insuficientes para comparar modelos.</p>
</section>"""

s5 = f"""
<section id="s5"><h2>5. Descripción de las fuentes de datos</h2>
<p><b>Fuente principal.</b> <i>Iowa Liquor Sales</i>, publicada por la Iowa Alcoholic Beverages Division en el Iowa Data Hub
[11]. Cada registro es una línea de factura del estado a una tienda: fecha, tienda, condado, categoría, proveedor, producto,
tamaño de botella, botellas, litros y dólares. Cubre del 3 de enero de {A0} al 30 de {MESES_ES[ULTIMO_MES.month - 1]} de
{ULTIMO_MES.year}. Después de quitar duplicados quedan {FILAS_DATO_COMPLETO:,} líneas. La Tabla {TABLAS.index('variables_dato') + 1}
resume las variables que se usan.</p>
{tabs['variables_dato']}
<p><b>Qué mide y qué no.</b> Son ventas del estado a las tiendas (<i>sell-in</i>), no ventas al consumidor final. No incluye
bares ni restaurantes, ni cerveza o vino, y solo cubre Iowa. La venta en dólares es lo que la tienda le paga al estado, en
dólares corrientes.</p>
<p><b>Tablas de trabajo.</b> El dato completo vive fuera del repositorio por su tamaño. Los scripts de preparación lo resumen en
dos tablas mensuales que sí están en el repositorio y de las que sale todo el análisis:</p>
<ul>
<li><code>data/iowa_mensual_marca.parquet</code>: mes × familia × línea de ron × marca × proveedor × formato × canal
({len(m):,} filas), con dólares, litros, botellas y tiendas activas.</li>
<li><code>data/iowa_mensual_tienda_ron.parquet</code>: mes × tienda × grupo de marca de ron ({len(t):,} filas).</li>
</ul>
<p><b>Fuentes complementarias.</b> El índice de precios al consumidor de EE. UU. (CPIAUCSL, FRED [12]) para expresar precios en
términos reales; el Iowa Code § 123.24 [13] para el recargo del estado en la parte 5; y fuentes de la industria (IWSR,
DISCUS, NielsenIQ, comunicados de las empresas) para contrastar lo que muestran los datos [14–24]. Las fuentes externas no
entran a los modelos: sirven para fechar lanzamientos y para comparar Iowa con el resto del país.</p>
</section>"""

s6 = f"""
<section id="s6"><h2>6. Análisis exploratorio</h2>
<p>El análisis exploratorio completo es un reporte interactivo (<code>reports/eda_exploracion.html</code>). Aquí se resumen los
hallazgos que definieron el problema. La Tabla {TABLAS.index('eda') + 1} da el punto de partida.</p>
{tabs['eda']}
<h3>6.1 El mercado crece en dólares; el ron no</h3>
<p>La Figura 1 compara el crecimiento de cada categoría. El tequila multiplicó su venta, el whisky y el vodka acompañan al
mercado, y el ron es la única categoría grande que termina casi donde empezó; Bacardi termina muy por debajo.</p>
{figs['indice']}
<h3>6.2 No es precio: el precio real de Bacardi bajó</h3>
<p>El precio promedio por litro de Bacardi subió {pct(cambio(precio_bac), 0)} de {A0} a {A1}, menos que el del resto del ron
({pct(cambio(precio_resto), 0)}) y mucho menos que la inflación ({pct(inflacion, 0)}). En términos reales, Bacardi es
{num(abs(precio_bac_real), 0)}% más barato que en {A0} y aun así pierde volumen: la caída no se explica por un precio más alto.</p>
<h3>6.3 No es distribución: es rotación</h3>
<p>Las tiendas que compran Bacardi crecieron de {tiendas_bac.loc[A0]:,} a {tiendas_bac.loc[A1]:,}, pero cada una le compra
{num(abs(cambio(litros_tienda_bac)), 0)}% menos litros (Figura 2). En la parte 4 se muestra que las tiendas nuevas, sobre todo
de conveniencia, son mucho más chicas; aun así, Bacardi pierde litros en las tiendas de siempre.</p>
{figs['tiendas']}
<h3>6.4 La línea de ron explica casi toda la caída</h3>
<p>El ron se divide en cuatro líneas (Tabla {TABLAS.index('lineas') + 1}). El blanco es la que más cae
({pct(cambio(L_.loc['Blanco']), 0)}) y es el {num(bac_blanco, 0)}% de Bacardi. El especiado es el {num(esp_del_ron, 0)}% de los
litros de ron, y Bacardi tiene el {num(bac_en_esp, 1)}% de esa línea. La Figura 3 reparte los {miles(abs(caida_tot))} litros que
perdió Bacardi: {num(pt_caida_ron, 0)}% se debe a que cayó todo el ron, {num(pt_caida_mez, 0)}% a que sus líneas cayeron más que
el resto y solo {num(pt_caida_den, 0)}% a participación perdida dentro de sus líneas. Desde 2019 esa última parte es
{'positiva' if caida_2019['dentro'] > 0 else 'negativa'} ({caida_2019['dentro'] / 1e3:+,.0f} mil L): dentro de sus líneas, Bacardi
ya {'no pierde terreno' if caida_2019['dentro'] > 0 else 'sigue perdiendo terreno'}.</p>
{tabs['lineas']}
{figs['cascada']}
<h3>6.5 Formatos, canal y estacionalidad</h3>
<ul>
<li><b>Formatos:</b> los minis (≤100 ml) son el {num(minis_mercado.loc[A1], 0)}% de las botellas del mercado en {A1} y solo el
{num(minis_bac.loc[A1], 1)}% de las de Bacardi.</li>
<li><b>Canal:</b> los litros de ron en tiendas de conveniencia y gasolineras crecieron {pct(cambio(conv), 0)} desde {A0}; ahí
Bacardi pasó de {num(conv_bac.loc[A0] / conv.loc[A0] * 100, 0)}% a {num(conv_bac.loc[A1] / conv.loc[A1] * 100, 0)}% de los litros de ron.</li>
<li><b>Estacionalidad:</b> diciembre vende {num((dic_ratio - 1) * 100, 0)}% más que el mes promedio; por eso los modelos llevan
indicadoras de mes y días hábiles.</li>
</ul>
<p><b>Qué deja el EDA para el modelado.</b> (1) La unidad relevante es el segmento, no la tienda: por eso se proyectan las
líneas, los formatos y las marcas. (2) Las series tienen tendencia, estacionalidad, un salto en 2020–2021 y un cambio de
tendencia desde 2022: el modelo tiene que separar esos componentes. (3) El registro de los minis cambia en agosto de 2019 y
debe tratarse como un quiebre de medición.</p>
</section>"""

s7 = f"""
<section id="s7"><h2>7. Preparación e ingeniería de variables</h2>
<h3>7.1 Calidad de los datos y tratamiento</h3>
<p>La Tabla {TABLAS.index('limpieza') + 1} lista las inconsistencias encontradas y cómo se trataron. Dos de ellas cambian
resultados si se ignoran: los duplicados de 2021 y 2025 y el cambio de registro de los minis.</p>
{tabs['limpieza']}
<p><b>Valores faltantes.</b> Las series mensuales no tienen meses faltantes ni en cero ({N_MESES} meses de enero de {A0} a
{MESES_ES[ULTIMO_MES.month - 1]} de {ULTIMO_MES.year}). El código verifica esa condición y se detiene si no se cumple, en
lugar de interpolar. Las columnas de precio por botella, vacías la mayor parte del periodo, no se imputan: se reemplazan por
dólares entre litros.</p>
<p><b>Variables derivadas.</b> De la descripción del producto se obtiene la marca (lista curada de 100 marcas por prefijo);
de la categoría, la familia (ron, tequila, whisky, vodka…) y la línea de ron (blanco, especiado, saborizado, oro / añejo); del
tamaño de botella, el formato; y del nombre de la tienda, el canal (supermercado, licorería, conveniencia, club de precios,
farmacia, otro).</p>
<h3>7.2 De transacciones a series</h3>
<p>Se suma la venta por mes para cada una de las 17 series. Se modela el <b>mes</b> y se suman los meses de cada año: así se
usan los diez meses reales de {ULTIMO_MES.year} y el total de {ULTIMO_MES.year} es «enero–octubre real + noviembre–diciembre
proyectado». Más meses no son más información sobre la tendencia de varios años: esa información la dan los años (14) y los
cortes de validación (8), y eso limita la complejidad que se puede estimar.</p>
<h3>7.3 Ingeniería de variables</h3>
<p>La Tabla {TABLAS.index('variables_modelo') + 1} resume las variables. Siguen las recomendaciones del curso para series
temporales [notas 4.8.1]: tendencia, indicadoras de mes, días hábiles y festivos, una indicadora de la pandemia, rezagos y
cambios a 12 meses.</p>
{tabs['variables_modelo']}
<p><b>Transformaciones y su justificación.</b></p>
<ul>
<li><b>Logaritmo del objetivo.</b> Las ventas cambian en proporción: en log, la tendencia es un porcentaje anual constante, la
proyección nunca es negativa y el error es relativo, comparable entre series grandes y chicas. Al volver a la escala original
con exp se obtiene la mediana, no la media; con errores de ±10% la diferencia es menor a 1%.</li>
<li><b>Crecimientos interanuales.</b> Para los modelos de árboles y para el <code>ridge_var</code>, el objetivo es
g<sub>t</sub> = log y<sub>t</sub> − log y<sub>t−12</sub>. Los árboles no extrapolan: fuera del rango visto repiten el valor de la
hoja extrema [notebook 08]. Modelar crecimientos (que sí se repiten en el rango histórico) evita pedirles una extrapolación.</li>
<li><b>Estandarización dentro del <code>Pipeline</code>.</b> La media y la desviación del escalador se calculan solo con los
meses de entrenamiento de cada corte, nunca con toda la serie.</li>
</ul>
</section>"""

s8 = f"""
<section id="s8"><h2>8. Metodología y modelos utilizados</h2>
<p>El proyecto tiene cinco partes. La parte 1 es el EDA (sección 6); la parte 2, el efecto de la pandemia, quedó integrada en
los modelos de la parte 3. Las partes 3 a 5 son el núcleo metodológico:</p>
<ol>
<li><b>Parte 3, proyecciones:</b> modelos de regresión con variables temporales para las 17 series, con validación
temporal, regla de selección y predicción conformal.</li>
<li><b>Parte 4, qué movió las tendencias:</b> regresión por tramos para fechar los quiebres y descomposiciones contables para
ubicar por dónde llegó el crecimiento.</li>
<li><b>Parte 5, acciones:</b> valor de cada acción en 2029 a partir de las proyecciones y de un comparable observado en el dato.</li>
</ol>
<h3>8.1 Modelos de la parte 3</h3>
{tabs['modelos']}
<p><b>Baseline.</b> Repetir los últimos 12 meses observados es el equivalente temporal del <code>DummyRegressor</code> del
curso: no aprende nada, pero es difícil de vencer en series con poca estructura predecible. Todo modelo tiene que ganarle.</p>
<p><b>Ridge con tendencia.</b> Una regresión por serie sobre log(y) con tendencia, indicadoras de mes, días hábiles, festivos y
pandemia, con penalización L2 (RSS + α‖β‖², [6]). Se usa en tres versiones: con todos los meses desde {A0} (escenario «ritmo
2012–2026»), con una segunda pendiente desde enero de 2022 (escenario «ritmo desde 2022») y con una ventana móvil de 5 años.
α se elige entre 13 valores de 10⁻³ a 10³ con <code>GridSearchCV</code> y <code>TimeSeriesSplit(5)</code>.</p>
<p><b>Ridge sobre crecimientos (<code>ridge_var</code>).</b> Predice el crecimiento interanual de cada serie con los crecimientos
de hace 12 meses de todas las series del grupo (la estructura de un VAR en el rezago estacional), más el cambio de la
pandemia y de los días hábiles. Se proyecta de forma recursiva, año por año, con y<sub>t</sub> = y<sub>t−12</sub> · exp(ĝ<sub>t</sub>).</p>
<p><b>Ensamble.</b> El promedio mes a mes del baseline y del <code>ridge_var</code>. Combina un modelo con sesgo a la baja en
series que crecen (el baseline no crece) con uno que extrapola el crecimiento promedio. Es una forma simple del principio de
los ensambles: promediar modelos con errores distintos reduce la varianza [notebook 16].</p>
<p><b>Modelos de árboles, KNN, SVR y redes.</b> Se prueban en dos marcos donde no tienen que extrapolar: sobre crecimientos
(panel de series) y sobre los residuos de la Ridge. Sus hiperparámetros también se eligen con validación temporal dentro del
entrenamiento de cada corte. Las semillas aleatorias se fijan en 42.</p>
<p><b>Escenarios.</b> Además de la central, se reportan dos escenarios de la Ridge: «ritmo 2012–2026» y «ritmo desde 2022». No
llevan intervalo: responden «qué pasa si sigue este ritmo», no «qué es lo más probable».</p>
<h3>8.2 Predicción conformal</h3>
<p>El intervalo de la central es <i>split conformal</i> [9, 10, notebook 18] con los errores de validación como conjunto de
calibración. El score de no conformidad es |log(proyectado) − log(real)| del total anual. Para cada horizonte se toma el
cuantil de orden ⌈(n+1)(1−α)⌉/n y el intervalo es proyectado × exp(±q). Como las series del ron tienen volatilidades muy
distintas, sus scores se normalizan por un factor f de cada serie (el error medio de la serie entre el de todas) y el
intervalo de la serie es exp(±q·f). Con 4 series, la parte del mercado calcula el cuantil con los errores de cada serie.
El cuantil no se deja bajar con el horizonte.</p>
<h3>8.3 Métodos de la parte 4</h3>
<p><b>Año de quiebre.</b> Regresión lineal continua por tramos sobre el log de la serie anual de {A0} a {A1}, con 0, 1 o 2
quiebres y al menos 3 años por tramo; el número y la posición se eligen por BIC [7]. Una simulación con rectas sin quiebre y
ruido de 2–3% calibró la penalización: contar cada quiebre como 3 parámetros deja la tasa de quiebres falsos en
{num(falsos.loc[(0.02, 3), 'falsos_pct'], 0)}%.</p>
<p><b>Por dónde llegó el crecimiento.</b> Identidades multiplicativas cuyos logaritmos suman exacto: venta = litros × precio;
precio = precio dentro de cada marca o formato × mezcla; litros = tiendas que compran ron × cobertura × litros por tienda. Además,
el cambio en litros se separa entre tiendas continuas, nuevas y que salen. Son cuentas contables: dicen dónde está el cambio,
no por qué ocurrió.</p>
<h3>8.4 Método de la parte 5</h3>
<p>Para cada acción, la meta es una participación de Bacardi que ya se observó en el dato (un comparable), y su valor en 2029
es (meta − participación de {A1}) × tamaño del segmento en 2029 según la central de la parte 3. El valor esperado multiplica por
una efectividad supuesta de {supuestos['efectividad']:.0%}. Lo que recibe Bacardi es la venta del estado dividida entre 1.5 (el
recargo máximo promedio del estado, Iowa Code § 123.24 [13]), y el gasto máximo anual que se paga es eso por un margen supuesto
de {supuestos['margen_bacardi']:.0%}. No se inventa un costo. La sensibilidad mueve un factor a la vez.</p>
</section>"""

r_e = lambda p, h: r_ens.loc[(p, h)]  # noqa: E731
s9 = f"""
<section id="s9"><h2>9. Estrategia de evaluación y validación</h2>
<h3>9.1 Partición de los datos: origen móvil</h3>
<p>En series de tiempo una partición aleatoria (<code>train_test_split</code> o <code>KFold</code> barajado) mete el futuro en el
entrenamiento: es fuga de información [notas 2.10]. Usamos una <b>validación de origen móvil</b> [5]: para cada año de corte
T = 2017, …, 2024 se entrena solo con los meses hasta <b>octubre</b> de T y se proyectan los totales anuales de T (horizonte 0:
diez meses reales y dos proyectados) y de T+1 a T+3, hasta 2025. El corte en octubre reproduce exactamente la posición de la
proyección real, que parte de octubre de {ULTIMO_MES.year}: 2026 se valida como horizonte 0 y 2029 como horizonte 3 (Figura 4).
Hay 8 cortes a 0 y 1 año, 7 a 2 años y 6 a 3 años.</p>
{figs['esquema']}
<h3>9.2 Métricas</h3>
<ul>
<li><b>MAPE del total anual</b>: el error porcentual absoluto medio. Es la métrica natural para comparar series de tamaños muy
distintos (de los {usd_m(r25_usd['Ron mini (≤100 ml)'])} de los minis a los {usd_m(r25_usd['mercado'], 0)} del mercado), y
ninguna serie se acerca a cero, que es donde el MAPE se vuelve inestable [notebook 07].</li>
<li><b>Sesgo</b>: el error porcentual con signo (positivo = sobreestimó). Distingue un modelo impreciso de uno sistemáticamente
optimista.</li>
<li><b>Mejora contra el baseline</b>, en puntos de MAPE, con el <b>corte como unidad</b>: las series de un grupo no son
independientes (el mercado contiene a sus categorías y el ron a sus líneas), así que en cada corte se promedia el error de las
series y la dispersión se mide entre cortes.</li>
</ul>
<h3>9.3 Regla de selección, fijada antes de ver los resultados</h3>
<p>Un modelo reemplaza al baseline como proyección central solo si su mejora promedio es positiva en los horizontes 1, 2 y 3,
<b>tanto con todos los cortes como con los cortes de 2020 en adelante</b>. El segundo periodo protege contra elegir un modelo
que funcionaba antes del cambio de tendencia y ya no. Si varios cumplen, gana el de mayor mejora promedio. La regla se
programó (<code>elegir_central</code>) antes de comparar los modelos, y se aplica igual a cada grupo de series: cada parte usa
el modelo que mejor predice sus propias series.</p>
<p>La Tabla {TABLAS.index('criterios') + 1} resume todas las medidas que se usaron para evaluar los modelos y cuál de ellas
descarta a un modelo. Las cinco primeras forman la regla y se aplican en orden: primero se exige evidencia suficiente,
luego ganarle al baseline con todos los cortes, luego seguir ganándole desde 2020, luego que el modelo sea un candidato
definido de antemano y, al final, el desempate. El MAPE y el sesgo no descartan por sí solos: describen el error.</p>
{tabs['criterios']}
<h3>9.4 Prevención de fuga de información</h3>
<ul>
<li>Cada modelo descarta todo lo posterior al corte antes de ajustar.</li>
<li>El escalador, α y los hiperparámetros de los árboles se eligen con <code>TimeSeriesSplit</code> dentro de los meses de
entrenamiento de cada corte.</li>
<li>Las variables (calendario, pandemia, tendencia) se conocen a futuro; los rezagos a 12 meses son reales solo antes del
corte y, después, son la propia proyección.</li>
<li>Una prueba automática multiplica por 3 todos los datos posteriores al corte y verifica que la proyección no cambia, para
cada modelo y variable. Si hubiera fuga, cambiaría.</li>
</ul>
<h3>9.5 Riesgos de generalización</h3>
<p>(1) <b>Pocos cortes</b>: 6 a 8 por horizonte; las diferencias pequeñas entre modelos no son concluyentes. (2) <b>Cambio de
régimen</b>: la caída desde 2022 cae dentro de la validación, así que el pasado no es del todo representativo del futuro;
por eso la regla exige ganar también desde 2020. (3) <b>Comparaciones múltiples</b>: con 20 modelos en la comparación, alguno
gana por suerte; por eso la central solo se elige entre los modelos definidos de antemano y los demás quedan como comparación.
(4) <b>Intercambiabilidad</b>: la garantía conformal supone que los errores futuros se parecen a los pasados; con tendencia y un
cambio de régimen, la cobertura es aproximada y se mide explícitamente.</p>
</section>"""

def lista(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " y " + xs[-1]


def sin_base(grupo, v):
    return ev[(grupo, v)].drop(index="ingenuo" if grupo == "mercado" else "baseline")


def gana_todos(r):
    return r[r["evaluable"] & (r[[f"m_todos_h{h}" for h in (1, 2, 3)]] > 0).all(axis=1)]


em_mu, em_ru = sin_base("mercado", "venta_usd"), sin_base("ron", "venta_usd")
em_ml, em_rl = sin_base("mercado", "litros"), sin_base("ron", "litros")
n_probados = sum(len(x) for x in (em_mu, em_ru, em_ml, em_rl))
n_cumplen = sum(int(x["cumple"].sum()) for x in (em_mu, em_ru, em_ml, em_rl))
nd = lambda m: NOMBRE_CORTO.get(m, NOMBRE_DESC_MER.get(m, NOMBRE_DESC.get(m)))  # noqa: E731
mayus = lambda s: s[0].upper() + s[1:]  # noqa: E731
mejor_h3_mu = em_mu["mape_h3"].idxmin()
peor_mu = em_mu["mape_h3"].idxmax()
cumplen_mu = em_mu[em_mu["cumple"]].index
pierden_2020_mu = gana_todos(em_mu).index.difference(cumplen_mu)
# ron en dólares: modelos con tendencia que solo fallan a 1 año
falla_h1 = [m for m in em_ru.index if em_ru.loc[m, "evaluable"] and pierde_en(em_ru.loc[m], corto=True) == "h1 (todos); h1 (desde 2020)"]
assert falla_h1
mejor_ml = em_ml.loc[CAND_MER, "peor"].idxmax()
cumplen_rl = em_rl[em_rl["cumple"]]
cand_rl = [m for m in cumplen_rl.sort_values("promedio", ascending=False).index if m in CAND_RON]
assert len(cand_rl) == 3
comp_rl = [m for m in cumplen_rl.index if m not in CAND_RON]
directos = ["arbol", "random_forest", "extra_trees", "gbm", "knn", "svr"]
residuos = ["ridge_knn", "ridge_arbol", "ridge_rf", "ridge_mlp"]
c_ru, c_rl = central_regla[("ron", "venta_usd")], central_regla[("ron", "litros")]
s10 = f"""
<section id="s10"><h2>10. Resultados y comparación de modelos</h2>
<h3>10.1 Modelos probados y cómo se descartaron</h3>
<p>Cada predicción tuvo su propia competencia de modelos, con la misma validación y la misma regla (Tabla
{TABLAS.index('embudo') + 1}). En total se evaluaron {n_probados} combinaciones de modelo y predicción contra el baseline, y solo
{n_cumplen} pasaron los dos filtros de error. El patrón se repite en las cuatro predicciones:</p>
<ol>
<li><b>Con todos los cortes casi cualquier modelo le gana al baseline</b>, sobre todo en dólares, donde la serie crece por
precio y repetir el último año se queda corto.</li>
<li><b>El filtro que más descarta es el de 2020 en adelante.</b> Los cortes que ya ven el cambio de tendencia castigan a los
modelos que extrapolan el crecimiento de 2012–2019.</li>
<li><b>Los modelos flexibles (árboles, boosting, KNN, SVR y redes) no sobreviven en ninguna predicción.</b> Los que llegan al
final son lineales y regularizados, o promedios de un modelo con el baseline.</li>
</ol>
{tabs['embudo']}
<p>Las Tablas {TABLAS.index('desc_mer_usd') + 1} a {TABLAS.index('desc_ron_l') + 1} dan, para cada predicción, todos los
modelos probados con sus medidas: el MAPE a 1 y 3 años, el sesgo, la mejora promedio y la peor mejora contra el baseline en
los 6 casos de la regla, en cuántos de esos casos gana, dónde pierde y la decisión. Un modelo se descarta en cuanto su
mejora es cero o negativa en algún caso; la columna «Pierde contra el baseline en» dice cuál.</p>

<h3>10.2 Mercado, tequila, whisky y vodka, en dólares</h3>
<p>Se probaron {len(em_mu)} modelos: {int(em_mu.index.isin(CAND_MER).sum())} candidatos y los
{int((~em_mu.index.isin(CAND_MER)).sum())} modelos de regresión del temario, todos sobre crecimientos interanuales para que los
no lineales no tengan que extrapolar una tendencia (Tabla {TABLAS.index('desc_mer_usd') + 1} y {F['temario']}). Con todos los
cortes, {len(gana_todos(em_mu))} de {len(em_mu)} le ganan al baseline en los tres horizontes: la venta en dólares creció casi
todos los años y el baseline tiene un sesgo de {pct(ev[('mercado', 'venta_usd')].loc['ingenuo', 'sesgo_h3'], 0)} a 3 años. Desde
2020, {len(pierden_2020_mu)} de esos {len(gana_todos(em_mu))} pierden en algún horizonte. El de menor error a 3 años,
{nd(mejor_h3_mu)} ({num(em_mu.loc[mejor_h3_mu, 'mape_h3'], 2)}%), se descarta porque pierde en
{pierde_en(em_mu.loc[mejor_h3_mu], corto=True)}. Solo cumple la regla {lista(nd(m) for m in cumplen_mu)}, y por poco: su peor mejora es
{num(em_mu.loc[c_mer, 'peor'], 2)} puntos. Los no lineales aprenden ruido con 192 a 528 filas de entrenamiento; la red neuronal
es el peor modelo ({num(em_mu.loc[peor_mu, 'mape_h3'], 2)}% a 3 años) y el KNN en niveles reproduce al baseline (con k = 1 es
el mismo modelo).</p>
{tabs['desc_mer_usd']}
{figs['temario']}

<h3>10.3 El ron, sus líneas, formatos y marcas, en dólares</h3>
<p>En las 12 series del ron se probaron {len(em_ru)} candidatos, todos definidos antes de ver los resultados del ron: cuatro modelos
con tendencia y calendario, la Ridge con quiebre en 2022 y los cuatro modelos del mercado corridos con su propio código (Tabla {TABLAS.index('desc_ron_usd') + 1} y
{F['mape_ron']}). {mayus(lista(nd(m) for m in falla_h1))} tienen el menor error a 3 años ({num(em_ru.loc[falla_h1, 'mape_h3'].min(), 2)}% a
{num(em_ru.loc[falla_h1, 'mape_h3'].max(), 2)}%), pero se descartan porque pierden contra el baseline a 1 año en los dos periodos:
aciertan la dirección de largo plazo, no el año siguiente. El <code>ridge_var</code> se descarta por un solo caso, h1 desde 2020
({num(em_ru.loc['ridge_var', 'm_2020_h1'], 2)} puntos). La Ridge con quiebre en 2022 no se puede evaluar a 3 años y queda como
escenario. El único que cumple es el <b>{c_ron}</b>: mejora {num(r_e('todos los cortes', 1)['mejora_pts'])},
{num(r_e('todos los cortes', 2)['mejora_pts'])} y {num(r_e('todos los cortes', 3)['mejora_pts'])} puntos con todos los cortes y
{num(r_e('cortes de 2020 en adelante', 1)['mejora_pts'])}, {num(r_e('cortes de 2020 en adelante', 2)['mejora_pts'])} y
{num(r_e('cortes de 2020 en adelante', 3)['mejora_pts'])} desde 2020 (Tabla {TABLAS.index('regla') + 1}). A 1 año desde 2020 la
mejora ({num(r_e('cortes de 2020 en adelante', 1)['mejora_pts'])} ± {num(r_e('cortes de 2020 en adelante', 1)['mejora_de'])}) es
mucho menor que su dispersión: la central es la proyección con menos riesgo de perder contra el baseline, no una certeza.</p>
{tabs['desc_ron_usd']}
{figs['mape_ron']}
{tabs['regla']}

<h3>10.4 Las mismas predicciones en litros</h3>
<p>En litros el mercado crecía hasta 2019 y desde 2022 cae, así que el baseline es más difícil de vencer (Tabla
{TABLAS.index('desc_mer_l') + 1}). <b>Ningún modelo cumple la regla</b>: todos pierden contra el baseline desde 2020 en al menos un
horizonte. El candidato que mejor resiste, {nd(mejor_ml)}, pierde hasta {num(abs(em_ml.loc[mejor_ml, 'peor']), 2)} puntos, y el
KNN en niveles, que casi reproduce al baseline, tampoco le gana. La central del mercado, el tequila, el whisky y el vodka en litros es el
baseline.</p>
{tabs['desc_mer_l']}
<p>En el ron se probaron también los modelos del temario, directos sobre log(litros) o sobre los residuos de la Ridge (Tabla
{TABLAS.index('desc_ron_l') + 1}). Cumplen la regla tres candidatos, {lista(nd(m) for m in cand_rl)},
{'y uno de comparación, ' + lista(nd(m) for m in comp_rl) if comp_rl else 'y ningún modelo de comparación'}. Gana el <code>{c_rl}</code>, con la mayor
mejora promedio entre los candidatos ({num(em_rl.loc[c_rl, 'promedio'], 2)} puntos).
{('' if not comp_rl else f"{mayus(lista(nd(m) for m in comp_rl))} tiene una mejora promedio de {num(em_rl.loc[comp_rl[0], 'promedio'], 2)} puntos, pero no puede ser la central: salió de comparar {int((~em_rl.index.isin(CAND_RON)).sum())} modelos más, y entre tantos alguno gana por suerte. ")}
Los modelos directos de árboles, boosting, KNN y SVR pierden en
{num((6 - em_rl.loc[directos, 'gana']).mean(), 1)} de 6 casos en promedio, porque lejos de los datos vistos repiten el final del
entrenamiento o regresan a la media; la red neuronal directa es inestable con 100 a 170 meses
({num(em_rl.loc['mlp', 'mape_h1'], 1)}% de error a 1 año), y los modelos sobre residuos dan casi lo mismo que la Ridge sola
(MAPE a 3 años de {num(em_rl.loc[residuos, 'mape_h3'].min(), 2)}% a {num(em_rl.loc[residuos, 'mape_h3'].max(), 2)}%).</p>
{tabs['desc_ron_l']}
<p><b>Resultado de la regla.</b> En dólares, la central es el <b>{c_mer}</b> en el mercado, tequila, whisky y vodka y el
<b>{c_ron}</b> en el ron: el mismo modelo gana la regla en las dos partes. En litros la central del mercado es el baseline,
porque ningún modelo cumple, y la del ron es el <code>{c_rl}</code>. Recalcular la regla desde el detalle de la validación da
las mismas centrales que la proyección oficial.</p>
<h3>10.5 Proyecciones a 2029</h3>
<p>La Tabla {TABLAS.index('proyecciones') + 1} y la Figura 8 dan la proyección de las 17 series en dólares. 2026 cierra abajo de
2025 en casi todas (enero–octubre de 2026 ya va abajo) y de 2027 en adelante la central sigue la mitad del ritmo histórico de
cada serie.</p>
{tabs['proyecciones']}
{figs['bacardi']}
{figs['cambio_2029']}
<h3>10.6 Calibración de los intervalos</h3>
<p>La Tabla {TABLAS.index('cobertura') + 1} mide la cobertura del intervalo del ron dejando un corte fuera: al 80% queda entre
{num(cob80['cobertura_pct'].min(), 0)}% y {num(cob80['cobertura_pct'].max(), 0)}% según el horizonte, y al 95% entre
{num(cob95['cobertura_pct'].min(), 0)}% y {num(cob95['cobertura_pct'].max(), 0)}%: cerca de lo nominal. El método alternativo, un
cuantil con los 6 a 8 errores de cada serie, cubre de más (el cuantil al 80% es el error máximo) y no da el 95%. Por serie, la
cobertura al 80% del método normalizado va de {num(cs_ens['cobertura_80_pct'].min(), 0)}% a {num(cs_ens['cobertura_80_pct'].max(), 0)}%
(Anexo D).</p>
{tabs['cobertura']}
<p>Se probaron tres maneras de construir el intervalo (Tabla {TABLAS.index('metodos_intervalo') + 1}). La medida para elegir es la
cobertura dejando un corte fuera, por horizonte y por serie. El <b>ancho común</b> cubre bien en promedio, pero no por serie: se
queda corto en las series volátiles, como Malibu y el saborizado, y sobra en las estables. El <b>cuantil con los errores de cada
serie</b> cubre de más al 80% y no da un intervalo finito al 95%. Se eligió el normalizado por serie.</p>
{tabs['metodos_intervalo']}
<h3>10.7 Qué movió las tendencias (parte 4)</h3>
<p>La Tabla {TABLAS.index('quiebres') + 1} fecha los quiebres. <b>Malibu</b> cambia de tendencia en {int(mal_tr.iloc[1]['desde'])}: de
{int(mal_tr.iloc[1]['desde'])} a {int(mal_tr.iloc[1]['hasta'])} crece {pct(mal_tr.iloc[1]['crecimiento_anual_pct'])} al año en litros
y después cae {pa(mal_tr.iloc[2]['crecimiento_anual_pct'])} al año. El <b>tequila</b> acelera a {pct(teq_tr.iloc[1]['crecimiento_anual_pct'])}
al año en {int(teq_tr.iloc[1]['desde'])}–{int(teq_tr.iloc[1]['hasta'])} y baja a {pct(teq_tr.iloc[2]['crecimiento_anual_pct'])} después;
de {A0} a {A1} su precio por litro subió {pct(teq_desc.loc['usd_por_litro', 'cambio_pct'], 0)}, sobre todo por la mezcla hacia marcas
caras ({pct(teq_desc.loc['precio_mezcla', 'cambio_pct'], 0)}).</p>
{tabs['quiebres']}
<p><b>Cómo se eligió el número de quiebres.</b> Para cada serie se ajustaron todos los modelos con 0, 1 o 2 quiebres y se
eligió el de menor BIC; la columna de alternativas lista los que quedan a menos de 2 puntos de BIC, que el dato no distingue
del elegido. La penalización se eligió antes por simulación (Tabla {TABLAS.index('calibracion_bic') + 1}): con la usual de 2
parámetros por quiebre, {num(falsos.loc[(0.02, 2), 'falsos_pct'], 0)}% de las rectas sin quiebre muestran uno falso; con 3,
{num(falsos.loc[(0.02, 3), 'falsos_pct'], 0)}%, y los quiebres verdaderos se siguen encontrando igual de bien.</p>
{tabs['calibracion_bic']}
<p>La Tabla {TABLAS.index('continuas') + 1} y la Figura 9 aíslan lo que pasó dentro de las mismas tiendas. En las
{int(malibu_cont['tiendas_continuas'].iloc[0]):,} tiendas que compraban ron en 2014 y en 2021, Malibu creció
{pct(malibu_cont.loc['Malibu', 'cambio_continuas_pct'], 0)} mientras el ron se quedó igual
({pct(malibu_cont.loc['Ron', 'cambio_continuas_pct'])}) y Bacardi cayó {pa(malibu_cont.loc['Bacardi', 'cambio_continuas_pct'], 0)}: Malibu le
ganó litros a otras marcas en la misma tienda. De {A0} a {A1}, en las tiendas que siguen, Bacardi pierde
{pa(cont_largo.loc['Bacardi', 'cambio_continuas_pct'], 0)} de sus litros. Además, su cobertura (tiendas que lo compran entre las que
compran ron) bajó de {num(cobertura_bac.loc[2021] * 100, 0)}% en 2021 a {num(cobertura_bac.loc[A1] * 100, 0)}% en {A1}.</p>
{tabs['continuas']}
{figs['continuas']}
<h3>10.8 Acciones para Bacardi (parte 5)</h3>
<p>La Tabla {TABLAS.index('acciones') + 1} y la Figura 10 dimensionan cuatro acciones. Con la efectividad supuesta, cada una
vale entre ${min(v_acc.values()) / 1e3:,.0f} mil y ${max(v_acc.values()) / 1e3:,.0f} mil de venta en 2029, frente a una caída
proyectada de {usd_m(abs(caida_bac_usd))}. El orden en dólares {'no cambia en ningún caso' if orden_estable else 'cambia en algunos casos'}
de la sensibilidad (Anexo E).</p>
{tabs['acciones']}
{figs['acciones']}
</section>"""

s11 = f"""
<section id="s11"><h2>11. Interpretación y discusión</h2>
<h3>11.1 Qué aprendieron los modelos</h3>
<p><b>El <code>ridge_var</code> se volvió «crecer al ritmo promedio».</b> La validación cruzada temporal eligió penalizaciones
altas y dejó los rezagos casi en cero (el coeficiente estandarizado más grande mide {num(rezago_max, 3)} en las series del
mercado). Es decir: el crecimiento de hace 12 meses no anticipa el de este año. Lo que queda es el intercepto (el crecimiento
promedio del entrenamiento), la pandemia y el calendario. No debe presentarse como un VAR que encontró relaciones entre series:
la regularización hizo su trabajo y le quitó peso a variables sin poder predictivo.</p>
<p><b>Por qué gana el ensamble.</b> El baseline subestima cuando la serie crece (no crece) y el <code>ridge_var</code> sobreestima
cuando la serie se frena (sigue el ritmo histórico). Promediarlos reduce el sesgo de ambos. Es un compromiso entre sesgo y
varianza: no aprende la caída reciente, pero tampoco la ignora del todo.</p>
<p><b>Por qué no ganan los modelos flexibles.</b> Con 14 años, 6 a 8 cortes y un cambio de tendencia, el problema es de pocos
datos y de extrapolación, no de no linealidad. Árboles, KNN y boosting no extrapolan; la red neuronal y el SVR sobreajustan
el ruido. El resultado coincide con lo que predice el análisis de sesgo y varianza del curso [notebooks 03 y 16]: en este
régimen, la regularización y la simplicidad generalizan mejor. Ninguna variable disponible anticipa el cambio de tendencia
de 2022; el problema no es la familia de modelos.</p>
<h3>11.2 Variables relevantes</h3>
<ul>
<li><b>Tendencia y quiebre de 2022</b>: explican casi toda la proyección. La Ridge estima {pct(tendencias.set_index(['serie', 'escenario']).loc[('Ron', 'tendencia_larga'), 'tendencia_anual_pct'])}
al año en el ron desde {A0} y {pct(tendencias.set_index(['serie', 'escenario']).loc[('Ron', 'tendencia_reciente'), 'tendencia_anual_pct'])}
desde 2022, y en Bacardi {pct(tendencias.set_index(['serie', 'escenario']).loc[('Bacardi', 'tendencia_larga'), 'tendencia_anual_pct'])}
y {pct(tendencias.set_index(['serie', 'escenario']).loc[('Bacardi', 'tendencia_reciente'), 'tendencia_anual_pct'])}.</li>
<li><b>Pandemia</b>: un salto temporal en 2020–2021 ({pct(tendencias.set_index(['serie', 'escenario']).loc[('Ron', 'tendencia_larga'), 'efecto_pandemia_pct'], 0)}
en el ron, controlando la tendencia). Si no se aísla, el modelo lo confunde con tendencia. Cambiar su definición mueve poco el error (Anexo C).</li>
<li><b>Días hábiles</b>: un día hábil más en el mes sube la venta del ron
{pct(tendencias.set_index(['serie', 'escenario']).loc[('Ron', 'tendencia_larga'), 'efecto_dia_habil_pct'], 1)}: el estado surte en días hábiles.</li>
<li><b>Rezagos a 12 meses</b>: sin poder predictivo, como se discutió arriba.</li>
</ul>
<p>Estas magnitudes describen asociaciones condicionales en el modelo, no efectos causales [notas 4.8].</p>
<h3>11.3 Dólares contra litros</h3>
<p>En dólares la central del ron cae {pa(cambio_29('Ron'))} a 2029; en litros, {pa(cambio_29('Ron', 'litros'))}. La diferencia es
precio: el precio por litro sube aunque el volumen baje. Para Bacardi, la caída en dólares ({pct(cambio_29('Bacardi'))}) es la que
importa para el negocio, pero la de litros ({pct(cambio_29('Bacardi', 'litros'))}) es la que mide cuánta gente deja de comprarlo. Las
dos dicen lo mismo en la dirección.</p>
<h3>11.4 Coherencia y lectura de la proyección</h3>
<p>Las líneas se proyectan por separado y aun así suman el ron (la diferencia en 2029 es de
{num(coherencia.set_index(['revision', 'escenario', 'anio']).loc[('lineas_vs_ron', 'ridge_var', 2029), 'diferencia_pct'], 1)}% en la
central en litros). Si se arma Bacardi como litros de cada línea × su participación actual, el resultado coincide con la
proyección directa: la caída proyectada de Bacardi es la de sus líneas, lo que confirma el diagnóstico del EDA (P1).</p>
<p>Iowa no es un caso aislado: entre 2021 y {A1} el ron cayó {pa(ron_l_2125, 0)} en litros en Iowa, casi lo mismo que la caída de 21% que reporta la
industria para todo Estados Unidos [21], y el ron blanco cayó {pa(ron_2125('Blanco'), 0)}. Lo que sí no se observa en Iowa es el
refugio en el ron añejo que la industria describe para bares [22]: en Iowa el oro / añejo cayó {pa(ron_2125('Oro / añejo'), 0)}.</p>
<h3>11.5 Implicaciones prácticas</h3>
<p>Malibu muestra que en una categoría estancada una marca sí puede crecer, y que lo hace ganando la misma tienda, no abriendo
tiendas. Eso orienta las acciones de la parte 5 hacia segmentos donde Bacardi ya tuvo participación (saborizado) o donde su
brecha es de ejecución (1.75 L, conveniencia). El especiado, aunque es la línea más grande, tiene un líder establecido y el
relanzamiento de Bacardí Spiced en 2020 [18] no prendió en Iowa: sus litros bajaron después del relanzamiento.</p>
</section>"""

s12 = f"""
<section id="s12"><h2>12. Conclusiones y recomendaciones</h2>
<h3>12.1 Respuestas a las preguntas</h3>
<p><b>P1. ¿Es la marca o el segmento?</b> Es sobre todo el segmento: {num(pt_caida_ron + pt_caida_mez, 0)}% de los litros que perdió
Bacardi desde {A0} se explican porque cayó el ron y porque sus líneas cayeron más que el resto. No es precio (su precio real
bajó) ni distribución (está en más tiendas), es rotación dentro de un segmento que se encoge.</p>
<p><b>P2. ¿Cuánto venderá en 2029?</b> {usd_m(bac_29)}, {pct(cambio_29('Bacardi'))} contra {A1}, con un intervalo al 80% de
{usd_m(bac_li)} a {usd_m(bac_ls)}. El riesgo está hacia abajo: los modelos sobreestimaron los años recientes y, con el ritmo
desde 2022, la venta caería {pa((esc29['reciente'].loc['Bacardi', 'valor'] / bac_25 - 1) * 100)}.</p>
<p><b>P3. ¿Qué movió las tendencias?</b> Malibu creció de 2014 a 2021 ganando litros en las mismas tiendas, en 750 ml y 1.75 L,
con precio real a la baja. El tequila creció por volumen y por la mezcla hacia marcas caras, con aceleración en la pandemia.</p>
<p><b>P4. ¿Qué acción vale más?</b> Recuperar el saborizado (${v_acc['saborizado'] / 1e3:,.0f} mil esperados en 2029), luego el
1.75 L (${v_acc['1.75 L'] / 1e3:,.0f} mil), la conveniencia (${v_acc['conveniencia'] / 1e3:,.0f} mil) y al final el especiado
(${v_acc['especiado'] / 1e3:,.0f} mil). Cada una se paga con un gasto anual de hasta ${min_ga / 1e3:,.0f} mil a ${max_ga / 1e3:,.0f} mil.</p>
<h3>12.2 Recomendaciones</h3>
<ol>
<li><b>Recuperar el ron saborizado</b> en 750 ml y 1.75 L, la línea que aguanta mejor y donde Bacardi ya tuvo
{pct(acc.loc['saborizado', 'meta_venta_usd'] * 100, 0, False)} de participación en 2019. Es la acción de mayor valor en todos los casos de
la sensibilidad.</li>
<li><b>Cerrar la brecha en la botella de 1.75 L</b>, el formato que crece en la proyección, hasta la participación que Bacardi
tiene en el resto del ron.</li>
<li><b>Recuperar cobertura y participación en conveniencia</b>: es el canal que más creció y donde Bacardi perdió terreno; la
cobertura de Bacardi entre las tiendas de ron bajó desde 2021.</li>
<li><b>No apostar al especiado</b> con una marca nueva: es la acción de menor valor en dólares y el relanzamiento de 2020 no
funcionó.</li>
<li><b>Planear con la proyección central y el escenario reciente a la vez</b>, y actualizar la proyección cada año con el dato
nuevo: el modelo y la regla ya están automatizados.</li>
</ol>
<p>Ninguna acción sola revierte la caída, y las acciones se traslapan (no se suman). La recomendación es un portafolio
pequeño, medido contra la proyección central como contrafactual.</p>
</section>"""

s13 = f"""
<section id="s13"><h2>13. Limitaciones y posibles extensiones</h2>
<h3>13.1 Limitaciones</h3>
<ul>
<li><b>Sell-in, no consumo.</b> Los datos son ventas del estado a las tiendas, sin bares ni restaurantes y solo de Iowa. Cambios
de inventario de las tiendas se confunden con consumo.</li>
<li><b>Pocos cortes de validación</b> (6 a 8 por horizonte; 2 para el escenario con quiebre en 2022). Las mejoras contra el
baseline son pequeñas frente a su dispersión.</li>
<li><b>Cambio de régimen.</b> El quiebre de 2022 se fija a mano y ningún modelo lo anticipa. En 2023–{A1} todos sobreestimaron:
la central puede ser optimista.</li>
<li><b>Sin variables externas.</b> Los modelos no saben de precios, población, ingreso, lanzamientos ni campañas: proyectan «si
sigue el ritmo».</li>
<li><b>Dólares corrientes.</b> Mezclan precio y volumen; un crecimiento nominal puede ser una caída real.</li>
<li><b>Intervalos aproximados.</b> La garantía conformal supone intercambiabilidad, que una serie con tendencia no cumple del
todo; los factores por serie se estiman con pocos errores.</li>
<li><b>Acciones con supuestos.</b> La efectividad y el margen son supuestos (no hay datos de campañas ni de márgenes); por eso se
reporta la sensibilidad y el gasto máximo en lugar de un ROI.</li>
<li><b>Cuentas contables, no causales.</b> Las descomposiciones de la parte 4 dicen dónde estuvo el cambio, no por qué.</li>
</ul>
<h3>13.2 Extensiones</h3>
<ul>
<li>Agregar variables externas con proyección propia (población adulta, ingreso, precios relativos) y evaluar si anticipan
cambios de tendencia.</li>
<li>Modelos jerárquicos que reconcilien por construcción las líneas, los formatos y las marcas con el total del ron.</li>
<li>Predicción conformal adaptativa para series no intercambiables (ponderando los errores recientes).</li>
<li>Un diseño cuasi-experimental (por ejemplo, diferencias en diferencias entre condados) para medir la efectividad real de una
acción cuando la marca la ejecute.</li>
<li>Replicar el análisis en otros estados de control con datos públicos.</li>
</ul>
</section>"""

refs = [
    "James, G., Witten, D., Hastie, T. y Tibshirani, R. (2021). <i>An Introduction to Statistical Learning</i> (2.ª ed.). Springer.",
    "Hastie, T., Tibshirani, R. y Friedman, J. (2009). <i>The Elements of Statistical Learning</i> (2.ª ed.). Springer.",
    "Hyndman, R. J. y Athanasopoulos, G. (2021). <i>Forecasting: Principles and Practice</i> (3.ª ed.). OTexts. https://otexts.com/fpp3/",
    "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.",
    "Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. <i>International Journal of Forecasting</i>, 16(4), 437–450.",
    "Hoerl, A. E. y Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. <i>Technometrics</i>, 12(1), 55–67.",
    "Schwarz, G. (1978). Estimating the dimension of a model. <i>The Annals of Statistics</i>, 6(2), 461–464.",
    "Wolpert, D. H. (1996). The lack of a priori distinctions between learning algorithms. <i>Neural Computation</i>, 8(7), 1341–1390.",
    "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. y Wasserman, L. (2018). Distribution-free predictive inference for regression. <i>Journal of the American Statistical Association</i>, 113(523), 1094–1111.",
    "Angelopoulos, A. N. y Bates, S. (2023). Conformal prediction: a gentle introduction. <i>Foundations and Trends in Machine Learning</i>, 16(4), 494–591.",
    "Iowa Alcoholic Beverages Division. <i>Iowa Liquor Sales</i>. Iowa Data Hub (idh-be.iowa.gov). Consultado en diciembre de 2026.",
    "U.S. Bureau of Labor Statistics. <i>Consumer Price Index for All Urban Consumers: All Items (CPIAUCSL)</i>. FRED, Federal Reserve Bank of St. Louis.",
    "Iowa Code § 123.24. https://www.legis.iowa.gov/docs/code/123.24.pdf",
    "Diageo (21 de junio de 2017). <i>Diageo to acquire super premium tequila Casamigos</i>. Comunicado de prensa.",
    "Bacardi Limited (2018). <i>Bacardi completes acquisition of Patrón</i>. Comunicado.",
    "BevNET (2020). <i>Dwayne Johnson's Teremana tequila launch ships 400k cases in first year</i>.",
    "IWSR. <i>What's next for tequila</i> y <i>Behind the celebrity-owned tequila craze in the US</i>. theiwsr.com.",
    "Drinks International (8 de septiembre de 2020). <i>Bacardí Spiced relaunched in US market</i>.",
    "PR Newswire (6 de abril de 2021). <i>Malibu Watermelon</i>. Comunicado de Pernod Ricard.",
    "Pernod Ricard (2021). <i>Management Report FY21</i>.",
    "Vinetur (2026). <i>U.S. rum sales fell 20.9% since 2021, shedding 4.8 million cases</i> y <i>Rum brands chase premium buyers as US sales keep falling</i>. Datos de Impact Databank.",
    "NielsenIQ (11 de marzo de 2026). <i>Rum in the US: where growth still lives and how to capture it</i>.",
    "Distilled Spirits Council of the United States (2025, 2026). <i>Annual Economic Briefing</i>; BevNET, <i>DISCUS 2024: spirit sales flat</i>.",
    "Iowa State University. Análisis de licencias Clase E con datos de la ABD (2005–2020).",
    "Piña Amaros, B. (2026). <i>Aprendizaje de máquina – estadístico</i>: notas y notebooks del curso (01–19), ITAM.",
]
s14 = ("<section id='s14'><h2>14. Referencias bibliográficas</h2><ol class='refs'>"
       + "".join(f"<li>{r}</li>" for r in refs)
       + "</ol><p class='nota'>Las citas «notebook NN» y «notas X.Y» se refieren al material del curso [25].</p></section>")

s15 = f"""
<section id="s15"><h2>15. Anexos</h2>
<h3>Anexo A. Resultados en litros</h3>
{tabs['a_litros_proy']}
<p>La validación en litros está en la sección 10.4.</p>
<h3>Anexo B. Validación por periodo: la advertencia de 2023–2025</h3>
<p>Separando la validación del ron por año objetivo, a 3 años y en dólares, los modelos subestimaron en 2017–2022 y
sobreestimaron en 2023–2025: el baseline {pct(sesgo_reciente.loc['baseline', '2023-2025'])}, el ensamble
{pct(sesgo_reciente.loc['ensamble', '2023-2025'])}, el <code>ridge_var</code> {pct(sesgo_reciente.loc['ridge_var', '2023-2025'])} y la
Ridge desde 2012 {pct(sesgo_reciente.loc['tendencia_larga', '2023-2025'])}. La caída del ron se aceleró después de 2021 y ningún
modelo entrenado antes la anticipa.</p>
<h3>Anexo C. Variantes de la indicadora de pandemia</h3>
{tabs['a_pandemia']}
<h3>Anexo D. Intervalo conformal por serie</h3>
{tabs['a_cobertura_series']}
<h3>Anexo E. Sensibilidad de las acciones</h3>
{tabs['a_sensibilidad']}
<h3>Anexo F. Reproducibilidad</h3>
<p>Todo el código está en el repositorio (<a href="{REPO}">{REPO}</a>), con dependencias en <code>requirements.txt</code>,
semillas fijas (42) y pruebas automáticas (<code>python -m pytest</code>), que revisan, entre otras cosas, que no haya fuga de
información, que las líneas sumen el ron y que los archivos de salida respeten su contrato. Este reporte lo genera
<code>src/reporte/reporte.py</code> a partir de los datos y de las tablas de resultados, así que sus cifras coinciden con las
del código.</p>
{tabs['a_scripts']}
<h3>Anexo G. Uso de herramientas de inteligencia artificial</h3>
<p>El equipo usó un asistente de inteligencia artificial (Claude, de Anthropic, a través de Claude Code) como apoyo para escribir y revisar código.</p>
</section>"""

CSS = """
:root{--azul:#1f3a5f;--txt:#191919;--txt2:#555;--borde:#d9d9d9;--fondo:#ffffff;--destacada:#eef5fd}
*{box-sizing:border-box}
body{margin:0;background:#f4f4f2;color:var(--txt);font:15px/1.6 Georgia,'Times New Roman',serif}
main{max-width:860px;margin:0 auto;background:var(--fondo);padding:56px 64px;box-shadow:0 0 0 1px #e5e5e5}
h1,h2,h3{color:var(--azul);font-family:Georgia,serif;line-height:1.25}
h2{font-size:1.5em;margin:2.2em 0 .6em;padding-bottom:.25em;border-bottom:1px solid var(--borde)}
h3{font-size:1.12em;margin:1.6em 0 .4em}
p,li{text-align:justify;hyphens:auto}
a{color:#1757ac}
code{font:0.85em Consolas,'Courier New',monospace;background:#f3f3f3;padding:0 3px;border-radius:3px}
.portada{text-align:center;min-height:900px;display:flex;flex-direction:column;justify-content:center;gap:6px}
.portada .inst{font-weight:bold;font-size:1.15em;margin:0}
.portada .curso{color:var(--txt2);margin:0 0 70px}
.portada h1{font-size:2.3em;margin:0 0 .3em}
.portada .subtitulo{font-size:1.15em;color:var(--txt2);max-width:600px;margin:0 auto 1.6em;text-align:center}
.portada .tipo{font-variant:small-caps;letter-spacing:.06em;margin-bottom:60px}
.portada .integrantes p{margin:2px 0;text-align:center}
.portada .etq{font-weight:bold;color:var(--azul)}
.portada .fecha{margin-top:60px;color:var(--txt2);text-align:center}
.portada .repo{font-size:.85em;text-align:center}
.indice ol{columns:2;column-gap:40px}
figure{margin:1.4em 0;break-inside:avoid}
figure.figura svg{display:block;width:100%;height:auto}
figcaption{font-size:.9em;color:var(--txt);margin:.4em 0}
figure.tabla figcaption{margin-bottom:.5em}
.nota{font-size:.82em;color:var(--txt2);margin:.3em 0 0;text-align:left}
table{width:100%;border-collapse:collapse;font:12.5px/1.35 Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}
thead th{border-top:1.5px solid var(--txt);border-bottom:1px solid var(--txt);padding:6px 6px;font-weight:bold;vertical-align:bottom}
tbody td{padding:5px 6px;border-bottom:1px solid #eee;vertical-align:top}
tbody tr:last-child td{border-bottom:1.5px solid var(--txt)}
tr.destacada td{background:var(--destacada);font-weight:bold}
td.r,td.c{white-space:nowrap}
tr.grupo td{padding-top:9px;background:#fafafa}
.nw{white-space:nowrap}
.l{text-align:left}.r{text-align:right}.c{text-align:center}
ol.refs li{margin-bottom:.4em;text-align:left}
@media print{
  body{background:#fff;font-size:11pt}
  main{box-shadow:none;padding:0;max-width:none}
  .portada{min-height:95vh;page-break-after:always}
  .indice{page-break-after:always}
  section > h2{page-break-before:always;margin-top:0}
  a{color:inherit;text-decoration:none}
}
@page{size:letter;margin:2.2cm 2cm}
"""

documento = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(TITULO)} — Reporte final</title>
<style>{CSS}</style></head>
<body><main>
{portada}
{indice}
{s2}{s3}{s4}{s5}{s6}{s7}{s8}{s9}{s10}{s11}{s12}{s13}{s14}{s15}
</main></body></html>
"""

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no es UTF-8
    SALIDA.write_text(documento, encoding="utf-8")
    faltan = [k for k in FIGURAS if k not in figs] + [k for k in TABLAS if k not in tabs]
    if faltan:
        raise SystemExit(f"Faltan figuras o tablas: {faltan}")
    print(f"Escrito {SALIDA.relative_to(RAIZ)} ({len(documento) / 1e3:,.0f} KB): "
          f"{len(FIGURAS)} figuras y {len(TABLAS)} tablas")
