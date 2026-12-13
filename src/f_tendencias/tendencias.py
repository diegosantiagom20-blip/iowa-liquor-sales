"""Parte 4. Qué movió las tendencias -> reports/f_*.csv

Dos casos de crecimiento: Malibu (ron saborizado) y el tequila. Bacardi, Captain Morgan y el ron entero van de
comparación. Para cada serie se contestan dos preguntas con los datos de data/:

1. ¿En qué año cambia la tendencia? Regresión lineal por tramos (continua) sobre el logaritmo de la serie anual,
   con 0, 1 o 2 quiebres; el número y el año de los quiebres se eligen por BIC (ISLR, cap. 6), contando cada quiebre
   como 3 parámetros (calibrado con simulaciones). La pendiente de cada tramo se lee como crecimiento anual.
2. ¿Por dónde llegó el crecimiento? En cada tramo (los quiebres en litros de cada caso) se parte el cambio en
   factores que se multiplican, así que sus logaritmos suman exacto:
     venta = litros × precio por litro;
     precio por litro = precio dentro de cada marca o formato × mezcla de marcas o formatos;
     litros = tiendas que compran ron × cobertura (parte de esas tiendas que compra la marca) × litros por tienda.
   Como las tiendas nuevas son más chicas, el cambio en litros también se parte por tienda: lo que cambió en las
   tiendas que compran ron los dos años, lo que aportan las nuevas y lo que se fue con las que dejaron de comprar.
   Y el cambio en litros y dólares se reparte por formato, canal, marca y línea de ron.

Son cuentas contables: dicen cuándo y por dónde cambió la serie, no por qué. El "por qué" (lanzamientos,
adquisiciones, campañas) viene de fuentes externas que se citan en el informe.

Limitaciones: la tabla por tienda solo trae ron, así que el tequila no tiene la cuenta de tiendas; los dólares son
corrientes (se da el precio real con el CPI); solo se usan años completos (2012 a 2025).

Uso: python src/f_tendencias/tendencias.py   (después corre informe.py)
Lee: data/iowa_mensual_marca.parquet, data/iowa_mensual_tienda_ron.parquet y data/cpi_fred.csv
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DATOS, REP = RAIZ / "data", RAIZ / "reports"

CASOS = ["Malibu", "Tequila"]
# familia y marca filtran la tabla por marca; grupo_tienda es el grupo en la tabla por tienda ("*" = todo el ron,
# None = no hay tabla por tienda); mezcla es la dimensión con la que se parte el precio por litro.
SERIES = {
    "Malibu": dict(familia="Ron", marca="Malibu", grupo_tienda="Malibu", mezcla="formato",
                   dimensiones=["formato", "canal"]),
    "Tequila": dict(familia="Tequila/Mezcal", marca=None, grupo_tienda=None, mezcla="marca",
                    dimensiones=["marca", "formato", "canal"]),
    "Bacardi": dict(familia="Ron", marca="Bacardi", grupo_tienda="Bacardi", mezcla="formato",
                    dimensiones=["formato", "canal", "segmento_ron"]),
    "Captain Morgan": dict(familia="Ron", marca="Captain Morgan", grupo_tienda="Captain Morgan", mezcla="formato",
                           dimensiones=["formato", "canal"]),
    "Ron": dict(familia="Ron", marca=None, grupo_tienda="*", mezcla="segmento_ron",
                dimensiones=["segmento_ron", "formato", "canal"]),
}
# Con qué series se compara cada caso en sus mismos tramos.
COMPARAR = {"Malibu": ["Malibu", "Bacardi", "Captain Morgan", "Ron"],
            "Tequila": ["Tequila", "Bacardi", "Ron"]}
VARIABLES = ["venta_usd", "litros"]
MAX_QUIEBRES = 2
MIN_TRAMO = 3          # años por tramo, contando el año del quiebre en los dos tramos que separa
MARGEN_BIC = 2.0       # alternativas "casi igual de buenas": BIC a menos de 2 del mejor
# Cada quiebre cuenta como 3 parámetros en el BIC (cambio de pendiente, año y uno más de castigo). Con 2 (lo usual),
# en rectas con ruido como el de estas series aparecen quiebres falsos en ~1 de cada 4; con 3, en ~1 de cada 10, y
# casi no se pierde acierto. Lo mide calibrar() con simulaciones -> reports/f_calibracion.csv.
PARAMS_POR_QUIEBRE = 3
SEMILLA = 42
TOP_CATEGORIAS = 8     # en la cuenta por marca, las demás se juntan en "Otras"


# ---------- datos ----------
def cargar():
    """Tabla por marca y por tienda con solo años completos, y el CPI anual."""
    m = pd.read_parquet(DATOS / "iowa_mensual_marca.parquet")
    m["mes"] = pd.to_datetime(m["mes"])
    meses = m["mes"].drop_duplicates()
    por_anio = meses.dt.year.value_counts()
    completos = sorted(por_anio[por_anio == 12].index)
    m["anio"] = m["mes"].dt.year
    t = pd.read_parquet(DATOS / "iowa_mensual_tienda_ron.parquet")
    t["mes"] = pd.to_datetime(t["mes"])
    t["anio"] = t["mes"].dt.year
    cpi = pd.read_csv(DATOS / "cpi_fred.csv", parse_dates=["observation_date"])
    cpi = cpi.groupby(cpi["observation_date"].dt.year)["CPIAUCSL"].mean()
    return m, t, cpi, completos


def filtro(m, serie):
    s = SERIES[serie]
    f = m["familia"] == s["familia"]
    if s["marca"]:
        f &= m["marca"] == s["marca"]
    return m[f]


def anual(m, t, cpi, serie, anios):
    """Serie anual: venta, litros, precio (corriente y real) y, si hay tabla por tienda, tiendas y cobertura."""
    a = filtro(m, serie).groupby("anio")[VARIABLES].sum().reindex(anios)
    a["usd_por_litro"] = a["venta_usd"] / a["litros"]
    a["usd_por_litro_real"] = a["usd_por_litro"] * cpi[anios[-1]] / cpi.reindex(anios).values
    g = SERIES[serie]["grupo_tienda"]
    if g is not None:
        # una tienda "compra" en el año si su compra anual es mayor a cero (no se suman tiendas_activas)
        por_tienda = t[t["anio"].isin(anios)].groupby(["anio", "tienda", "grupo_marca"])["venta_usd"].sum()
        ron = por_tienda.groupby(["anio", "tienda"]).sum()
        a["tiendas_ron"] = (ron > 0).groupby("anio").sum().reindex(anios)
        sub = ron if g == "*" else por_tienda.xs(g, level="grupo_marca")
        a["tiendas"] = (sub > 0).groupby("anio").sum().reindex(anios)
        a["cobertura"] = a["tiendas"] / a["tiendas_ron"]
        a["litros_por_tienda"] = a["litros"] / a["tiendas"]
        a["venta_por_tienda"] = a["venta_usd"] / a["tiendas"]
    a.index.name = "anio"
    return a


# ---------- 1. ¿en qué año cambia la tendencia? ----------
def matriz(anios, quiebres):
    """Regresión por tramos continua: constante, tendencia y una bisagra max(año - q, 0) por quiebre."""
    anios = np.asarray(anios, float)
    cols = [np.ones_like(anios), anios - anios[0]] + [np.maximum(anios - q, 0) for q in quiebres]
    return np.column_stack(cols)


def ajustar(anios, y, quiebres, params_quiebre=PARAMS_POR_QUIEBRE):
    X = matriz(anios, quiebres)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    sse = float(((y - X @ beta) ** 2).sum())
    n = len(y)
    p = 2 + params_quiebre * len(quiebres)
    bic = n * np.log(sse / n) + p * np.log(n)
    return dict(quiebres=tuple(int(q) for q in quiebres), beta=beta, sse=sse, bic=bic, ajuste=X @ beta)


def candidatos(anios, max_quiebres=MAX_QUIEBRES, min_tramo=MIN_TRAMO):
    """Todas las combinaciones de quiebres que dejan al menos min_tramo años en cada tramo."""
    anios = [int(x) for x in anios]
    posibles = anios[min_tramo - 1: len(anios) - min_tramo + 1]
    for k in range(max_quiebres + 1):
        for c in combinations(posibles, k):
            if all(b - a >= min_tramo - 1 for a, b in zip(c, c[1:])):
                yield c


def quiebres(anios, y, max_quiebres=MAX_QUIEBRES, min_tramo=MIN_TRAMO, params_quiebre=PARAMS_POR_QUIEBRE):
    """El mejor ajuste por BIC, el ajuste sin quiebres y las alternativas a menos de MARGEN_BIC del mejor."""
    ajustes = sorted((ajustar(anios, y, c, params_quiebre) for c in candidatos(anios, max_quiebres, min_tramo)),
                     key=lambda r: r["bic"])
    mejor = ajustes[0]
    sin = next(r for r in ajustes if not r["quiebres"])
    alternativas = [r["quiebres"] for r in ajustes[1:] if r["bic"] - mejor["bic"] < MARGEN_BIC]
    return mejor, sin, alternativas


def calibrar(n_sim=300, ruidos=(0.02, 0.03), penalizaciones=(1, 2, 3), semilla=SEMILLA):
    """Simulación para elegir PARAMS_POR_QUIEBRE: series de 14 años con ruido normal en logaritmos.
    - falsos: % de rectas sin quiebre (crecimiento de 2% anual) en las que se detecta algún quiebre;
    - exacto y cerca: % de series con quiebres verdaderos en 2014 y 2020 (−3%, +8% y −5% al año, como Malibu)
      en las que se detectan esos dos años, exactos o a un año de distancia."""
    anios = np.arange(2012, 2026)
    pend = np.where(anios <= 2014, -0.03, np.where(anios <= 2020, 0.08, -0.05))
    con_quiebre = np.concatenate([[0.0], np.cumsum(pend[1:])])
    recta = 0.02 * (anios - anios[0])
    filas = []
    for ruido in ruidos:
        for pen in penalizaciones:
            rng = np.random.default_rng(semilla)
            falsos = exacto = cerca = 0
            for _ in range(n_sim):
                falsos += bool(quiebres(anios, recta + rng.normal(0, ruido, len(anios)), params_quiebre=pen)[0]["quiebres"])
                q = quiebres(anios, con_quiebre + rng.normal(0, ruido, len(anios)), params_quiebre=pen)[0]["quiebres"]
                exacto += q == (2014, 2020)
                cerca += len(q) == 2 and abs(q[0] - 2014) <= 1 and abs(q[1] - 2020) <= 1
            filas.append(dict(ruido=ruido, params_por_quiebre=pen, falsos_pct=100 * falsos / n_sim,
                              exacto_pct=100 * exacto / n_sim, cerca_pct=100 * cerca / n_sim))
    return pd.DataFrame(filas)


def tramos(anios, q):
    """Límites de los tramos: [inicio, q1], [q1, q2], ..., [qk, fin]."""
    limites = [int(anios[0])] + list(q) + [int(anios[-1])]
    return list(zip(limites[:-1], limites[1:]))


def crecimiento_por_tramo(beta):
    """La pendiente acumulada de cada tramo, como crecimiento anual en %."""
    return (np.exp(np.cumsum(beta[1:])) - 1) * 100


# ---------- 2. ¿por dónde llegó el crecimiento? ----------
FACTORES = [  # (factor, de qué es parte) en el orden en que se muestran
    ("venta_usd", None), ("litros", "venta_usd"), ("usd_por_litro", "venta_usd"),
    ("precio_dentro", "usd_por_litro"), ("precio_mezcla", "usd_por_litro"), ("usd_por_litro_real", None),
    ("tiendas_ron", "litros"), ("cobertura", "litros"), ("litros_por_tienda", "litros"),
    ("tiendas", None), ("venta_por_tienda", None),
]


def precio_dentro_y_mezcla(df, dim, a0, a1):
    """Parte el cambio del precio por litro en el precio dentro de cada categoría (Paasche, con los litros del año
    final y solo las categorías que existen los dos años) y la mezcla (el resto). dentro × mezcla = cambio total."""
    g = df[df["anio"].isin([a0, a1])].groupby(["anio", dim])[VARIABLES].sum()
    v0, v1 = g.loc[a0], g.loc[a1]
    p_total = (v1["venta_usd"].sum() / v1["litros"].sum()) / (v0["venta_usd"].sum() / v0["litros"].sum())
    comunes = v0.index.intersection(v1.index)
    comunes = comunes[(v0.loc[comunes, "litros"] > 0) & (v1.loc[comunes, "litros"] > 0)]
    p0 = v0.loc[comunes, "venta_usd"] / v0.loc[comunes, "litros"]
    l1 = v1.loc[comunes, "litros"]
    dentro = v1.loc[comunes, "venta_usd"].sum() / (l1 * p0).sum()
    return dentro, p_total / dentro


def descomponer(df, a, serie, a0, a1):
    """Cambio de cada factor entre a0 y a1: en % y en puntos logarítmicos (100 × ln), que suman exacto."""
    razon = {f: a.loc[a1, f] / a.loc[a0, f] for f in a.columns}
    razon["precio_dentro"], razon["precio_mezcla"] = precio_dentro_y_mezcla(df, SERIES[serie]["mezcla"], a0, a1)
    filas = []
    for f, parte_de in FACTORES:
        if f not in razon or pd.isna(razon[f]):
            continue
        filas.append(dict(factor=f, parte_de=parte_de, valor_inicio=a.loc[a0, f] if f in a else np.nan,
                          valor_fin=a.loc[a1, f] if f in a else np.nan,
                          cambio_pct=(razon[f] - 1) * 100, puntos_log=100 * np.log(razon[f])))
    return pd.DataFrame(filas)


def contribuciones(df, dim, a0, a1, top=TOP_CATEGORIAS):
    """Cuánto del cambio en litros y en dólares entre a0 y a1 viene de cada categoría de dim."""
    filas = []
    for v in VARIABLES:
        g = df[df["anio"].isin([a0, a1])].pivot_table(index=dim, columns="anio", values=v, aggfunc="sum")
        g = g.reindex(columns=[a0, a1]).fillna(0.0)
        g.columns = ["valor_inicio", "valor_fin"]
        g["delta"] = g["valor_fin"] - g["valor_inicio"]
        if len(g) > top:   # las categorías chicas se juntan
            orden = g["delta"].abs().sort_values(ascending=False).index
            otras = g.loc[orden[top:]].sum()
            g = pd.concat([g.loc[orden[:top]], otras.to_frame("Otras").T])
        total = g["delta"].sum()
        g["parte_pct"] = g["delta"] / total * 100 if total else np.nan
        g["variable"] = v
        filas.append(g.rename_axis("categoria").reset_index())
    out = pd.concat(filas, ignore_index=True)
    out.insert(0, "dimension", dim)
    return out


def tiendas_continuas(t, serie, a0, a1):
    """Parte el cambio en litros de la serie entre a0 y a1 según la tienda: las que compran ron los dos años
    (continuas), las que entran y las que salen. Identidad: cambio = Δ continuas + nuevas − salen."""
    g = SERIES[serie]["grupo_tienda"]
    x = t[t["anio"].isin([a0, a1])].groupby(["anio", "tienda", "grupo_marca"])["litros"].sum().unstack(fill_value=0)
    ron = x.sum(axis=1)
    lit = ron if g == "*" else x[g]
    t0 = set(ron.loc[a0].index[ron.loc[a0] > 0])
    t1 = set(ron.loc[a1].index[ron.loc[a1] > 0])
    cont, nuevas, salen = sorted(t0 & t1), sorted(t1 - t0), sorted(t0 - t1)
    l0, l1 = lit.loc[a0], lit.loc[a1]
    ron1 = ron.loc[a1]
    return dict(serie=serie, desde=a0, hasta=a1, tiendas_continuas=len(cont), tiendas_nuevas=len(nuevas),
                tiendas_salen=len(salen), litros_inicio=l0.sum(), litros_fin=l1.sum(),
                continuas_inicio=l0.loc[cont].sum(), continuas_fin=l1.loc[cont].sum(),
                cambio_continuas_pct=(l1.loc[cont].sum() / l0.loc[cont].sum() - 1) * 100,
                aporte_nuevas=l1.loc[nuevas].sum(), perdida_salen=l0.loc[salen].sum(),
                ron_por_tienda_continua=ron1.loc[cont].mean(), ron_por_tienda_nueva=ron1.loc[nuevas].mean())


MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]


def ultimo_dato(m, serie):
    """Lo más reciente: enero a octubre del año en curso contra los mismos meses del año anterior."""
    df = filtro(m, serie)
    ultimo = df["mes"].max()
    meses = range(1, ultimo.month + 1)
    d = df[df["mes"].dt.month.isin(meses)].groupby("anio")[VARIABLES].sum()
    a1, a0 = ultimo.year, ultimo.year - 1
    return {"serie": serie, "periodo": f"enero a {MESES[ultimo.month - 1]} de {a1} contra {a0}",
            **{f"cambio_{v}_pct": (d.loc[a1, v] / d.loc[a0, v] - 1) * 100 for v in VARIABLES}}


def main():
    m, t, cpi, anios = cargar()
    REP.mkdir(exist_ok=True)
    anuales = {s: anual(m, t, cpi, s, anios) for s in SERIES}

    # 1. quiebres
    resumen, filas_tramos, filas_ajuste, periodos = [], [], [], {}
    for s, a in anuales.items():
        for v in VARIABLES:
            y = np.log(a[v].values)
            mejor, sin, alt = quiebres(anios, y)
            crec = crecimiento_por_tramo(mejor["beta"])
            resumen.append(dict(serie=s, variable=v, quiebres=", ".join(map(str, mejor["quiebres"])) or "ninguno",
                                bic=mejor["bic"], bic_sin_quiebre=sin["bic"],
                                desv_residual=np.sqrt(mejor["sse"] / len(y)),
                                mejora_bic=sin["bic"] - mejor["bic"],
                                crecimiento_sin_quiebre_pct=(np.exp(sin["beta"][1]) - 1) * 100,
                                alternativas="; ".join(", ".join(map(str, c)) or "ninguno" for c in alt)))
            for i, ((d0, d1), g) in enumerate(zip(tramos(anios, mejor["quiebres"]), crec), start=1):
                filas_tramos.append(dict(serie=s, variable=v, tramo=i, desde=d0, hasta=d1,
                                         crecimiento_anual_pct=g))
            filas_ajuste += [dict(serie=s, variable=v, anio=an, real=a.loc[an, v], ajuste=np.exp(f))
                             for an, f in zip(anios, mejor["ajuste"])]
            if v == "litros":
                periodos[s] = tramos(anios, mejor["quiebres"])

    # 2. descomposiciones en los tramos (en litros) de cada caso, más el periodo completo
    filas_desc, filas_contrib, filas_cont = [], [], []
    for caso in CASOS:
        for a0, a1 in periodos[caso] + [(anios[0], anios[-1])]:
            for s in COMPARAR[caso]:
                df = filtro(m, s)
                if SERIES[s]["grupo_tienda"] is not None:
                    filas_cont.append(dict(caso=caso, **tiendas_continuas(t, s, a0, a1)))
                d = descomponer(df, anuales[s], s, a0, a1)
                d.insert(0, "serie", s)
                d.insert(0, "hasta", a1)
                d.insert(0, "desde", a0)
                d.insert(0, "caso", caso)
                filas_desc.append(d)
                if s == caso:
                    for dim in SERIES[s]["dimensiones"]:
                        c = contribuciones(df, dim, a0, a1)
                        c.insert(0, "hasta", a1)
                        c.insert(0, "desde", a0)
                        c.insert(0, "caso", caso)
                        filas_contrib.append(c)

    series = pd.concat({s: a for s, a in anuales.items()}, names=["serie"]).reset_index()
    series.to_csv(REP / "f_series_anuales.csv", index=False)
    pd.DataFrame(resumen).to_csv(REP / "f_quiebres.csv", index=False)
    pd.DataFrame(filas_tramos).to_csv(REP / "f_tramos.csv", index=False)
    pd.DataFrame(filas_ajuste).to_csv(REP / "f_ajuste.csv", index=False)
    pd.concat(filas_desc, ignore_index=True).to_csv(REP / "f_descomposicion.csv", index=False)
    pd.concat(filas_contrib, ignore_index=True).to_csv(REP / "f_contribuciones.csv", index=False)
    pd.DataFrame(filas_cont).to_csv(REP / "f_tiendas_continuas.csv", index=False)
    calibrar().to_csv(REP / "f_calibracion.csv", index=False)
    pd.DataFrame([ultimo_dato(m, s) for s in SERIES]).to_csv(REP / "f_ultimo_dato.csv", index=False)

    r = pd.DataFrame(resumen)
    print(r[["serie", "variable", "quiebres", "mejora_bic", "alternativas"]].to_string(index=False))
    print(pd.DataFrame(filas_tramos).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
