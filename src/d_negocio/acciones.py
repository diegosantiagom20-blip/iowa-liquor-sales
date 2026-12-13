"""Parte 5. Oportunidad y acciones para Bacardi -> reports/d_*.csv

Cuatro acciones (PLAN.md §3, parte 5): entrar al ron especiado, recuperar el saborizado, crecer en
conveniencia / gasolinera y crecer en la botella de 1.75 L. Para cada una:

1. Meta: una participación de Bacardi en el segmento que ya se vio en el propio dato (el comparable):
   - especiado: la participación que alcanzó en 2025 la marca que entró a la línea con más éxito (tenía
     menos de 0.5% en 2019); no cuentan las marcas propias de los clubes de precios;
   - saborizado: la participación que tenía Bacardi en la línea en 2019, antes de la pandemia;
   - conveniencia y 1.75 L: la participación de Bacardi en el resto de los canales o de los formatos.
2. Valor de la meta en 2029 = (meta − participación de Bacardi en 2025) × tamaño del segmento en 2029.
   El tamaño sale de la parte 3 (data/proyecciones_2029_ron.parquet, escenario central). La conveniencia no
   está proyectada: se usa el ron proyectado × la parte del ron que se vendió en conveniencia en 2025.
3. Economía, todo marcado como SUPUESTO:
   - efectividad: qué parte de la meta se logra;
   - recargo del estado: los dólares del dato son el precio del estado a las tiendas; el estado le suma al
     costo del proveedor hasta 50% en promedio (Iowa Code § 123.24), así que lo que le llega a Bacardi es
     venta / 1.5;
   - margen de Bacardi sobre su venta al estado.
   La contribución resultante es el GASTO MÁXIMO ANUAL que la acción podría costar y aun así pagarse. No se
   inventa un costo: no hay datos de gasto comercial.
4. Sensibilidad: ±50% en la efectividad, el margen y la brecha; el intervalo de 80% de la parte 3 y su
   escenario de tendencia reciente para el tamaño del segmento.

Supuesto de fondo: sin la acción, Bacardi se queda con su participación de 2025 en el segmento. Las acciones se
traslapan (un saborizado de 1.75 L vendido en una gasolinera cuenta en tres), así que sus valores NO se suman.

Uso: python src/d_negocio/acciones.py   (después corre informe.py)
Lee: data/iowa_mensual_marca.parquet y data/proyecciones_2029_ron.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
DATOS, REP = RAIZ / "data", RAIZ / "reports"

VARIABLES = ["venta_usd", "litros"]
ANIO_ENTRADA = 2019              # para el comparable del especiado: marcas que casi no existían este año
UMBRAL_ENTRANTE = 0.005          # menos de 0.5% de la línea en ANIO_ENTRADA
MARCAS_PROPIAS = ["Members Mark", "Kirkland"]   # marcas propias de Sam's Club y Costco: no son un comparable
# SUPUESTOS (no salen del dato). La sensibilidad los mueve ±50%.
SUPUESTOS = {
    "efectividad": 0.5,          # parte de la meta que se logra en 2029
    "recargo_estado": 0.5,       # Iowa Code § 123.24: hasta 50% sobre el costo del proveedor, en promedio
    "margen_bacardi": 0.5,       # margen de contribución de Bacardi sobre su venta al estado
}
VARIACION = 0.5                  # ±50% en la sensibilidad

ACCIONES = {
    "especiado": dict(nombre="Entrar al ron especiado", dim="segmento_ron", valor="Especiado",
                      serie="Ron especiado", comparable="entrante"),
    "saborizado": dict(nombre="Recuperar el ron saborizado", dim="segmento_ron", valor="Saborizado",
                       serie="Ron saborizado", comparable="historia", anio_ref=2019),
    "conveniencia": dict(nombre="Crecer en conveniencia / gasolinera", dim="canal",
                         valor="Conveniencia / gasolinera", serie=None, comparable="resto"),
    "1.75 L": dict(nombre="Crecer en la botella de 1.75 L", dim="formato", valor="1.75 L o más",
                   serie="Ron 1.75 L o más", comparable="resto"),
}


# ---------- datos ----------
def cargar():
    """El ron por año (solo años completos) y las proyecciones del ron de la parte 3."""
    m = pd.read_parquet(DATOS / "iowa_mensual_marca.parquet")
    m["mes"] = pd.to_datetime(m["mes"])
    por_anio = m["mes"].drop_duplicates().dt.year.value_counts()
    completos = sorted(por_anio[por_anio == 12].index)
    m["anio"] = m["mes"].dt.year
    ron = m[(m["familia"] == "Ron") & m["anio"].isin(completos)]
    proy = pd.read_parquet(DATOS / "proyecciones_2029_ron.parquet")
    return ron, proy, completos[-1]


def participacion(ron, marca, dim, valor, anio, v, fuera=False):
    """Parte de la marca en el ron de un segmento (o fuera de él, con fuera=True) en un año."""
    a = ron[ron["anio"] == anio]
    seg = a[a[dim] != valor] if fuera else a[a[dim] == valor]
    total = seg[v].sum()
    return seg.loc[seg["marca"] == marca, v].sum() / total if total else np.nan


def entrante(ron, dim, valor, anio):
    """La marca que entró a la línea con más éxito: menos de UMBRAL_ENTRANTE en ANIO_ENTRADA (en litros) y la
    mayor participación en `anio`. Sin Bacardi ni marcas propias de clubes de precios."""
    seg = ron[ron[dim] == valor]
    p = seg[seg["anio"].isin([ANIO_ENTRADA, anio])].pivot_table(index="marca", columns="anio", values="litros",
                                                                aggfunc="sum").fillna(0.0)
    p = p / p.sum()
    p = p.drop(index=["Bacardi"] + MARCAS_PROPIAS, errors="ignore")
    candidatas = p[p[ANIO_ENTRADA] < UMBRAL_ENTRANTE]
    return candidatas[anio].idxmax()


def comparable(ron, accion, anio, v):
    """(meta, descripción) de la acción en la variable v."""
    a = ACCIONES[accion]
    if a["comparable"] == "entrante":
        marca = entrante(ron, a["dim"], a["valor"], anio)
        return (participacion(ron, marca, a["dim"], a["valor"], anio, v),
                f"{marca}: entró a la línea después de {ANIO_ENTRADA} y es la entrante más grande en {anio}")
    if a["comparable"] == "historia":
        r = a["anio_ref"]
        return (participacion(ron, "Bacardi", a["dim"], a["valor"], r, v),
                f"la participación de Bacardi en la línea en {r}")
    return (participacion(ron, "Bacardi", a["dim"], a["valor"], anio, v, fuera=True),
            "la participación de Bacardi en el resto del ron en " + str(anio))


def tamano_segmento(ron, proy, accion, v, anio_base, anio_meta, escenario="central"):
    """Tamaño del segmento en anio_meta (valor, li_80, ls_80) según la parte 3. La conveniencia no está
    proyectada: SUPUESTO de que conserva la parte del ron que tuvo en anio_base."""
    a = ACCIONES[accion]
    sel = lambda s: proy[(proy["serie"] == s) & (proy["anio"] == anio_meta) & (proy["variable"] == v)
                         & (proy["escenario"] == escenario)].iloc[0]
    if a["serie"] is not None:
        r = sel(a["serie"])
        return r["valor"], r["li_80"], r["ls_80"]
    r = sel("Ron")
    b = ron[ron["anio"] == anio_base]
    parte = b.loc[b[a["dim"]] == a["valor"], v].sum() / b[v].sum()
    return r["valor"] * parte, r["li_80"] * parte, r["ls_80"] * parte


def economia(valor_meta_usd, efectividad, recargo, margen):
    """De la venta del estado (dólares del dato) a la contribución anual para Bacardi."""
    venta_estado = valor_meta_usd * efectividad
    ingreso_bacardi = venta_estado / (1 + recargo)
    return venta_estado, ingreso_bacardi, ingreso_bacardi * margen


def evaluar(ron, proy, anio_base, anio_meta, sup=SUPUESTOS, factor_brecha=1.0, tamano="central"):
    """Una fila por acción con la meta, la brecha, el tamaño del segmento y el valor en litros y dólares."""
    base = proy[(proy["serie"] == "Bacardi") & (proy["anio"] == anio_meta) & (proy["escenario"] == "central")]
    base = base.set_index("variable")["valor"]
    filas = []
    for k, a in ACCIONES.items():
        fila = dict(accion=k, nombre=a["nombre"])
        for v in VARIABLES:
            actual = participacion(ron, "Bacardi", a["dim"], a["valor"], anio_base, v)
            meta, desc = comparable(ron, k, anio_base, v)
            brecha = max(meta - actual, 0.0) * factor_brecha
            esc = "reciente" if tamano == "reciente" else "central"
            t, li, ls = tamano_segmento(ron, proy, k, v, anio_base, anio_meta, esc)
            t = {"central": t, "reciente": t, "li_80": li, "ls_80": ls}[tamano]
            fila.update({f"actual_{v}": actual, f"meta_{v}": meta, f"brecha_{v}": brecha,
                         f"segmento_{v}": t, f"valor_meta_{v}": brecha * t,
                         f"valor_esperado_{v}": brecha * t * sup["efectividad"],
                         f"pct_base_{v}": brecha * t * sup["efectividad"] / base[v] * 100})
            if v == "litros":
                fila["comparable"] = desc
        venta, ingreso, contrib = economia(fila["valor_meta_venta_usd"], sup["efectividad"], sup["recargo_estado"],
                                           sup["margen_bacardi"])
        fila.update(ingreso_bacardi=ingreso, gasto_maximo=contrib)
        filas.append(fila)
    return pd.DataFrame(filas)


def sensibilidad(ron, proy, anio_base, anio_meta):
    """Gasto máximo de cada acción al mover un factor a la vez."""
    casos = [("central", "Central", {}, 1.0, "central")]
    for s in ["efectividad", "margen_bacardi"]:
        for signo, nom in [(-1, "baja"), (1, "alta")]:
            sup = dict(SUPUESTOS, **{s: SUPUESTOS[s] * (1 + signo * VARIACION)})
            casos.append((s, f"{s} {nom}", sup, 1.0, "central"))
    for signo, nom in [(-1, "baja"), (1, "alta")]:
        casos.append(("brecha", f"brecha {nom}", {}, 1 + signo * VARIACION, "central"))
    casos += [("segmento", "segmento li_80", {}, 1.0, "li_80"), ("segmento", "segmento ls_80", {}, 1.0, "ls_80"),
              ("segmento", "segmento escenario reciente", {}, 1.0, "reciente")]
    filas = []
    for factor, caso, cambio, fb, tam in casos:
        sup = dict(SUPUESTOS, **cambio)
        r = evaluar(ron, proy, anio_base, anio_meta, sup, fb, tam)
        r["orden"] = r["gasto_maximo"].rank(ascending=False).astype(int)
        for x in r.itertuples():
            filas.append(dict(accion=x.accion, factor=factor, caso=caso, gasto_maximo=x.gasto_maximo,
                              valor_esperado_venta_usd=x.valor_esperado_venta_usd,
                              valor_esperado_litros=x.valor_esperado_litros, orden=x.orden))
    return pd.DataFrame(filas)


def contexto(ron, proy, anio_base, anio_meta):
    """Números de referencia: Bacardi y los segmentos en anio_base y su proyección central a anio_meta."""
    filas = []
    for v in VARIABLES:
        b = proy[(proy["serie"] == "Bacardi") & (proy["anio"] == anio_meta) & (proy["escenario"] == "central")
                 & (proy["variable"] == v)].iloc[0]
        real = ron.loc[(ron["anio"] == anio_base) & (ron["marca"] == "Bacardi"), v].sum()
        filas.append(dict(variable=v, bacardi_base=real, bacardi_meta=b["valor"], bacardi_li_80=b["li_80"],
                          bacardi_ls_80=b["ls_80"], cambio_pct=(b["valor"] / real - 1) * 100,
                          anio_base=anio_base, anio_meta=anio_meta))
    return pd.DataFrame(filas)


def main():
    ron, proy, anio_base = cargar()
    anio_meta = int(proy["anio"].max())
    REP.mkdir(exist_ok=True)
    acc = evaluar(ron, proy, anio_base, anio_meta)
    acc.to_csv(REP / "d_acciones.csv", index=False)
    sensibilidad(ron, proy, anio_base, anio_meta).to_csv(REP / "d_sensibilidad.csv", index=False)
    contexto(ron, proy, anio_base, anio_meta).to_csv(REP / "d_contexto.csv", index=False)
    pd.DataFrame([dict(supuesto=k, valor=v) for k, v in SUPUESTOS.items()]).to_csv(REP / "d_supuestos.csv",
                                                                                     index=False)
    cols = ["accion", "actual_litros", "meta_litros", "segmento_litros", "valor_esperado_litros",
            "actual_venta_usd", "meta_venta_usd", "valor_esperado_venta_usd", "pct_base_venta_usd", "gasto_maximo"]
    print(acc[cols].round(3).to_string(index=False))
    print(acc[["accion", "comparable"]].to_string(index=False))


if __name__ == "__main__":
    main()
