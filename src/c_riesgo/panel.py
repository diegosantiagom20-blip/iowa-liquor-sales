"""C1. Panel tienda-periodo del ron Bacardi, con el objetivo de riesgo.

Unidad: una tienda en un periodo de 12 meses que termina en octubre (nov–oct). El periodo
se nombra por el año en que termina: 2026 = nov 2025 – oct 2026. Así se aprovecha 2026
hasta octubre sin mezclar meses incompletos (HANDOFF C1).

Universo: tiendas con compra de Bacardi mayor a $0 en el periodo t.

Variables del periodo t (solo usan información de t y de periodos anteriores):
- venta_bacardi, litros_bacardi: compra de Bacardi en t;
- cambio_1, cambio_2: cambio % de la venta de Bacardi contra t−1 y t−2. Quedan vacíos si
  la tienda no compró Bacardi en ese periodo (no se rellenan aquí);
- meses_activos: meses de t con compra de Bacardi (1–12);
- meses_sin_compra: meses entre la última compra de Bacardi y octubre de t (0–11);
- pct_ultimo_semestre: parte de la venta de Bacardi de t que cayó en mayo–octubre;
- share_bacardi: venta de Bacardi / venta total de ron de la tienda;
- venta_captain, venta_malibu, venta_ron: competidores y tamaño de la tienda en ron;
- cambio_ron_1: cambio % de la venta total de ron de la tienda contra t−1;
- precio_litro_rel: dólares por litro de Bacardi en la tienda, entre la mediana de las
  tiendas en ese periodo. Resume el mix de formatos: la tabla por tienda no trae formato,
  y el litro sale más barato en botellas grandes (precio = dólares / litros, HANDOFF §4.2);
- canal, condado: los del último mes de la tienda dentro de t.

Objetivo (usa t+1 y por eso nunca entra como variable):
- riesgo = 1 si la compra de Bacardi en t+1 cae más de 20% contra t, o la tienda deja de
  comprar. Queda vacío en el último periodo, que es el que se puntúa.

El panel arranca en 2015 para que t−1 y t−2 existan siempre como periodos completos
(el dato empieza en enero de 2012, así que el primer periodo completo es 2013).

Uso: python src/c_riesgo/panel.py  (imprime un resumen del panel)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RUTA_TIENDAS = RAIZ / "data" / "iowa_mensual_tienda_ron.parquet"
PRIMER_PERIODO = 2015
CAIDA_RIESGO = 0.20
TOPE_CAMBIO = 3.0  # los cambios % se recortan a +300%: una tienda nueva puede crecer 50 veces

NUMERICAS = [
    "venta_bacardi", "litros_bacardi", "cambio_1", "cambio_2", "meses_activos",
    "meses_sin_compra", "pct_ultimo_semestre", "share_bacardi", "venta_captain",
    "venta_malibu", "venta_ron", "cambio_ron_1", "precio_litro_rel",
]
CATEGORICAS = ["canal", "condado"]
VARIABLES = NUMERICAS + CATEGORICAS
# Columnas que miran a t+1: sirven para el objetivo y para evaluar, nunca para predecir.
FUTURAS = ["venta_siguiente", "riesgo", "deja_de_comprar"]


def cargar_tiendas() -> pd.DataFrame:
    """Tabla mensual tienda × marca de ron, con el periodo nov–oct de cada mes."""
    t = pd.read_parquet(RUTA_TIENDAS)
    t["mes"] = pd.to_datetime(t["mes"])
    t["periodo"] = t["mes"].dt.year + (t["mes"].dt.month >= 11).astype(int)
    return t


def periodos_completos(t: pd.DataFrame) -> list[int]:
    """Periodos con sus 12 meses dentro del dato."""
    meses = t.groupby("periodo")["mes"].nunique()
    return sorted(meses[meses == 12].index)


def etiqueta_periodo(periodo: int) -> str:
    return f"{periodo - 1}-11 a {periodo}-10"


def _cambio(actual: pd.Series, previo: pd.Series) -> pd.Series:
    """Cambio % contra un periodo anterior. Vacío si no hubo compra positiva antes."""
    cambio = actual / previo.where(previo > 0) - 1
    return cambio.clip(upper=TOPE_CAMBIO)


def _rezago(tabla: pd.DataFrame, columna: str, pasos: int) -> pd.Series:
    """Valor de `columna` para la misma tienda `pasos` periodos antes (o después si es negativo)."""
    origen = tabla[["tienda", "periodo", columna]].copy()
    origen["periodo"] = origen["periodo"] + pasos
    unido = tabla[["tienda", "periodo"]].merge(origen, on=["tienda", "periodo"], how="left")
    return unido[columna].set_axis(tabla.index)


def construir_panel(t: pd.DataFrame, primer_periodo: int = PRIMER_PERIODO) -> pd.DataFrame:
    """Una fila por tienda-periodo con las variables de t y el objetivo de t+1."""
    completos = periodos_completos(t)
    ultimo = completos[-1]
    t = t[t["periodo"].isin(completos)]

    # Venta por tienda, periodo y marca. Todas las tiendas con cualquier compra de ron.
    venta = t.pivot_table(index=["tienda", "periodo"], columns="grupo_marca",
                          values="venta_usd", aggfunc="sum", fill_value=0.0)
    for marca in ("Bacardi", "Captain Morgan", "Malibu"):
        if marca not in venta:
            venta[marca] = 0.0
    tabla = pd.DataFrame({
        "venta_bacardi": venta["Bacardi"],
        "venta_captain": venta["Captain Morgan"],
        "venta_malibu": venta["Malibu"],
        "venta_ron": venta.sum(axis=1),
    }).reset_index()

    bacardi = t[t["grupo_marca"] == "Bacardi"]
    litros = bacardi.groupby(["tienda", "periodo"])["litros"].sum().rename("litros_bacardi")
    tabla = tabla.merge(litros.reset_index(), on=["tienda", "periodo"], how="left")
    tabla["litros_bacardi"] = tabla["litros_bacardi"].fillna(0.0)

    # Ritmo de compra dentro del periodo: solo meses con compra positiva de Bacardi.
    compras = bacardi[bacardi["venta_usd"] > 0].copy()
    compras["hasta_octubre"] = (compras["periodo"] * 12 + 10) - (
        compras["mes"].dt.year * 12 + compras["mes"].dt.month)
    compras["venta_semestre"] = compras["venta_usd"].where(
        compras["mes"].dt.month.between(5, 10), 0.0)
    ritmo = compras.groupby(["tienda", "periodo"]).agg(
        meses_activos=("mes", "nunique"),
        meses_sin_compra=("hasta_octubre", "min"),
        venta_semestre=("venta_semestre", "sum"),
        venta_positiva=("venta_usd", "sum"),
    ).reset_index()
    ritmo["pct_ultimo_semestre"] = ritmo["venta_semestre"] / ritmo["venta_positiva"]
    tabla = tabla.merge(
        ritmo[["tienda", "periodo", "meses_activos", "meses_sin_compra", "pct_ultimo_semestre"]],
        on=["tienda", "periodo"], how="left")

    # Canal y condado: los del último mes de la tienda dentro del periodo.
    atributos = (t.sort_values("mes").groupby(["tienda", "periodo"])[["canal", "condado"]]
                 .last().reset_index())
    tabla = tabla.merge(atributos, on=["tienda", "periodo"], how="left")
    tabla["condado"] = tabla["condado"].fillna("DESCONOCIDO")

    # Historia: periodos anteriores de la misma tienda.
    tabla["cambio_1"] = _cambio(tabla["venta_bacardi"], _rezago(tabla, "venta_bacardi", 1))
    tabla["cambio_2"] = _cambio(tabla["venta_bacardi"], _rezago(tabla, "venta_bacardi", 2))
    tabla["cambio_ron_1"] = _cambio(tabla["venta_ron"], _rezago(tabla, "venta_ron", 1))

    # Futuro: solo para el objetivo.
    tabla["venta_siguiente"] = _rezago(tabla, "venta_bacardi", -1).fillna(0.0)

    panel = tabla[(tabla["venta_bacardi"] > 0) & (tabla["periodo"] >= primer_periodo)].copy()
    panel["share_bacardi"] = panel["venta_bacardi"] / panel["venta_ron"]
    precio = panel["venta_bacardi"] / panel["litros_bacardi"].where(panel["litros_bacardi"] > 0)
    panel["precio_litro_rel"] = precio / precio.groupby(panel["periodo"]).transform("median")

    con_futuro = panel["periodo"] < ultimo
    panel["venta_siguiente"] = panel["venta_siguiente"].where(con_futuro)
    # Las ventas se redondean a centavos para comparar: son sumas de montos en centavos y,
    # sin redondear, una caída de exactamente 20% quedaría de un lado u otro por ruido de
    # punto flotante. "Más de 20%" es estricto: caer justo 20% no cuenta como riesgo.
    limite = (1 - CAIDA_RIESGO) * panel["venta_bacardi"].round(2)
    panel["riesgo"] = (panel["venta_siguiente"].round(2) < limite - 1e-6
                       ).astype(float).where(con_futuro)
    panel["deja_de_comprar"] = (panel["venta_siguiente"] <= 0).astype(float).where(con_futuro)

    columnas = ["tienda", "periodo"] + VARIABLES + FUTURAS
    return panel[columnas].sort_values(["periodo", "tienda"]).reset_index(drop=True)


def cargar_panel() -> pd.DataFrame:
    return construir_panel(cargar_tiendas())


if __name__ == "__main__":
    panel = cargar_panel()
    print(f"Panel: {len(panel):,} filas, {panel['tienda'].nunique():,} tiendas, "
          f"periodos {panel['periodo'].min()}–{panel['periodo'].max()}")
    resumen = panel.groupby("periodo").agg(
        tiendas=("tienda", "size"),
        venta_bacardi=("venta_bacardi", "sum"),
        pct_riesgo=("riesgo", "mean"),
        pct_deja=("deja_de_comprar", "mean"),
    )
    resumen[["pct_riesgo", "pct_deja"]] *= 100
    print("\nPor periodo (el último no tiene objetivo: es el que se puntúa):")
    print(resumen.round(1).to_string())
    print("\nVacíos por variable (%):")
    print((panel[VARIABLES].isna().mean() * 100).round(1).to_string())
