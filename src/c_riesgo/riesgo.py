"""C4. Lista final de tiendas en riesgo y qué variables explican el riesgo.

1. Lee reports/c_validacion_resumen.csv (de validacion.py) y elige el modelo con mayor
   PR-AUC promedio en los 3 cortes. Comprueba que le gane a la logística (el baseline)
   en cada corte.
2. Reentrena con todos los periodos que tienen objetivo (2015–2025) y puntúa el último
   periodo (nov 2025 – oct 2026): la probabilidad de que la tienda caiga más de 20% o
   deje de comprar entre nov 2026 y oct 2027.
3. Escribe:
   - data/tiendas_riesgo.parquet: tienda, periodo, prob_riesgo, venta_actual,
     venta_en_riesgo (= prob_riesgo × venta_actual), canal, condado (contrato de HANDOFF C4);
   - reports/c_resumen_lista.csv: totales de la lista y la pérdida esperada en dólares;
   - reports/c_importancia.csv: importancia por permutación del modelo elegido, medida en
     el último corte de validación (entrena antes de 2025, prueba en 2025);
   - reports/c_coeficientes.csv: coeficientes de la logística con variables estandarizadas;
   - reports/c_riesgo_por_canal.csv, reports/c_top_tiendas.csv y reports/c_perfil_top100.csv:
     dónde está el riesgo y cómo son las tiendas de mayor riesgo.

Cómo leer `venta_en_riesgo`: es la venta de las tiendas que probablemente caen, no los
dólares que se van a perder (una tienda que cae rara vez pierde toda su venta). Para pasar a
dólares perdidos se usa `razon_perdida` de la validación (dólares perdidos / venta en
riesgo, en los 3 cortes). Supuesto: esa razón se mantiene en el periodo que se puntúa.

La importancia y los coeficientes describen al modelo: no son efectos causales.
Uso: python src/c_riesgo/riesgo.py  (antes: python src/c_riesgo/validacion.py)
"""
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance

from modelos import SEMILLA, ajustar, matriz, probabilidad
from panel import NUMERICAS, cargar_panel, cargar_tiendas, etiqueta_periodo
from validacion import PERIODOS_PRUEBA, partir

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
RUTA_SALIDA = RAIZ / "data" / "tiendas_riesgo.parquet"
BASELINE = "logistica"
CONTRATO = ["tienda", "periodo", "prob_riesgo", "venta_actual", "venta_en_riesgo",
            "canal", "condado"]


def elegir_modelo():
    resumen = pd.read_csv(REPORTES / "c_validacion_resumen.csv")
    detalle = pd.read_csv(REPORTES / "c_validacion_detalle.csv")
    elegido = resumen.sort_values("pr_auc", ascending=False).iloc[0]["modelo"]
    pr = detalle.pivot(index="periodo_prueba", columns="modelo", values="pr_auc")
    gana = elegido == BASELINE or bool((pr[elegido] > pr[BASELINE]).all())
    return elegido, gana, pr


def puntuar(panel, nombre):
    """Entrena con los periodos que ya tienen objetivo y puntúa el último periodo."""
    ultimo = panel["periodo"].max()
    entrenamiento = panel[panel["periodo"] < ultimo]
    actual = panel[panel["periodo"] == ultimo]
    modelo, parametros = ajustar(nombre, entrenamiento)
    salida = pd.DataFrame({
        "tienda": actual["tienda"].to_numpy(),
        "periodo": etiqueta_periodo(ultimo),
        "prob_riesgo": probabilidad(modelo, actual),
        "venta_actual": actual["venta_bacardi"].to_numpy(),
    })
    salida["venta_en_riesgo"] = salida["prob_riesgo"] * salida["venta_actual"]
    salida["canal"] = actual["canal"].to_numpy()
    salida["condado"] = actual["condado"].to_numpy()
    salida = salida.sort_values("venta_en_riesgo", ascending=False).reset_index(drop=True)
    return salida[CONTRATO], parametros


def resumen_lista(salida, nombre):
    """Totales de la lista y pérdida esperada con la razón observada en la validación."""
    detalle = pd.read_csv(REPORTES / "c_validacion_detalle.csv")
    razon = detalle.loc[detalle["modelo"] == nombre, "razon_perdida"]
    venta, en_riesgo = salida["venta_actual"].sum(), salida["venta_en_riesgo"].sum()
    por_riesgo = salida.sort_values("venta_en_riesgo", ascending=False)
    top = por_riesgo.head(100)
    grandes = salida.sort_values("venta_actual", ascending=False).head(100)
    filas = {
        "tiendas": len(salida),
        "venta_actual": venta,
        "prob_media_pct": salida["prob_riesgo"].mean() * 100,
        "venta_en_riesgo": en_riesgo,
        "venta_en_riesgo_pct": en_riesgo / venta * 100,
        "razon_perdida_min": razon.min(),
        "razon_perdida_media": razon.mean(),
        "razon_perdida_max": razon.max(),
        "perdida_esperada_min": en_riesgo * razon.min(),
        "perdida_esperada_media": en_riesgo * razon.mean(),
        "perdida_esperada_max": en_riesgo * razon.max(),
        "top100_venta_en_riesgo": top["venta_en_riesgo"].sum(),
        "top100_venta_actual": top["venta_actual"].sum(),
        "top100_coinciden_con_mas_grandes": len(set(top["tienda"]) & set(grandes["tienda"])),
        "top300_venta_en_riesgo": por_riesgo["venta_en_riesgo"].head(300).sum(),
    }
    return pd.DataFrame({"concepto": list(filas), "valor": list(filas.values())})


def importancia(panel, nombre):
    """Cuánto baja el PR-AUC del último corte al revolver cada variable (20 repeticiones)."""
    entrenamiento, prueba = partir(panel, PERIODOS_PRUEBA[-1])
    modelo, _ = ajustar(nombre, entrenamiento)
    resultado = permutation_importance(
        modelo, matriz(prueba), prueba["riesgo"].astype(int), scoring="average_precision",
        n_repeats=20, random_state=SEMILLA)
    tabla = pd.DataFrame({"variable": matriz(prueba).columns,
                          "baja_pr_auc": resultado.importances_mean,
                          "desviacion": resultado.importances_std})
    return tabla.sort_values("baja_pr_auc", ascending=False).reset_index(drop=True)


def coeficientes(panel):
    """Logística con todos los periodos con objetivo. Variables numéricas estandarizadas."""
    entrenamiento = panel[panel["riesgo"].notna()]
    modelo, _ = ajustar(BASELINE, entrenamiento)
    nombres = modelo.named_steps["preprocesador"].get_feature_names_out()
    tabla = pd.DataFrame({"variable": nombres,
                          "coeficiente": modelo.named_steps["clasificador"].coef_[0]})
    tabla["variable"] = tabla["variable"].str.replace(r"^(num|cat)__", "", regex=True)
    orden = tabla["coeficiente"].abs().sort_values(ascending=False).index
    return tabla.loc[orden].reset_index(drop=True)


def riesgo_por_canal(salida):
    tabla = salida.groupby("canal").agg(
        tiendas=("tienda", "size"), prob_media=("prob_riesgo", "mean"),
        venta_actual=("venta_actual", "sum"), venta_en_riesgo=("venta_en_riesgo", "sum"))
    tabla["pct_venta_en_riesgo"] = tabla["venta_en_riesgo"] / tabla["venta_actual"] * 100
    return tabla.sort_values("venta_en_riesgo", ascending=False).reset_index()


def top_tiendas(salida, tiendas, cuantas=20):
    """Las tiendas con más venta en riesgo, con su nombre (del último mes del periodo)."""
    nombres = tiendas.sort_values("mes").groupby("tienda")["nombre_tienda"].last()
    tabla = salida.head(cuantas).copy()
    tabla.insert(1, "nombre_tienda", tabla["tienda"].map(nombres))
    return tabla.drop(columns="periodo")


def perfil_top(panel, salida, cuantas=100):
    """Medianas de las variables: las `cuantas` tiendas de mayor probabilidad contra el resto."""
    actual = panel[panel["periodo"] == panel["periodo"].max()].set_index("tienda")
    top = salida.sort_values("prob_riesgo", ascending=False)["tienda"].head(cuantas)
    grupo = actual.index.isin(top)
    return pd.DataFrame({f"top_{cuantas}_por_probabilidad": actual.loc[grupo, NUMERICAS].median(),
                         "resto": actual.loc[~grupo, NUMERICAS].median()}).reset_index(names="variable")


if __name__ == "__main__":
    panel = cargar_panel()
    nombre, gana, pr = elegir_modelo()
    print(f"Modelo elegido: {nombre}. PR-AUC por corte:")
    print(pr.round(3).to_string())
    print(f"¿Le gana a la logística en los 3 cortes? {'sí' if gana else 'NO'}")

    salida, parametros = puntuar(panel, nombre)
    salida.to_parquet(RUTA_SALIDA, index=False)
    print(f"\nEscrito {RUTA_SALIDA.relative_to(RAIZ)} ({len(salida)} tiendas). "
          f"Hiperparámetros: {parametros}")
    lista = resumen_lista(salida, nombre)
    r = lista.set_index("concepto")["valor"]
    print(f"Venta de Bacardi del periodo: ${r['venta_actual']:,.0f}. "
          f"Venta en riesgo: ${r['venta_en_riesgo']:,.0f} ({r['venta_en_riesgo_pct']:.1f}%). "
          f"Probabilidad media: {r['prob_media_pct']:.1f}%")
    print(f"Pérdida esperada (venta en riesgo × razón de la validación, "
          f"{r['razon_perdida_min']:.3f} a {r['razon_perdida_max']:.3f}): "
          f"${r['perdida_esperada_min']:,.0f} a ${r['perdida_esperada_max']:,.0f}")
    print(f"Top 100 por venta en riesgo: ${r['top100_venta_en_riesgo']:,.0f}; "
          f"{r['top100_coinciden_con_mas_grandes']:.0f} de esas 100 están entre las 100 más grandes")

    tablas = {
        "c_resumen_lista.csv": lista,
        "c_importancia.csv": importancia(panel, nombre),
        "c_coeficientes.csv": coeficientes(panel),
        "c_riesgo_por_canal.csv": riesgo_por_canal(salida),
        "c_top_tiendas.csv": top_tiendas(salida, cargar_tiendas()),
        "c_perfil_top100.csv": perfil_top(panel, salida),
    }
    pd.set_option("display.width", 220)
    for archivo, tabla in tablas.items():
        tabla.round(4).to_csv(REPORTES / archivo, index=False)
        print(f"\nreports/{archivo}:")
        print(tabla.head(20).round(3).to_string(index=False))
