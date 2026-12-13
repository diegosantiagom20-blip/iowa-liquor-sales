"""C3. Validación temporal de los modelos de riesgo.

Cortes: para probar en el periodo T se entrena con los periodos anteriores a T. El
objetivo de una fila del periodo t se conoce hasta octubre de t+1, así que al cierre de T
(cuando se haría la predicción) solo hay objetivo para los periodos hasta T−1. Entrenar
con T−1 o antes reproduce la información que habría en producción (notas 2.10 del curso).
Se prueba en T = 2023, 2024 y 2025 (sus objetivos se observan en 2024, 2025 y 2026).

Métricas por corte:
- auc: ROC-AUC, qué tan bien ordena;
- pr_auc: área bajo la curva precisión-recall (average precision), la principal;
- precision_top100, precision_top300: de las 100 (300) tiendas con mayor probabilidad,
  qué parte cayó de verdad. Compararla con `prevalencia`, que es lo que daría el azar;
- brier: error cuadrático de la probabilidad (menor es mejor). `brier_referencia` es el de
  predecir para todas la prevalencia observada;
- prob_media: probabilidad promedio, para compararla con `prevalencia`. Si queda abajo,
  el modelo subestima cuántas tiendas caen.

Métricas en dólares (venta en riesgo = probabilidad × venta de la tienda), como % de la
venta de Bacardi del periodo de prueba:
- venta_en_riesgo_pct: suma de la venta en riesgo;
- venta_tiendas_caen_pct: venta de las tiendas que de verdad cayeron (lo que la venta en
  riesgo estima);
- perdida_pct: dólares que de verdad se perdieron en esas tiendas (venta de t menos venta
  de t+1). Es mucho menor: una tienda que cae rara vez pierde toda su venta;
- razon_perdida: dólares perdidos / venta en riesgo. Sirve para pasar de venta en riesgo a
  pérdida esperada.

El orden por venta en riesgo (el del archivo final) contra elegir las más grandes:
- perdida_top100_pct, perdida_top100_tamano_pct: de los dólares perdidos, qué parte estaba
  en las 100 tiendas con más venta en riesgo, o en las 100 más grandes sin modelo;
- precision_top100_venta_riesgo, precision_top100_tamano: qué parte de esas 100 cayó.

Salidas en reports/: c_validacion_detalle.csv (una fila por corte y modelo),
c_validacion_resumen.csv (promedio y desviación de los 3 cortes),
c_validacion_predicciones.csv (probabilidad por tienda) y c_calibracion.csv (deciles).
Uso: python src/c_riesgo/validacion.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from modelos import MODELOS, ajustar, probabilidad
from panel import cargar_panel

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
PERIODOS_PRUEBA = [2023, 2024, 2025]
METRICAS = ["auc", "pr_auc", "precision_top100", "precision_top300", "brier",
            "brier_referencia", "prob_media", "venta_en_riesgo_pct", "venta_tiendas_caen_pct",
            "perdida_pct", "razon_perdida", "perdida_top100_pct", "perdida_top100_tamano_pct",
            "precision_top100_venta_riesgo", "precision_top100_tamano"]


def partir(panel: pd.DataFrame, periodo_prueba: int):
    """Entrenamiento: periodos anteriores al de prueba. Prueba: ese periodo."""
    entrenamiento = panel[panel["periodo"] < periodo_prueba]
    prueba = panel[panel["periodo"] == periodo_prueba]
    return entrenamiento, prueba


def _precision_top(y, orden, k):
    return y[orden[:k]].mean() * 100


def metricas(prueba: pd.DataFrame, prob: np.ndarray) -> dict:
    y = prueba["riesgo"].to_numpy().astype(int)
    venta = prueba["venta_bacardi"].to_numpy()
    perdida = np.where(y == 1, venta - prueba["venta_siguiente"].to_numpy(), 0.0)
    por_prob = np.argsort(-prob, kind="stable")
    por_venta_en_riesgo = np.argsort(-prob * venta, kind="stable")
    por_tamano = np.argsort(-venta, kind="stable")
    prevalencia = y.mean()
    return {
        "tiendas": len(y),
        "prevalencia": prevalencia * 100,
        "auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "precision_top100": _precision_top(y, por_prob, 100),
        "precision_top300": _precision_top(y, por_prob, 300),
        "brier": brier_score_loss(y, prob),
        "brier_referencia": prevalencia * (1 - prevalencia),
        "prob_media": prob.mean() * 100,
        "venta_en_riesgo_pct": (prob * venta).sum() / venta.sum() * 100,
        "venta_tiendas_caen_pct": venta[y == 1].sum() / venta.sum() * 100,
        "perdida_pct": perdida.sum() / venta.sum() * 100,
        "razon_perdida": perdida.sum() / (prob * venta).sum(),
        "perdida_top100_pct": perdida[por_venta_en_riesgo[:100]].sum() / perdida.sum() * 100,
        "perdida_top100_tamano_pct": perdida[por_tamano[:100]].sum() / perdida.sum() * 100,
        "precision_top100_venta_riesgo": _precision_top(y, por_venta_en_riesgo, 100),
        "precision_top100_tamano": _precision_top(y, por_tamano, 100),
    }


def evaluar(panel: pd.DataFrame, periodo_prueba: int, nombre: str):
    entrenamiento, prueba = partir(panel, periodo_prueba)
    modelo, parametros = ajustar(nombre, entrenamiento)
    prob = probabilidad(modelo, prueba)
    fila = {"periodo_prueba": periodo_prueba, "modelo": nombre}
    fila.update(metricas(prueba, prob))
    fila["parametros"] = str(parametros)
    predicciones = prueba[["tienda", "periodo", "venta_bacardi", "venta_siguiente", "riesgo"]].copy()
    predicciones.insert(0, "modelo", nombre)
    predicciones["prob_riesgo"] = prob
    return fila, predicciones


def correr_validacion(panel: pd.DataFrame):
    resultados = [evaluar(panel, p, m) for p in PERIODOS_PRUEBA for m in MODELOS]
    detalle = pd.DataFrame([fila for fila, _ in resultados])
    predicciones = pd.concat([pred for _, pred in resultados], ignore_index=True)
    return detalle, predicciones


def resumir(detalle: pd.DataFrame) -> pd.DataFrame:
    grupos = detalle.groupby("modelo")
    resumen = grupos[["prevalencia"] + METRICAS].mean()
    resumen["pr_auc_desv"] = grupos["pr_auc"].std()
    resumen["auc_desv"] = grupos["auc"].std()
    return resumen.reset_index().sort_values("pr_auc", ascending=False)


def calibracion(predicciones: pd.DataFrame, grupos: int = 10) -> pd.DataFrame:
    """Por modelo: deciles de probabilidad contra la tasa observada, juntando los 3 cortes."""
    filas = []
    for modelo, p in predicciones.groupby("modelo"):
        decil = pd.qcut(p["prob_riesgo"], grupos, labels=False, duplicates="drop") + 1
        tabla = p.groupby(decil).agg(tiendas=("riesgo", "size"),
                                     prob_media=("prob_riesgo", "mean"),
                                     tasa_observada=("riesgo", "mean")).reset_index(names="decil")
        tabla.insert(0, "modelo", modelo)
        filas.append(tabla)
    return pd.concat(filas, ignore_index=True)


if __name__ == "__main__":
    panel = cargar_panel()
    detalle, predicciones = correr_validacion(panel)
    resumen = resumir(detalle)
    SALIDA.mkdir(exist_ok=True)
    detalle.round(4).to_csv(SALIDA / "c_validacion_detalle.csv", index=False)
    resumen.round(4).to_csv(SALIDA / "c_validacion_resumen.csv", index=False)
    predicciones.round(4).to_csv(SALIDA / "c_validacion_predicciones.csv", index=False)
    calibracion(predicciones).round(4).to_csv(SALIDA / "c_calibracion.csv", index=False)
    pd.set_option("display.width", 220)
    print(detalle.round(3).to_string(index=False))
    print("\nPromedio de los 3 cortes (ordenado por PR-AUC):")
    print(resumen.round(3).to_string(index=False))
    print("\nCalibración (deciles de probabilidad, 3 cortes juntos):")
    print(calibracion(predicciones).round(3).to_string(index=False))
