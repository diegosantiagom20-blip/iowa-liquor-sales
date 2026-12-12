"""Intervalos con Split Conformal Prediction (notebook 18 del curso) para el modelo elegido.

En clase, el conjunto de calibración se separa al azar. En una serie no se puede barajar,
así que la calibración son los errores fuera de muestra de la validación de origen móvil
(2023, 2024 y 2025): el modelo nunca vio esos meses cuando los pronosticó.

Score de no conformidad: |log(real) − log(predicho)|, el error relativo, para que un
mismo intervalo sirva en meses altos y bajos. Cuantil conforme como en el notebook 18:
q = cuantil de orden ⌈(n + 1)(1 − α)⌉ / n, e intervalo = predicho · exp(±q).

1. Revisión de cobertura, dejando un año fuera: se calibra con 2 años y se mide en el tercero.
2. Intervalo final: calibrado con los 36 meses y aplicado al pronóstico de data/pronostico_2027.parquet.

Advertencias:
- La garantía de cobertura supone intercambiabilidad. Una serie con tendencia no la cumple
  del todo, así que la cobertura es aproximada (notas 4.7.8).
- Los errores de validación son de 1 a 12 meses adelante; 2027 está de 3 a 14 meses adelante.
- Da intervalos mensuales. Para el total anual se necesitarían muchos años de calibración
  (solo hay 3), así que el intervalo anual sigue siendo el de las simulaciones.

Salidas: reports/b_conformal_cobertura.csv y reports/b_intervalos_conformales.csv.
Uso: python src/b_pronostico/conformal.py  (después de validacion.py y pronostico.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
RUTA_PREDICCIONES = RAIZ / "reports" / "b_validacion_predicciones.csv"
RUTA_PRONOSTICO = RAIZ / "data" / "pronostico_2027.parquet"
NIVELES = [0.80, 0.95]


def cuantil_conforme(scores, nivel):
    """Cuantil conforme del notebook 18 (con la corrección de muestra finita)."""
    n = len(scores)
    orden = min(np.ceil((n + 1) * nivel) / n, 1.0)
    return np.quantile(scores, orden, method="higher")


def scores_del_modelo(predicciones, variable, modelo_escala):
    modelo, escala = modelo_escala.rsplit("_", 1)
    p = predicciones[(predicciones["variable"] == variable) & (predicciones["modelo"] == modelo)
                     & (predicciones["escala"] == escala)].copy()
    p["score"] = np.abs(np.log(p["real"]) - np.log(p["predicho"]))
    return p


def revisar_cobertura(p, variable):
    """Calibra con dos años y mide la cobertura en el que queda fuera."""
    filas = []
    for anio in sorted(p["anio_prueba"].unique()):
        calibracion = p.loc[p["anio_prueba"] != anio, "score"].to_numpy()
        prueba = p[p["anio_prueba"] == anio]
        for nivel in NIVELES:
            q = cuantil_conforme(calibracion, nivel)
            dentro = prueba["score"] <= q
            filas.append({"variable": variable, "anio_fuera": anio, "nivel_pct": int(nivel * 100),
                          "q_relativo_pct": (np.exp(q) - 1) * 100,
                          "cobertura_pct": dentro.mean() * 100})
    return filas


if __name__ == "__main__":
    predicciones = pd.read_csv(RUTA_PREDICCIONES)
    pronostico = pd.read_parquet(RUTA_PRONOSTICO)
    coberturas, intervalos = [], []
    for variable, grupo in pronostico.groupby("variable", sort=False):
        modelo_escala = grupo["modelo"].iloc[0]
        p = scores_del_modelo(predicciones, variable, modelo_escala)
        coberturas += revisar_cobertura(p, variable)
        tabla = grupo[["mes", "variable", "modelo", "esperado"]].copy()
        for nivel in NIVELES:
            q = cuantil_conforme(p["score"].to_numpy(), nivel)
            etiqueta = int(nivel * 100)
            tabla[f"li_{etiqueta}_conformal"] = tabla["esperado"] * np.exp(-q)
            tabla[f"ls_{etiqueta}_conformal"] = tabla["esperado"] * np.exp(q)
        intervalos.append(tabla)
    cobertura = pd.DataFrame(coberturas)
    intervalos = pd.concat(intervalos, ignore_index=True)
    cobertura.round(2).to_csv(RAIZ / "reports" / "b_conformal_cobertura.csv", index=False)
    intervalos.round(2).to_csv(RAIZ / "reports" / "b_intervalos_conformales.csv", index=False)
    pd.set_option("display.width", 200)
    print("Cobertura dejando un año fuera (nominal 80% y 95%):")
    print(cobertura.round(1).to_string(index=False))
    print("\nPromedio por variable y nivel:")
    print(cobertura.groupby(["variable", "nivel_pct"])["cobertura_pct"].mean().round(1).to_string())
    print("\nIntervalos conformales del pronóstico (primeros meses):")
    print(intervalos.groupby("variable").head(3).round(0).to_string(index=False))
