"""B3. Validación temporal con origen móvil.

Cortes (HANDOFF B3): entrenar hasta dic 2022 y probar 2023; hasta dic 2023 y probar 2024;
hasta dic 2024 y probar 2025. Para cada variable (venta_usd, litros), escala (log, nivel)
y modelo se calculan:
- MAE, RMSE, MAPE y R² mensuales (las métricas de los notebooks 01 y 07 del curso) y MASE
  (MAE del modelo / MAE del ingenuo estacional dentro del entrenamiento, como en Hyndman);
- error % del total anual (la cifra del titular es anual);
- cobertura de los intervalos mensuales al 80% y 95%, y si el total anual cae en su
  intervalo al 80% y 95% (calibración, notebook 18 del curso).

Salidas: reports/b_validacion_detalle.csv (una fila por corte),
reports/b_validacion_resumen.csv (promedio de los 3 años, con su desviación estándar) y
reports/b_validacion_predicciones.csv (real y predicho mes a mes: residuos y conformal).
Uso: python src/b_pronostico/validacion.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import mean_absolute_error, r2_score

from modelos import MODELOS, pronosticar
from serie import VARIABLES, cargar_serie

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports"
ANIOS_PRUEBA = [2023, 2024, 2025]
ESCALAS = ["log", "nivel"]


def metricas(y_ent, y_real, punto, sims):
    ingenuo_ent = np.abs(y_ent.to_numpy()[12:] - y_ent.to_numpy()[:-12]).mean()
    real = y_real.to_numpy()
    error = real - punto
    li80, ls80 = np.quantile(sims, [0.10, 0.90], axis=0)
    li95, ls95 = np.quantile(sims, [0.025, 0.975], axis=0)
    total_sims = sims.sum(axis=1)
    t80 = np.quantile(total_sims, [0.10, 0.90])
    t95 = np.quantile(total_sims, [0.025, 0.975])
    total_real = real.sum()
    return {
        "mae": mean_absolute_error(real, punto),
        "r2": r2_score(real, punto),
        "mape": np.mean(np.abs(error / real)) * 100,
        "rmse": np.sqrt(np.mean(error**2)),
        "mase": np.mean(np.abs(error)) / ingenuo_ent,
        "error_anual_pct": (punto.sum() / total_real - 1) * 100,
        "cobertura_80": np.mean((real >= li80) & (real <= ls80)) * 100,
        "cobertura_95": np.mean((real >= li95) & (real <= ls95)) * 100,
        "anual_en_80": int(t80[0] <= total_real <= t80[1]),
        "anual_en_95": int(t95[0] <= total_real <= t95[1]),
    }


def evaluar(serie, variable, escala, anio, modelo):
    entrenamiento = serie[serie.index.year < anio]
    prueba = serie[serie.index.year == anio]
    punto, sims, detalle = pronosticar(
        modelo, entrenamiento[variable], entrenamiento, prueba, escala
    )
    fila = {"variable": variable, "escala": escala, "anio_prueba": anio, "modelo": modelo}
    fila.update(metricas(entrenamiento[variable], prueba[variable], punto, sims))
    fila["orden_sarima"] = str(detalle) if detalle else ""
    predicciones = pd.DataFrame({"variable": variable, "escala": escala, "anio_prueba": anio,
                                 "modelo": modelo, "mes": prueba.index,
                                 "real": prueba[variable].to_numpy(), "predicho": punto})
    return fila, predicciones


def correr_validacion(serie):
    tareas = [
        (v, e, a, m) for v in VARIABLES for e in ESCALAS for a in ANIOS_PRUEBA for m in MODELOS
    ]
    resultados = Parallel(n_jobs=-1)(delayed(evaluar)(serie, *t) for t in tareas)
    detalle = pd.DataFrame([fila for fila, _ in resultados])
    predicciones = pd.concat([pred for _, pred in resultados], ignore_index=True)
    return detalle, predicciones


def resumir(detalle):
    columnas = ["mae", "r2", "mape", "rmse", "mase", "error_anual_pct", "cobertura_80", "cobertura_95",
                "anual_en_80", "anual_en_95"]
    grupos = detalle.groupby(["variable", "escala", "modelo"])
    resumen = grupos[columnas].mean()
    resumen["mase_desv"] = grupos["mase"].std()
    resumen["error_anual_abs"] = grupos["error_anual_pct"].apply(lambda x: x.abs().mean())
    return resumen.reset_index().sort_values(["variable", "mase"])


if __name__ == "__main__":
    serie = cargar_serie()
    detalle, predicciones = correr_validacion(serie)
    resumen = resumir(detalle)
    SALIDA.mkdir(exist_ok=True)
    detalle.round(4).to_csv(SALIDA / "b_validacion_detalle.csv", index=False)
    resumen.round(4).to_csv(SALIDA / "b_validacion_resumen.csv", index=False)
    predicciones.round(4).to_csv(SALIDA / "b_validacion_predicciones.csv", index=False)
    pd.set_option("display.width", 200)
    print(detalle.round(2).to_string(index=False))
    print("\nPromedio 2023–2025 (ordenado por MASE):")
    print(resumen.round(2).to_string(index=False))
