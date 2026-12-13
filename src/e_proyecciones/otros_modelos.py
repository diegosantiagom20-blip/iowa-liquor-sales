"""Parte 3. Otros ensambles de árboles sobre crecimientos (análisis de sensibilidad).

Cambia el HistGradientBoosting de gbm_var por un Random Forest y por Extra Trees (mismas
variables, mismo panel de 4 series, random_state=42) y repite la validación de la tendencia
larga (cortes 2017–2024, horizontes 1–5). Sirve para responder si otro ensamble de árboles
le gana al baseline. LightGBM no se prueba: no corre bien en las Mac del equipo (HANDOFF §2)
y HistGradientBoosting es el mismo algoritmo (boosting con histogramas) dentro de scikit-learn.

No cambia los modelos ni las salidas oficiales.
Salida: reports/e_otros_modelos.csv. Uso: python src/e_proyecciones/otros_modelos.py (~20 s)
"""
import importlib
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

import modelos_proyeccion as mp
from series import anual, cargar_series

RAIZ = Path(__file__).resolve().parents[2]
ARBOLES = {
    "random_forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=10, random_state=mp.SEMILLA),
    "extra_trees": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=10, random_state=mp.SEMILLA),
}


def correr(nombre, anio_corte):
    importlib.reload(mp)
    mp._gbm = ARBOLES[nombre]
    tabla = cargar_series()
    real = anual(tabla)
    corte = pd.Timestamp(f"{anio_corte}-12-01")
    fin = min(anio_corte + 5, 2025)
    a = mp.anual_proyectado(tabla, mp.proyectar("gbm_var", tabla, corte, f"{fin}-12-01"), corte)
    return [{"modelo": nombre, "anio_corte": anio_corte, "horizonte": anio - anio_corte, "serie": s,
             "error_pct": (a.loc[anio, s] / real.loc[anio, s] - 1) * 100}
            for anio in a.index for s in tabla.columns]


if __name__ == "__main__":
    res = Parallel(n_jobs=-1)(delayed(correr)(m, c) for m in ARBOLES for c in range(2017, 2025))
    d = pd.DataFrame([f for r in res for f in r])
    d.to_csv(RAIZ / "reports" / "e_otros_modelos.csv", index=False)
    d["ape"] = d["error_pct"].abs()
    print("MAPE del total anual (%), todos los cortes:")
    print(d.pivot_table(index="modelo", columns="horizonte", values="ape").round(2).to_string())
    print("\nCortes de 2020 en adelante:")
    print(d[d["anio_corte"] >= 2020].pivot_table(index="modelo", columns="horizonte", values="ape").round(2).to_string())
