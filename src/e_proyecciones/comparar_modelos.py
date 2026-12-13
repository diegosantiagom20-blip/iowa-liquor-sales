"""Parte 3. Comparación de los modelos de regresión del temario del curso.

Todos usan el mismo marco que gbm_var: un panel con las 4 series, la variable objetivo es el
crecimiento interanual g_t = log y_t − log y_{t−12} y las variables son los crecimientos de
hace 12 meses de las 4 series, el cambio por pandemia, el cambio en días hábiles y la
serie. Se modelan crecimientos (no niveles) porque KNN, árboles, SVR y redes no extrapolan
una tendencia en niveles. La proyección es recursiva, año por año.

Modelos (notebook del curso):
- regresion_lineal (02), ridge y lasso (04), elastic_net (04 / notas de regularización),
- pcr: PCA + regresión lineal (13),
- knn (06), sobre crecimientos, y knn_niveles: KNN sobre niveles, que con k = 1 es el
  baseline y con k > 1 promedia los últimos k años (ver proyectar_knn_niveles),
- arbol de regresión (08),
- random_forest, extra_trees, hist_gbm y lightgbm (16 y láminas de GBM),
- svr con kernel RBF (11),
- mlp: red neuronal (17; aquí con MLPRegressor de scikit-learn).

Hiperparámetros: GridSearchCV con validación temporal DENTRO del entrenamiento de cada
corte (los últimos 3 bloques de 12 meses, partidos por mes: las 4 series de un mes quedan
del mismo lado; ver modelos_proyeccion.cv_por_meses). random_state=42 en todo.

Validación: la misma que validacion.py (cortes de octubre de 2017 a 2024, horizontes 0–3,
tendencia larga).
Se compara contra el baseline con el corte como unidad y se aplica la regla de
validacion.elegir_central: un modelo solo reemplaza al baseline si le gana en promedio en
todos los horizontes, con todos los cortes y con los de 2020 en adelante.

Salidas: reports/e_comparacion_modelos_detalle_<variable>.csv y reports/e_comparacion_modelos_<variable>.csv.
Uso: python src/e_proyecciones/comparar_modelos.py [venta_usd] [litros]  (sin argumentos: las dos; ~1 min)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from modelos_proyeccion import SEMILLA, anual_proyectado, cv_por_meses, proyectar, proyectar_crecimiento
from series import ULTIMO_ANIO_COMPLETO, anual, cargar_series, sufijo, variables_de_argv
from validacion import CORTES, HORIZONTE_MAX, comparar_con_baseline, fecha_corte

RAIZ = Path(__file__).resolve().parents[2]
REP = RAIZ / "reports"
S = SEMILLA


def _busqueda(estimador, rejilla, escalar=True):
    """Pipeline (escalador opcional + estimador) con búsqueda temporal de hiperparámetros."""
    pipe = make_pipeline(StandardScaler(), estimador) if escalar else make_pipeline(estimador)
    paso = pipe.steps[-1][0]
    rejilla = {f"{paso}__{k}": v for k, v in rejilla.items()}

    def fabrica(cv):
        if not rejilla:
            return pipe
        return GridSearchCV(pipe, rejilla, cv=cv, scoring="neg_mean_squared_error")
    return fabrica


ALFAS = np.logspace(-4, 2, 7)
MODELOS = {
    "regresion_lineal": _busqueda(LinearRegression(), {}),
    "ridge": _busqueda(Ridge(), {"alpha": np.logspace(-3, 3, 13)}),
    "lasso": _busqueda(Lasso(max_iter=20000), {"alpha": ALFAS}),
    "elastic_net": _busqueda(ElasticNet(max_iter=20000), {"alpha": ALFAS, "l1_ratio": [0.2, 0.5, 0.8]}),
    "pcr": (lambda f: (lambda cv: GridSearchCV(
        make_pipeline(StandardScaler(), PCA(random_state=S), LinearRegression()),
        {"pca__n_components": [1, 2, 3, 5]}, cv=cv, scoring="neg_mean_squared_error")))(None),
    "knn": _busqueda(KNeighborsRegressor(), {"n_neighbors": [3, 5, 10, 20, 40, 80],
                                             "weights": ["uniform", "distance"]}),
    "arbol": _busqueda(DecisionTreeRegressor(random_state=S),
                       {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [10, 20, 40]}, escalar=False),
    "random_forest": _busqueda(RandomForestRegressor(n_estimators=300, random_state=S, n_jobs=1),
                               {"min_samples_leaf": [5, 10, 20]}, escalar=False),
    "extra_trees": _busqueda(ExtraTreesRegressor(n_estimators=300, random_state=S, n_jobs=1),
                             {"min_samples_leaf": [5, 10, 20]}, escalar=False),
    "hist_gbm": _busqueda(HistGradientBoostingRegressor(random_state=S, max_iter=300),
                          {"learning_rate": [0.02, 0.05], "max_depth": [2, 3],
                           "min_samples_leaf": [10, 20]}, escalar=False),
    "lightgbm": _busqueda(LGBMRegressor(random_state=S, n_estimators=300, verbose=-1, n_jobs=1),
                          {"learning_rate": [0.02, 0.05], "num_leaves": [4, 8],
                           "min_child_samples": [10, 20]}, escalar=False),
    "svr": _busqueda(SVR(kernel="rbf"), {"C": [0.1, 1, 10], "epsilon": [0.01, 0.03],
                                         "gamma": ["scale", 0.01]}),
    "mlp": _busqueda(MLPRegressor(hidden_layer_sizes=(16,), max_iter=3000, early_stopping=False,
                                  random_state=S), {"alpha": [1e-3, 1e-1, 1.0]}),
}


def proyectar_knn_niveles(tabla, corte, hasta):
    """KNN sobre niveles: para cada serie y cada mes del año, los vecinos de un mes futuro son
    ese mismo mes en los años más cercanos en el tiempo, es decir, los últimos k años.
    Predice el promedio de log(litros) de esos k meses. Con k = 1 es el baseline; con k > 1 es
    un baseline suavizado. k se elige con validación temporal dentro del entrenamiento.
    Como KNN no extrapola, la proyección es plana."""
    corte, hasta = pd.Timestamp(corte), pd.Timestamp(hasta)
    hist = tabla[tabla.index <= corte]
    futuros = pd.date_range(corte + pd.offsets.MonthBegin(1), hasta, freq="MS")

    def x(meses):  # tiempo en meses + mes del año muy separado (solo se mezclan meses iguales)
        meses = pd.DatetimeIndex(meses)
        return np.column_stack([(meses.year - 2012) * 12 + meses.month, meses.month * 10_000])

    pred = {}
    for s in hist.columns:
        y = np.log(hist[s].to_numpy())
        gs = GridSearchCV(KNeighborsRegressor(), {"n_neighbors": [1, 2, 3, 4, 5]},
                          cv=cv_por_meses(hist.index), scoring="neg_mean_squared_error")
        gs.fit(x(hist.index), y)
        pred[s] = np.exp(gs.predict(x(futuros)))
    return pd.DataFrame(pred, index=futuros)


def evaluar(nombre, tabla, real, anio_corte):
    warnings.filterwarnings("ignore")
    corte = fecha_corte(anio_corte)
    fin = f"{min(anio_corte + HORIZONTE_MAX, ULTIMO_ANIO_COMPLETO)}-12-01"
    if nombre == "ingenuo":
        pred = proyectar("ingenuo", tabla, corte, fin)
    elif nombre == "knn_niveles":
        pred = proyectar_knn_niveles(tabla, corte, fin)
    else:
        pred = proyectar_crecimiento(MODELOS[nombre], tabla, corte, fin)
    a = anual_proyectado(tabla, pred, corte)
    return [{"serie": s, "modelo": nombre, "escenario": "larga", "anio_corte": anio_corte,
             "horizonte": anio - anio_corte, "anio": anio, "real": real.loc[anio, s],
             "proyectado": a.loc[anio, s], "error_pct": (a.loc[anio, s] / real.loc[anio, s] - 1) * 100}
            for anio in a.index for s in tabla.columns]


def comparar(variable):
    tabla = cargar_series(variable)
    real = anual(tabla)
    nombres = ["ingenuo", "knn_niveles"] + list(MODELOS)
    res = Parallel(n_jobs=-1)(delayed(evaluar)(n, tabla, real, c)
                              for n in nombres for c in CORTES["larga"])
    detalle = pd.DataFrame([f for r in res for f in r])
    detalle.to_csv(REP / f"e_comparacion_modelos_detalle{sufijo(variable)}.csv", index=False)

    detalle["ape"] = detalle["error_pct"].abs()
    mape = detalle.pivot_table(index="modelo", columns="horizonte", values="ape")
    mape_post = detalle[detalle["anio_corte"] >= 2020].pivot_table(index="modelo", columns="horizonte", values="ape")
    comp = comparar_con_baseline(detalle)
    pasa = comp[comp["horizonte"] >= 1].groupby("modelo")["mejora_pts"].min() > 0
    tabla_res = pd.concat([mape.add_prefix("mape_h"), mape_post.add_prefix("mape_desde2020_h")], axis=1)
    h = HORIZONTE_MAX
    tabla_res[f"mejora_h{h}_todos"] = comp[(comp["periodo"] == "todos los cortes") & (comp["horizonte"] == h)].set_index("modelo")["mejora_pts"]
    tabla_res["peor_mejora_desde2020"] = comp[(comp["periodo"] == "cortes de 2020 en adelante")
                                              & (comp["horizonte"] >= 1)].groupby("modelo")["mejora_pts"].min()
    tabla_res["cumple_regla"] = pasa.reindex(tabla_res.index).fillna(False)
    tabla_res = tabla_res.sort_values(f"mape_h{h}")
    tabla_res.reset_index().to_csv(REP / f"e_comparacion_modelos{sufijo(variable)}.csv", index=False)

    print(f"\n===== {variable} =====")
    print("MAPE del total anual (%), todos los cortes 2017–2024:")
    print(mape.loc[tabla_res.index].round(2).to_string())
    print("\nMAPE con cortes de 2020 en adelante:")
    print(mape_post.loc[tabla_res.index].round(2).to_string())
    print(f"\nMejora a {HORIZONTE_MAX} años (todos los cortes), peor mejora desde 2020 y si cumple la regla:")
    print(tabla_res[[f"mejora_h{HORIZONTE_MAX}_todos", "peor_mejora_desde2020", "cumple_regla"]].round(2).to_string())


if __name__ == "__main__":
    for v in variables_de_argv(sys.argv):
        comparar(v)
