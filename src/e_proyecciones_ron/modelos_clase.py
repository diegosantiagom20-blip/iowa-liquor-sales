"""Parte 3 (ron). Los demás modelos de regresión del curso, como comparación.

No cambian la proyección oficial (proyeccion.py) ni sus intervalos: sirven para responder
"¿algún modelo del temario le gana a la Ridge o al baseline?". Usan las mismas variables
temporales que modelos.py (tendencia, mes, días hábiles, festivos, pandemia; registro_minis
solo en minis), sobre log(y), y eligen hiperparámetros con GridSearchCV y TimeSeriesSplit(5)
solo con los meses de entrenamiento.

Dos familias:

A. Directos: el modelo recibe todas las variables, incluida la tendencia.
   - polinomial (notebooks 03 y 05): Ridge con tendencia y tendencia²;
   - lasso y elastic_net (notebook 04): como la Ridge, con penalización L1 y L1 + L2;
   - pcr (notebook 13): PCA + regresión lineal;
   - svr (notebook 11): SVR con kernel RBF; tampoco extrapola (lejos de los datos vistos el
     kernel vale 0 y la predicción regresa a la media);
   - knn (notebook 06), arbol (notebook 08), random_forest, extra_trees y gbm (notebook 16): no
     extrapolan; fuera del rango visto de la tendencia repiten el valor de los vecinos o de
     la hoja extrema. Se incluyen para mostrarlo con los datos;
   - mlp (notebook 17): red densa. El curso usa Keras; aquí MLPRegressor de scikit-learn
     (misma arquitectura: capas densas con ReLU y Adam), porque TensorFlow no está en el
     entorno del equipo. Con ReLU extrapola de forma lineal por tramos.

B. Sobre los residuos de la Ridge de tendencia larga (como ridge_boosting de modelos.py):
   la Ridge pone tendencia y estacionalidad y el segundo modelo aprende el residuo solo con
   calendario (mes, días hábiles, festivos, pandemia), sin tendencia, así que no tiene que
   extrapolar: ridge_knn, ridge_arbol, ridge_rf, ridge_mlp.

Son los mismos modelos del temario que compara Ramsés (src/e_proyecciones/comparar_modelos.py),
menos LightGBM, que no está instalado en esta máquina (HistGradientBoosting y GBM cubren el
boosting). Ramsés los corre sobre crecimientos interanuales con rezagos; aquí, por la decisión
de usar solo variables temporales, sobre niveles con calendario y sobre los residuos de la Ridge.

Todos usan random_state=42 donde aplica.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from modelos import (ALPHAS, SEMILLA, VARIABLES_BOOSTING, _validacion_temporal, ajustar_ridge,
                     matriz)
from series import calendario


def _escalado(estimador):
    return Pipeline([("escalador", StandardScaler()), ("m", estimador)])


def _mlp():
    return MLPRegressor(hidden_layer_sizes=(16, 8), activation="relu", solver="adam",
                        learning_rate_init=0.01, max_iter=2000, random_state=SEMILLA)


# Estimador y malla de cada modelo (los nombres de la malla van con el prefijo m__).
DIRECTOS = {
    "polinomial": (lambda: _escalado(Ridge()), {"m__alpha": ALPHAS}),
    "lasso": (lambda: _escalado(Lasso(max_iter=20000)), {"m__alpha": np.logspace(-5, -1, 9)}),
    "elastic_net": (lambda: _escalado(ElasticNet(max_iter=20000)),
                    {"m__alpha": np.logspace(-5, -1, 9), "m__l1_ratio": [0.2, 0.5, 0.8]}),
    "pcr": (lambda: Pipeline([("escalador", StandardScaler()), ("pca", PCA(random_state=SEMILLA)),
                              ("m", LinearRegression())]),
            {"pca__n_components": [2, 4, 8, 12]}),
    "svr": (lambda: _escalado(SVR(kernel="rbf")),
            {"m__C": [0.1, 1, 10], "m__epsilon": [0.01, 0.05], "m__gamma": ["scale", 0.1]}),
    "knn": (lambda: _escalado(KNeighborsRegressor()), {"m__n_neighbors": [3, 5, 10, 20]}),
    "arbol": (lambda: _escalado(DecisionTreeRegressor(random_state=SEMILLA)),
              {"m__max_depth": [3, 5, 8], "m__min_samples_leaf": [3, 10]}),
    "random_forest": (lambda: _escalado(RandomForestRegressor(
        n_estimators=150, min_samples_leaf=3, random_state=SEMILLA, n_jobs=1)), None),
    "extra_trees": (lambda: _escalado(ExtraTreesRegressor(
        n_estimators=150, min_samples_leaf=3, random_state=SEMILLA, n_jobs=1)), None),
    "gbm": (lambda: _escalado(GradientBoostingRegressor(random_state=SEMILLA)),
            {"m__max_depth": [2, 3], "m__learning_rate": [0.05, 0.1], "m__n_estimators": [200]}),
    "mlp": (lambda: _escalado(_mlp()), {"m__alpha": [1e-3, 1e-1, 1.0]}),
}
RESIDUALES = {
    "ridge_knn": DIRECTOS["knn"],
    "ridge_arbol": DIRECTOS["arbol"],
    "ridge_rf": DIRECTOS["random_forest"],
    "ridge_mlp": DIRECTOS["mlp"],
}
MODELOS_CLASE = list(DIRECTOS) + list(RESIDUALES)


def _ajustar(construir, malla, X, z):
    if malla is None:
        return construir().fit(X, z)
    return GridSearchCV(construir(), malla, cv=_validacion_temporal(),
                        scoring="neg_mean_absolute_error").fit(X, z).best_estimator_


def _variables(nombre, cal, serie):
    X = matriz(cal, serie)
    if nombre == "polinomial":
        X = X.assign(tendencia_2=X["tendencia"] ** 2)
    return X


def proyectar_clase(nombre, ent, meses_fut):
    """Tabla mes × serie del modelo pedido, en la escala original."""
    cal, cal_fut = calendario(ent.index), calendario(meses_fut)
    salida = {}
    for serie in ent.columns:
        z = np.log(ent[serie])
        if nombre in DIRECTOS:
            construir, malla = DIRECTOS[nombre]
            X, X_fut = _variables(nombre, cal, serie), _variables(nombre, cal_fut, serie)
            z_fut = _ajustar(construir, malla, X, z).predict(X_fut)
        else:
            construir, malla = RESIDUALES[nombre]
            X, X_fut = matriz(cal, serie), matriz(cal_fut, serie)
            ridge = ajustar_ridge(X, z)
            segundo = _ajustar(construir, malla, cal[VARIABLES_BOOSTING], z - ridge.predict(X))
            z_fut = ridge.predict(X_fut) + segundo.predict(cal_fut[VARIABLES_BOOSTING])
        salida[serie] = np.exp(z_fut)
    return pd.DataFrame(salida, index=meses_fut)
