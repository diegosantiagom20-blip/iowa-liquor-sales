"""C2. Modelos de clasificación para las tiendas en riesgo.

Alcance de TAREAS.md: la regresión logística como baseline, y Random Forest y Gradient
Boosting como alternativas. Todos comparten el mismo preprocesamiento dentro de un
Pipeline, así que la imputación, el escalamiento y el one-hot se ajustan solo con las
filas de entrenamiento que recibe `ajustar` (HANDOFF §4.7, notebooks 04 y 05 del curso).

- logistica: LogisticRegression con penalización L2 sobre variables estandarizadas;
- bosque: RandomForestClassifier;
- boosting: HistGradientBoostingClassifier (no se usa LightGBM ni XGBoost, HANDOFF §2).

Hiperparámetros: malla chica, elegida con validación temporal dentro del entrenamiento.
Se ajusta con todos los periodos menos el último y se mide el PR-AUC en ese último; con
el ganador se reajusta sobre todo el entrenamiento. El periodo de prueba no participa.

Desbalance: el objetivo no es raro (31% a 50% de las tiendas según el periodo), y la
probabilidad se multiplica por la venta para estimar dólares en riesgo, así que debe estar
calibrada. Por eso no se usa class_weight="balanced" (infla las probabilidades) ni
sobremuestreo: la decisión se toma con el orden de las tiendas (top 100, top 300).
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from panel import CATEGORICAS, NUMERICAS

# scikit-learn 1.10 avisa que `C` cambiará de nombre; se conserva porque es el parámetro
# que existe en todas las versiones que admite requirements.txt (>= 1.5).
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

SEMILLA = 42
MODELOS = ["logistica", "bosque", "boosting"]
# Montos en dólares y litros: muy asimétricos, entran en logaritmo (notebook 05).
EN_LOG = ["venta_bacardi", "litros_bacardi", "venta_captain", "venta_malibu", "venta_ron"]
MALLAS = {
    "logistica": {"C": [0.01, 0.1, 1.0, 10.0]},
    "bosque": {"min_samples_leaf": [5, 20, 50]},
    "boosting": {"max_leaf_nodes": [4, 15], "max_iter": [100, 300]},
}


def matriz(panel: pd.DataFrame) -> pd.DataFrame:
    """Variables del modelo. Solo transformaciones fijas (log): no estiman nada."""
    X = panel[NUMERICAS + CATEGORICAS].copy()
    X[EN_LOG] = np.log1p(X[EN_LOG])
    return X


def _preprocesador() -> ColumnTransformer:
    numericas = Pipeline([
        # cambio_1, cambio_2 y cambio_ron_1 quedan vacíos si la tienda no compró antes:
        # se imputa la mediana del entrenamiento y se agrega una indicadora de "sin historia".
        ("imputador", SimpleImputer(strategy="median", add_indicator=True)),
        ("escalador", StandardScaler()),
    ])
    categoricas = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                sparse_output=False)
    return ColumnTransformer([("num", numericas, NUMERICAS), ("cat", categoricas, CATEGORICAS)])


def crear(nombre: str, **parametros) -> Pipeline:
    if nombre == "logistica":
        clasificador = LogisticRegression(max_iter=5000, random_state=SEMILLA, **parametros)
    elif nombre == "bosque":
        clasificador = RandomForestClassifier(n_estimators=300, n_jobs=-1,
                                              random_state=SEMILLA, **parametros)
    elif nombre == "boosting":
        clasificador = HistGradientBoostingClassifier(
            learning_rate=0.05, min_samples_leaf=50, early_stopping=False,
            random_state=SEMILLA, **parametros)
    else:
        raise ValueError(f"Modelo desconocido: {nombre}")
    return Pipeline([("preprocesador", _preprocesador()), ("clasificador", clasificador)])


def _combinaciones(malla: dict) -> list[dict]:
    return [dict(zip(malla, valores)) for valores in itertools.product(*malla.values())]


def elegir_parametros(nombre: str, entrenamiento: pd.DataFrame) -> dict:
    """Validación temporal interna: el último periodo del entrenamiento hace de validación."""
    ultimo = entrenamiento["periodo"].max()
    ajuste = entrenamiento[entrenamiento["periodo"] < ultimo]
    validacion = entrenamiento[entrenamiento["periodo"] == ultimo]
    mejor, mejor_pr = None, -np.inf
    for parametros in _combinaciones(MALLAS[nombre]):
        modelo = crear(nombre, **parametros).fit(matriz(ajuste), ajuste["riesgo"].astype(int))
        prob = modelo.predict_proba(matriz(validacion))[:, 1]
        pr = average_precision_score(validacion["riesgo"].astype(int), prob)
        if pr > mejor_pr:
            mejor, mejor_pr = parametros, pr
    return mejor


def ajustar(nombre: str, entrenamiento: pd.DataFrame, parametros: dict | None = None):
    """Ajusta el modelo con las filas recibidas. Devuelve (modelo, parámetros usados)."""
    if entrenamiento["riesgo"].isna().any():
        raise ValueError("El entrenamiento tiene filas sin objetivo (periodo sin t+1).")
    if parametros is None:
        parametros = elegir_parametros(nombre, entrenamiento)
    modelo = crear(nombre, **parametros)
    modelo.fit(matriz(entrenamiento), entrenamiento["riesgo"].astype(int))
    return modelo, parametros


def probabilidad(modelo, panel: pd.DataFrame) -> np.ndarray:
    return modelo.predict_proba(matriz(panel))[:, 1]
