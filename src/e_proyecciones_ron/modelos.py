"""Parte 3 (ron). Modelos de proyección: aprendizaje supervisado con variables temporales.

Los modelos 1 a 6 usan solo variables temporales: cada mes se predice con su calendario, sin
rezagos. Los modelos 7 y 8 son los de la parte de Ramsés (src/e_proyecciones), que modelan el
crecimiento interanual con el rezago estacional de las series; se agregaron como candidatos
porque el criterio de la central es el modelo que mejor predice cada serie (decisión de
Miranda, 12 de diciembre), y la regla los eligió: ridge_var en litros y ensamble en dólares.

Todos los modelos reciben el panel mensual de entrenamiento (índice = mes, columnas = series,
en una sola variable: litros o dólares) y la lista de meses a proyectar, y devuelven una
tabla mes × serie con la proyección mensual en la escala original. Los totales anuales se
obtienen sumando meses (validacion.py y proyeccion.py).

Ninguno usa información posterior al último mes de entrenamiento: las variables de los meses
futuros son de calendario (tendencia, mes, días hábiles, festivos), que se conocen de
antemano, y la pandemia vale 0 en el futuro.

Variables temporales (notas 4.8.1 del curso), por mes t:
    tendencia_t, indicadoras de mes (feb–dic), días hábiles_t, festivos_t, pandemia_t
    (+ registro_minis_t, solo en la serie de minis).

Modelos (se comparan todos en la misma validación: No Free Lunch, notas 4.5):
1. baseline: cada mes futuro vale lo mismo que ese mes en los últimos 12 meses observados
   ("repetir el último año", el baseline del plan; notebook 01).
2. lineal: regresión lineal por mínimos cuadrados sobre log(y) (notebook 02). Sin
   regularización; sirve para ver qué aporta Ridge.
3. tendencia_larga: Ridge sobre log(y) con todos los meses desde 2012 (notebooks 04, 05, 09):
   StandardScaler + Ridge en un Pipeline (el escalador se ajusta solo con entrenamiento) y
   alpha elegido con GridSearchCV y TimeSeriesSplit (validación cruzada temporal: barajar
   meses metería el futuro en el entrenamiento, notas 2.10).
4. tendencia_reciente: la misma Ridge con todos los meses desde 2012 más un quiebre de
   tendencia en enero de 2022 (tendencia_post = años desde enero de 2022, 0 antes). Es la
   misma definición que el escenario "reciente" de la parte de Ramsés (t_post en
   src/e_proyecciones/modelos_proyeccion.py): la proyección sigue la pendiente posterior a
   2022, y la estacionalidad y el calendario se estiman con toda la historia. Solo se puede
   validar con cortes desde 2023 (antes casi no hay meses después del quiebre).
5. ventana_reciente: la Ridge de tendencia larga entrenada solo con los últimos 60 meses
   (ventana móvil de 5 años). Era el escenario reciente antes de homologarlo con la parte de
   Ramsés; se conserva como comparación porque, a diferencia del quiebre, se puede validar con
   todos los cortes.
6. ridge_boosting: Ridge de tendencia larga + Gradient Boosting sobre sus residuos (notebook
   16). Los árboles no extrapolan (notebooks 06 y 08): fuera del rango visto repiten la hoja
   extrema, así que no pueden proyectar una tendencia. Por eso la tendencia la pone la Ridge
   y el boosting solo aprende lo que queda en función del calendario (mes, días hábiles,
   festivos, pandemia), por ejemplo interacciones entre el mes y los días hábiles que la
   Ridge, aditiva, no capta. Sus hiperparámetros se eligen con TimeSeriesSplit.

7. ridge_var (de Ramsés): Ridge sobre el crecimiento interanual g_t = log y_t − log y_{t−12}
   de cada serie, con los crecimientos de hace 12 meses de todas las series del sistema, la
   pandemia y el cambio en días hábiles; se proyecta año por año de forma recursiva. Ridge
   deja los rezagos casi en cero, así que en la práctica es "crecer al ritmo interanual
   promedio del entrenamiento" más pandemia y calendario.
8. ensamble (de Ramsés): el promedio mes a mes de baseline y ridge_var ("crecer a la mitad del
   ritmo promedio").
   Los dos usan el código de Ramsés tal cual (modelos_proyeccion.proyectar, escenario larga).
   Sistema: las 12 series sin minis. Los minis se proyectan solos y solo con los meses desde
   su cambio de registro (agosto de 2019); antes de tener 48 meses así (cortes de 2020 a
   2022) no hay proyección de minis con estos modelos.

Todos modelan log(y): la tendencia es un % anual constante, la proyección nunca es negativa y
el error es relativo (notebook 05: log para variables que cambian en proporción).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from series import INICIO_REGISTRO_MINIS, SERIE_MINIS, calendario

SEMILLA = 42
ALPHAS = np.logspace(-3, 3, 13)
VENTANA_RECIENTE = 60  # meses
VARIABLES_BASE = ["tendencia", "dias_habiles", "festivos", "pandemia"]
VARIABLES_BOOSTING = ["mes_del_anio", "dias_habiles", "festivos", "pandemia"]
VARIABLE_QUIEBRE = "tendencia_post"
MALLA_BOOSTING = {"max_depth": [2, 3], "learning_rate": [0.03, 0.1], "max_iter": [100, 300]}
MODELOS = ["baseline", "lineal", "tendencia_larga", "tendencia_reciente", "ventana_reciente",
           "ridge_boosting", "ridge_var", "ensamble"]
MODELOS_RAMSES = ["ridge_var", "ensamble"]
MESES_MINIMOS_MINIS = 48  # 24 se pierden al calcular g_t y g_{t-12}; quedan 24 para ajustar
CARPETA_RAMSES = Path(__file__).resolve().parents[1] / "e_proyecciones"


def _cargar_modelos_ramses():
    """Carga src/e_proyecciones/modelos_proyeccion.py sin cambiarlo. Su `from series import
    pandemia` debe ver SU series.py, no el del ron: se pone el suyo en sys.modules mientras se
    carga y después se restaura."""
    def cargar(nombre, archivo):
        spec = importlib.util.spec_from_file_location(nombre, CARPETA_RAMSES / archivo)
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)
        return modulo

    del_ron = sys.modules.get("series")
    sys.modules["series"] = cargar("series_ramses", "series.py")
    try:
        return cargar("modelos_proyeccion_ramses", "modelos_proyeccion.py")
    finally:
        if del_ron is None:
            del sys.modules["series"]
        else:
            sys.modules["series"] = del_ron


ramses = _cargar_modelos_ramses()


def _indicadoras_mes(cal):
    """Indicadoras de febrero a diciembre (enero es la referencia)."""
    return pd.get_dummies(cal["mes_del_anio"]).reindex(columns=range(2, 13), fill_value=0)


def matriz(cal, serie, quiebre=False):
    """Variables temporales de una serie. Solo los minis llevan registro_minis; con
    quiebre=True se agrega tendencia_post (escenario de tendencia reciente)."""
    columnas = (VARIABLES_BASE + ([VARIABLE_QUIEBRE] if quiebre else [])
                + (["registro_minis"] if serie == SERIE_MINIS else []))
    X = pd.concat([cal[columnas], _indicadoras_mes(cal).add_prefix("mes_")], axis=1)
    return X.astype(float)


def _validacion_temporal():
    return TimeSeriesSplit(n_splits=5)


# --- 1. Baseline ---------------------------------------------------------------------------

def baseline(ent, meses_fut):
    """Cada mes futuro = el mismo mes de los últimos 12 meses observados."""
    ultimos = ent.iloc[-12:]
    por_mes = ultimos.groupby(ultimos.index.month).sum()
    return pd.DataFrame(por_mes.loc[meses_fut.month].to_numpy(), index=meses_fut,
                        columns=ent.columns)


# --- 2. Regresión lineal y 3–4. Ridge --------------------------------------------------------

def ajustar_lineal(X, z):
    return Pipeline([("escalador", StandardScaler()), ("lineal", LinearRegression())]).fit(X, z)


def ajustar_ridge(X, z):
    """Pipeline StandardScaler + Ridge con alpha por validación cruzada temporal."""
    tuberia = Pipeline([("escalador", StandardScaler()), ("ridge", Ridge())])
    busqueda = GridSearchCV(tuberia, {"ridge__alpha": ALPHAS}, cv=_validacion_temporal(),
                            scoring="neg_mean_absolute_error")
    return busqueda.fit(X, z).best_estimator_


def regresion(ent, meses_fut, ajustar, ventana=None, quiebre=False):
    """Una regresión por serie sobre log(y). ventana=None: desde 2012; si no, últimos n meses.
    quiebre=True: agrega la pendiente posterior a enero de 2022."""
    if ventana is not None:
        ent = ent.iloc[-ventana:]
    cal, cal_fut = calendario(ent.index), calendario(meses_fut)
    salida = {}
    for serie in ent.columns:
        modelo = ajustar(matriz(cal, serie, quiebre), np.log(ent[serie]))
        salida[serie] = np.exp(modelo.predict(matriz(cal_fut, serie, quiebre)))
    return pd.DataFrame(salida, index=meses_fut)


def coeficientes_ridge(ent, serie, ventana=None, quiebre=False):
    """Coeficientes en la escala original de las variables (para interpretar la tendencia)."""
    if ventana is not None:
        ent = ent.iloc[-ventana:]
    X = matriz(calendario(ent.index), serie, quiebre)
    modelo = ajustar_ridge(X, np.log(ent[serie]))
    escalador, reg = modelo.named_steps["escalador"], modelo.named_steps["ridge"]
    coef = pd.Series(reg.coef_ / escalador.scale_, index=X.columns)
    coef["alpha"] = reg.alpha
    return coef


# --- 5. Ridge + Gradient Boosting sobre los residuos -----------------------------------------

def ridge_boosting(ent, meses_fut):
    """log(y) = Ridge(calendario con tendencia) + GradientBoosting(calendario sin tendencia)."""
    cal, cal_fut = calendario(ent.index), calendario(meses_fut)
    salida = {}
    for serie in ent.columns:
        X, X_fut = matriz(cal, serie), matriz(cal_fut, serie)
        z = np.log(ent[serie])
        ridge = ajustar_ridge(X, z)
        residuo = z - ridge.predict(X)
        busqueda = GridSearchCV(
            HistGradientBoostingRegressor(random_state=SEMILLA, min_samples_leaf=10),
            MALLA_BOOSTING, cv=_validacion_temporal(), scoring="neg_mean_absolute_error",
        ).fit(cal[VARIABLES_BOOSTING], residuo)
        z_fut = ridge.predict(X_fut) + busqueda.best_estimator_.predict(cal_fut[VARIABLES_BOOSTING])
        salida[serie] = np.exp(z_fut)
    return pd.DataFrame(salida, index=meses_fut)


# --- 7–8. Modelos de Ramsés -------------------------------------------------------------------

def modelo_ramses(nombre, ent, meses_fut):
    """ridge_var o ensamble con el código de Ramsés. Sistema: las series sin minis; los minis
    aparte, solo con los meses desde su cambio de registro (NaN si aún no hay suficientes)."""
    corte, hasta = ent.index.max(), meses_fut.max()
    sistema = [s for s in ent.columns if s != SERIE_MINIS]
    salida = ramses.proyectar(nombre, ent[sistema], corte, hasta).reindex(meses_fut)
    if SERIE_MINIS in ent.columns:
        minis = ent[[SERIE_MINIS]][ent.index >= INICIO_REGISTRO_MINIS]
        if len(minis) >= MESES_MINIMOS_MINIS:
            salida[SERIE_MINIS] = ramses.proyectar(nombre, minis, corte, hasta)[SERIE_MINIS]
        else:
            salida[SERIE_MINIS] = np.nan
    return salida[list(ent.columns)]


def proyectar(nombre, ent, meses_fut):
    """Interfaz común: devuelve la tabla mes × serie del modelo pedido."""
    if nombre in MODELOS_RAMSES:
        return modelo_ramses(nombre, ent, meses_fut)
    if nombre == "baseline":
        return baseline(ent, meses_fut)
    if nombre == "lineal":
        return regresion(ent, meses_fut, ajustar_lineal)
    if nombre == "tendencia_larga":
        return regresion(ent, meses_fut, ajustar_ridge)
    if nombre == "tendencia_reciente":
        return regresion(ent, meses_fut, ajustar_ridge, quiebre=True)
    if nombre == "ventana_reciente":
        return regresion(ent, meses_fut, ajustar_ridge, ventana=VENTANA_RECIENTE)
    if nombre == "ridge_boosting":
        return ridge_boosting(ent, meses_fut)
    raise ValueError(nombre)
