"""Parte 3 (ron). Modelos de proyección: aprendizaje automático con variables temporales y VAR.

Todos los modelos reciben el panel mensual de entrenamiento (índice = mes, columnas = series,
en una sola variable: litros o dólares) y la lista de meses a proyectar, y devuelven una
tabla mes × serie con la proyección mensual en la escala original. Los totales anuales se
obtienen sumando meses (validacion.py y proyeccion.py).

Ninguno usa información posterior al último mes de entrenamiento: las variables de los meses
futuros son solo de calendario (tendencia, mes, días hábiles), que se conocen de antemano, y
la pandemia vale 0 en el futuro.

1. baseline ("repetir el último año"): cada mes futuro vale lo mismo que ese mes en los
   últimos 12 meses observados. Es el baseline del plan.

2. ridge (regresión Ridge con variables temporales; notebooks 02, 04, 05 y 09 del curso):
   log(litros_t) = b0 + b1·tendencia_t + Σ_m c_m·[mes_t = m] + d·días_hábiles_t
                   + e·pandemia_t (+ f·registro_minis_t, solo en minis) + error.
   - Una regresión por serie, en logaritmo: la tendencia es un % de cambio anual constante y
     la proyección nunca es negativa.
   - Las variables se estandarizan dentro de un Pipeline (StandardScaler + Ridge), así que la
     media y la desviación salen solo del entrenamiento.
   - alpha se elige con GridSearchCV y TimeSeriesSplit(5): cada pliegue valida con meses
     posteriores a los de su entrenamiento (barajar meses filtraría el futuro).
   - Dos escenarios con el mismo modelo, que solo cambian la ventana de entrenamiento:
     * tendencia_larga: todos los meses desde enero de 2012 (ventana creciente);
     * tendencia_reciente: solo los últimos 60 meses (ventana móvil de 5 años). En la
       proyección final son nov 2021 – oct 2026, la tendencia de después de la pandemia.

3. var (vector autorregresivo, uno por grupo de series):
   y_t = c + δ·t + A_1·y_{t-1} + … + A_p·y_{t-p} + B·x_t + u_t
   - y_t es el vector de log(litros) de todas las series del grupo en el mes t: las cuatro
     líneas, los cinco formatos o las tres marcas. Cada serie depende de sus propios meses
     anteriores y de los de las demás series de su grupo (por ejemplo, si el blanco que se
     pierde se va al especiado o al saborizado).
   - c + δ·t es la constante y la tendencia lineal (trend="ct").
   - x_t son variables exógenas de calendario: indicadoras de mes (11), días hábiles,
     pandemia y, en el grupo de formatos, registro_minis.
   - p (el número de rezagos) se elige entre 1 y MAX_REZAGOS por AIC, solo con entrenamiento.
   - Se ajusta por mínimos cuadrados, ecuación por ecuación (statsmodels VAR).
   - Proyección recursiva: el mes t+1 usa lo proyectado para t, y así hasta 2030. A plazos
     largos la parte autorregresiva se apaga y queda la tendencia más la estacionalidad.
   - El total del ron en el VAR es la suma de las cuatro líneas proyectadas.
   - Los minis no entran al VAR de formatos: su cambio de registro en agosto de 2019 vuelve
     inestable al sistema (las proyecciones explotan). El VAR de formatos usa los otros cuatro
     y la serie de minis queda solo con los modelos Ridge y el baseline.
   - Si el VAR elegido no es estable (alguna raíz fuera del círculo unitario), se bajan los
     rezagos hasta que lo sea; si ni con 1 rezago lo es, se avisa con un error.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR

from series import GRUPOS, SERIE_MINIS, calendario

ALPHAS = np.logspace(-3, 3, 13)
VENTANA_RECIENTE = 60  # meses
MAX_REZAGOS = 3
VARIABLES_BASE = ["tendencia", "dias_habiles", "pandemia"]
MODELOS = ["baseline", "tendencia_larga", "tendencia_reciente", "var"]


def _indicadoras_mes(cal):
    """Indicadoras de febrero a diciembre (enero es la referencia)."""
    return pd.get_dummies(cal["mes_del_anio"]).reindex(columns=range(2, 13), fill_value=0)


def matriz(cal, serie):
    """Variables temporales de una serie. Solo los minis llevan registro_minis."""
    columnas = VARIABLES_BASE + (["registro_minis"] if serie == SERIE_MINIS else [])
    X = pd.concat([cal[columnas], _indicadoras_mes(cal).add_prefix("mes_")], axis=1)
    return X.astype(float)


# --- 1. Baseline ---------------------------------------------------------------------------

def baseline(ent, meses_fut):
    """Cada mes futuro = el mismo mes de los últimos 12 meses observados."""
    ultimos = ent.iloc[-12:]
    por_mes = ultimos.groupby(ultimos.index.month).sum()
    return pd.DataFrame(por_mes.loc[meses_fut.month].to_numpy(), index=meses_fut,
                        columns=ent.columns)


# --- 2. Ridge con variables temporales ------------------------------------------------------

def ajustar_ridge(X, z):
    """Pipeline StandardScaler + Ridge con alpha por validación cruzada temporal."""
    tuberia = Pipeline([("escalador", StandardScaler()), ("ridge", Ridge())])
    busqueda = GridSearchCV(tuberia, {"ridge__alpha": ALPHAS}, cv=TimeSeriesSplit(n_splits=5),
                            scoring="neg_mean_absolute_error")
    return busqueda.fit(X, z).best_estimator_


def ridge(ent, meses_fut, ventana=None):
    """Una Ridge por serie sobre log(y). ventana=None: desde 2012; si no, últimos n meses."""
    if ventana is not None:
        ent = ent.iloc[-ventana:]
    cal, cal_fut = calendario(ent.index), calendario(meses_fut)
    salida = {}
    for serie in ent.columns:
        modelo = ajustar_ridge(matriz(cal, serie), np.log(ent[serie]))
        salida[serie] = np.exp(modelo.predict(matriz(cal_fut, serie)))
    return pd.DataFrame(salida, index=meses_fut)


def coeficientes_ridge(ent, serie, ventana=None):
    """Coeficientes en la escala original de las variables (para interpretar la tendencia)."""
    if ventana is not None:
        ent = ent.iloc[-ventana:]
    X = matriz(calendario(ent.index), serie)
    modelo = ajustar_ridge(X, np.log(ent[serie]))
    escalador, reg = modelo.named_steps["escalador"], modelo.named_steps["ridge"]
    coef = pd.Series(reg.coef_ / escalador.scale_, index=X.columns)
    coef["alpha"] = reg.alpha
    return coef


# --- 3. VAR --------------------------------------------------------------------------------

SERIES_VAR = {"linea": GRUPOS["linea"], "marca": GRUPOS["marca"],
              "formato": [s for s in GRUPOS["formato"] if s != SERIE_MINIS]}


def _exogenas_var(cal, grupo):
    columnas = ["dias_habiles", "pandemia"]
    return pd.concat([cal[columnas], _indicadoras_mes(cal).add_prefix("mes_")], axis=1).astype(float)


def ajustar_var(ent, grupo):
    """VAR de un grupo sobre log(y), con rezagos elegidos por AIC (1 a MAX_REZAGOS)."""
    z = np.log(ent[SERIES_VAR[grupo]])
    exog = _exogenas_var(calendario(ent.index), grupo)
    # Una exógena constante en la ventana (p. ej. pandemia = 0) se quita: haría singular la matriz.
    exog = exog.loc[:, exog.std() > 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo = VAR(z, exog=exog)
        orden = max(int(modelo.select_order(maxlags=MAX_REZAGOS, trend="ct").aic), 1)
        res = modelo.fit(orden, trend="ct")
        while not res.is_stable() and orden > 1:
            orden -= 1
            res = modelo.fit(orden, trend="ct")
    if not res.is_stable():
        raise RuntimeError(f"El VAR de {grupo} no es estable ni con 1 rezago")
    return res, list(exog.columns)


def var(ent, meses_fut):
    """VAR por grupo (líneas, formatos, marcas). El ron total = suma de las líneas."""
    cal_fut = calendario(meses_fut)
    salida = {}
    for grupo in ["linea", "formato", "marca"]:
        res, columnas = ajustar_var(ent, grupo)
        exog_fut = _exogenas_var(cal_fut, grupo)[columnas].to_numpy()
        z_prev = res.endog[-res.k_ar:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            z_fut = res.forecast(z_prev, steps=len(meses_fut), exog_future=exog_fut)
        for i, serie in enumerate(SERIES_VAR[grupo]):
            salida[serie] = np.exp(z_fut[:, i])
    salida["Ron"] = sum(salida[s] for s in GRUPOS["linea"])
    salida[SERIE_MINIS] = np.full(len(meses_fut), np.nan)  # fuera del VAR (ver arriba)
    return pd.DataFrame(salida, index=meses_fut)[list(ent.columns)]


def proyectar(nombre, ent, meses_fut):
    """Interfaz común: devuelve la tabla mes × serie del modelo pedido."""
    if nombre == "baseline":
        return baseline(ent, meses_fut)
    if nombre == "tendencia_larga":
        return ridge(ent, meses_fut)
    if nombre == "tendencia_reciente":
        return ridge(ent, meses_fut, ventana=VENTANA_RECIENTE)
    if nombre == "var":
        return var(ent, meses_fut)
    raise ValueError(nombre)
