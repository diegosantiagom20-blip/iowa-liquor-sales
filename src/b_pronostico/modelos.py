"""B2. Modelos de pronóstico para la serie mensual de Bacardi.

Cada modelo recibe la serie de entrenamiento (en su escala original), el calendario de
entrenamiento y el de los meses a pronosticar, y devuelve:
- punto: pronóstico puntual por mes (en log, exp del pronóstico: es la mediana);
- sims: trayectorias simuladas (n_sim × h) en escala original, para intervalos
  mensuales y para el intervalo del total anual (no se suman intervalos mensuales).

Modelos (alcance de TAREAS.md, más la regresión del curso):
- ingenuo: base ingenuo estacional, el mismo mes del año anterior;
- holt_winters: ETS con tendencia aditiva amortiguada y estacionalidad de 12 meses
  (multiplicativa en niveles, aditiva en log, que es lo mismo en escala original);
- sarima: SARIMAX con órdenes elegidos por AIC solo con entrenamiento, y como variables
  exógenas los días hábiles y la indicadora de pandemia;
- regresion: OLS con tendencia, mes del año, días hábiles, festivos y pandemia
  (regresión lineal del notebook 02 con las variables temporales de las notas 4.8.1);
- ridge_rezagos: Ridge con rezagos y media móvil dentro de un Pipeline con escalamiento,
  alpha elegido con validación cruzada temporal (notebooks 04, 05 y 09 del curso).

Todo se ajusta solo con los datos que recibe: no hay forma de ver el periodo de prueba.
"""
import itertools
import warnings

import numpy as np
from joblib import Parallel, delayed
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEMILLA = 42
N_SIM = 2000
EXOG = ["dias_habiles", "pandemia"]  # exógenas del SARIMA
EXOG_REGRESION = ["dias_habiles", "festivos", "pandemia"]
MODELOS = ["ingenuo", "holt_winters", "sarima", "regresion", "ridge_rezagos"]
ALPHAS = np.logspace(-3, 3, 13)


def _a_escala(y, escala):
    return np.log(y) if escala == "log" else y


def _de_escala(z, escala):
    return np.exp(z) if escala == "log" else z


def _sin_avisos():
    warnings.simplefilter("ignore", ConvergenceWarning)
    warnings.simplefilter("ignore", UserWarning)
    warnings.simplefilter("ignore", RuntimeWarning)


def ingenuo(y, cal, cal_fut, escala, n_sim=N_SIM, semilla=SEMILLA):
    """Mismo mes del año anterior. Intervalo con la desviación de las diferencias de 12 meses."""
    z = _a_escala(y, escala)
    h = len(cal_fut)
    ultimo_anio = z.to_numpy()[-12:]
    punto_z = np.array([ultimo_anio[i % 12] for i in range(h)])
    sigma = (z - z.shift(12)).dropna().std(ddof=1)
    k = np.arange(h) // 12 + 1  # el error crece con los años de distancia
    rng = np.random.default_rng(semilla)
    sims_z = punto_z + rng.normal(0, 1, (n_sim, h)) * sigma * np.sqrt(k)
    return _de_escala(punto_z, escala), _de_escala(sims_z, escala)


def holt_winters(y, cal, cal_fut, escala, n_sim=N_SIM, semilla=SEMILLA):
    """ETS(A, Ad, M) en niveles o ETS(A, Ad, A) en log."""
    _sin_avisos()
    z = _a_escala(y, escala)
    modelo = ETSModel(
        z,
        error="add",
        trend="add",
        damped_trend=True,
        seasonal="add" if escala == "log" else "mul",
        seasonal_periods=12,
    )
    res = modelo.fit(disp=False, maxiter=2000)
    h = len(cal_fut)
    punto_z = np.asarray(res.forecast(h))
    sims_z = np.asarray(res.simulate(h, repetitions=n_sim, anchor="end", random_state=semilla)).T
    return _de_escala(punto_z, escala), _de_escala(sims_z, escala)


def _aic_sarima(z, exog, p, q, P, Q):
    _sin_avisos()
    try:
        res = SARIMAX(z, exog=exog, order=(p, 1, q), seasonal_order=(P, 1, Q, 12)).fit(disp=False)
    except (np.linalg.LinAlgError, ValueError):
        return np.inf, (p, 1, q), (P, 1, Q, 12)
    return res.aic, (p, 1, q), (P, 1, Q, 12)


def elegir_orden_sarima(z, exog):
    """Órdenes por AIC sobre el entrenamiento. d = 1 y D = 1 por la tendencia y la estacionalidad.

    La malla se ajusta en paralelo; el resultado no depende del orden de ejecución.
    """
    malla = itertools.product([0, 1, 2], [0, 1, 2], [0, 1], [0, 1])
    resultados = Parallel(n_jobs=-1)(delayed(_aic_sarima)(z, exog, *o) for o in malla)
    aic, orden, estacional = min(resultados, key=lambda r: r[0])
    return orden, estacional


def sarima(y, cal, cal_fut, escala, n_sim=N_SIM, semilla=SEMILLA, orden=None):
    _sin_avisos()
    z = _a_escala(y, escala)
    exog = cal[EXOG].astype(float)
    exog_fut = cal_fut[EXOG].astype(float)
    if orden is None:
        orden = elegir_orden_sarima(z, exog)
    res = SARIMAX(z, exog=exog, order=orden[0], seasonal_order=orden[1]).fit(disp=False)
    h = len(cal_fut)
    punto_z = np.asarray(res.forecast(h, exog=exog_fut))
    sims_z = np.asarray(
        res.simulate(h, repetitions=n_sim, anchor="end", exog=exog_fut, random_state=semilla)
    ).reshape(h, n_sim).T
    return _de_escala(punto_z, escala), _de_escala(sims_z, escala), orden


def _matriz_regresion(cal, t):
    meses = pd.get_dummies(cal["mes_del_anio"], prefix="m").reindex(
        columns=[f"m_{i}" for i in range(2, 13)], fill_value=0
    )
    X = pd.concat(
        [pd.Series(t, index=cal.index, name="tendencia"), meses, cal[EXOG_REGRESION]], axis=1
    ).astype(float)
    return sm.add_constant(X, has_constant="add")


def regresion(y, cal, cal_fut, escala, n_sim=N_SIM, semilla=SEMILLA):
    """OLS: tendencia lineal + mes del año + días hábiles + festivos + pandemia.

    Simulación: parámetros de su distribución normal estimada más ruido del residuo.
    Supone errores independientes (los intervalos pueden quedar angostos: se revisa la
    cobertura en la validación).
    """
    z = _a_escala(y, escala)
    n, h = len(z), len(cal_fut)
    X = _matriz_regresion(cal, np.arange(n))
    X_fut = _matriz_regresion(cal_fut, np.arange(n, n + h))
    res = sm.OLS(z.to_numpy(), X).fit()
    punto_z = X_fut.to_numpy() @ res.params.to_numpy()
    rng = np.random.default_rng(semilla)
    betas = rng.multivariate_normal(res.params.to_numpy(), res.cov_params().to_numpy(), n_sim)
    sigma = np.sqrt(res.scale)
    sims_z = betas @ X_fut.to_numpy().T + rng.normal(0, sigma, (n_sim, h))
    return _de_escala(punto_z, escala), _de_escala(sims_z, escala)


# --- Ridge con rezagos (lo visto en clase aplicado a la serie) ---------------------------
# Notas 4.8.1: el tiempo se vuelve variables (tendencia, mes, festivos) y la historia
# entra como rezagos y medias móviles. Notebook 04: Ridge contrae los coeficientes y
# ayuda con la colinealidad (los rezagos se parecen entre sí); requiere escalar, y el
# escalador va dentro del Pipeline para que se ajuste solo con entrenamiento (notebook 05).
# Notebook 09: alpha se elige con validación cruzada, aquí TimeSeriesSplit porque barajar
# meses metería el futuro en el entrenamiento (fuga de información, notas 2.10).

def _variables_calendario(cal, t0):
    """Tendencia, mes del año (one-hot, enero como referencia), días hábiles, festivos y pandemia."""
    meses = pd.get_dummies(cal["mes_del_anio"]).reindex(columns=range(2, 13), fill_value=0)
    tendencia = np.arange(t0, t0 + len(cal))[:, None]
    return np.hstack([tendencia, meses.to_numpy(), cal[EXOG_REGRESION].to_numpy()]).astype(float)


def _rezagos(Z, t):
    """Para cada trayectoria (fila de Z): el mes anterior, el mismo mes de hace un año y la
    media de los últimos 12 meses. Solo usa columnas < t: nunca información del mes t."""
    return np.column_stack([Z[:, t - 1], Z[:, t - 12], Z[:, t - 12:t].mean(axis=1)])


def ridge_rezagos(y, cal, cal_fut, escala, n_sim=N_SIM, semilla=SEMILLA):
    """Ridge sobre calendario + rezagos. Pronóstico recursivo: cada mes pronosticado se usa
    como rezago del siguiente. El ruido de la simulación sale de los errores fuera de
    muestra de la validación temporal, no de los residuos de entrenamiento."""
    z = np.asarray(_a_escala(y, escala), dtype=float)
    n, h = len(z), len(cal_fut)
    calendario_ent = _variables_calendario(cal, 0)
    filas = range(12, n)  # los primeros 12 meses no tienen rezago de un año
    X = np.vstack([np.hstack([calendario_ent[t], _rezagos(z[None, :], t)[0]]) for t in filas])
    objetivo = z[12:]

    tuberia = Pipeline([("escalador", StandardScaler()), ("ridge", Ridge())])
    validacion = TimeSeriesSplit(n_splits=5)
    busqueda = GridSearchCV(tuberia, {"ridge__alpha": ALPHAS}, cv=validacion,
                            scoring="neg_mean_absolute_error").fit(X, objetivo)
    modelo = busqueda.best_estimator_

    # Errores fuera de muestra con el alpha elegido, para el tamaño del ruido.
    errores = []
    for ent, val in validacion.split(X):
        ajuste = Pipeline([("escalador", StandardScaler()),
                           ("ridge", Ridge(alpha=busqueda.best_params_["ridge__alpha"]))])
        ajuste.fit(X[ent], objetivo[ent])
        errores.append(objetivo[val] - ajuste.predict(X[val]))
    sigma = np.concatenate(errores).std(ddof=1)

    calendario_fut = _variables_calendario(cal_fut, n)
    rng = np.random.default_rng(semilla)
    punto = np.concatenate([z, np.zeros(h)])[None, :]
    Z = np.tile(np.concatenate([z, np.zeros(h)]), (n_sim, 1))
    for j in range(h):
        t = n + j
        fila = np.hstack([calendario_fut[j], _rezagos(punto, t)[0]])[None, :]
        punto[0, t] = modelo.predict(fila)[0]
        X_sim = np.hstack([np.repeat(calendario_fut[j][None, :], n_sim, axis=0), _rezagos(Z, t)])
        Z[:, t] = modelo.predict(X_sim) + rng.normal(0, sigma, n_sim)
    return _de_escala(punto[0, n:], escala), _de_escala(Z[:, n:], escala)


def pronosticar(nombre, y, cal, cal_fut, escala, orden_sarima=None):
    """Interfaz común. Devuelve (punto, sims, detalle) con detalle = órdenes del SARIMA o None."""
    if nombre == "sarima":
        return sarima(y, cal, cal_fut, escala, orden=orden_sarima)
    funcion = {"ingenuo": ingenuo, "holt_winters": holt_winters, "regresion": regresion,
               "ridge_rezagos": ridge_rezagos}[nombre]
    punto, sims = funcion(y, cal, cal_fut, escala)
    return punto, sims, None
