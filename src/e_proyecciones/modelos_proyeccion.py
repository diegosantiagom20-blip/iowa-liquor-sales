"""Parte 3. Modelos de aprendizaje de máquina con variables temporales (sin ARIMA ni ETS).

Todos los modelos reciben la tabla mensual (mes × serie) y un mes de corte, usan SOLO los
datos hasta el corte y devuelven la proyección mensual de las 4 series hasta el mes pedido.
La proyección anual es la suma de los meses (más los meses reales del año del corte).

Modelos
-------
- ingenuo: el baseline. Repite los últimos 12 meses observados, mes a mes. Con corte en
  diciembre (todos los cortes de validación) es "repetir el último año"; con el corte
  final (octubre de 2026) repite noviembre de 2025 a octubre de 2026.
- ridge_tendencia: una regresión Ridge por serie sobre el log de la serie (dólares o litros) con tendencia lineal,
  indicadoras de mes, días hábiles e indicadora de pandemia. Es el modelo de PLAN.md §3.
- ridge_var: idea de un VAR, estimado con Ridge. La variable objetivo es el crecimiento
  interanual g_t = log y_t − log y_{t−12} de cada serie, y las variables son los
  crecimientos de hace 12 meses de LAS CUATRO series (g_{j,t−12}), más la pandemia en t y
  en t−12 y el cambio en días hábiles. Una ecuación por serie con los mismos regresores,
  como un VAR(1) en el rezago estacional. Se proyecta de forma recursiva: el crecimiento
  de un año alimenta al del siguiente. EN LA PRÁCTICA Ridge deja los rezagos casi en
  cero, así que el modelo es "crecer al ritmo promedio del entrenamiento" (el
  intercepto) más pandemia y calendario. Se usa para los escenarios.
- gbm_var: las mismas variables que ridge_var, pero con HistGradientBoostingRegressor y
  un solo modelo para las 4 series (panel, con la serie como variable). Modela
  crecimientos, no niveles, porque los árboles no extrapolan una tendencia.
- ensamble: el promedio mes a mes de ingenuo y ridge_var, es decir, "crecer a la mitad
  del ritmo promedio". Se agregó DESPUÉS de ver la validación (se probaron los 15
  promedios posibles) y aun así solo le gana al baseline con cortes anteriores a 2020.
  Queda en la tabla de validación; no se usa para proyectar.

Escenarios
----------
- larga: la tendencia de todo el periodo (2012 en adelante), con la pandemia aislada por
  su indicadora.
- reciente: se agrega un quiebre en enero de 2022 (después de la pandemia). En
  ridge_tendencia es un segundo tramo de pendiente; en los modelos de crecimiento es una
  indicadora de régimen post-pandemia. Al proyectar, sigue la tendencia del quiebre.

Hiperparámetros: el alfa de Ridge se elige con GridSearchCV y TimeSeriesSplit SOLO con
los meses de entrenamiento. El GBM usa hiperparámetros fijos y conservadores (no se
buscaron con los datos de prueba). random_state=42.
"""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from series import pandemia

MODELOS = ["ingenuo", "ridge_tendencia", "ridge_var", "gbm_var", "ensamble"]
ESCENARIOS = ["larga", "reciente"]
INICIO_QUIEBRE = pd.Timestamp("2022-01-01")
ALFAS = np.logspace(-3, 3, 13)
SEMILLA = 42


# ---------------------------------------------------------------- calendario

def dias_habiles(meses: pd.DatetimeIndex) -> np.ndarray:
    """Lunes a viernes menos festivos federales entre semana (igual que el bloque B)."""
    meses = pd.DatetimeIndex(meses)
    inicio, fin = meses.min(), meses.max() + pd.offsets.MonthEnd(0)
    festivos = USFederalHolidayCalendar().holidays(start=inicio, end=fin)
    dias = pd.date_range(inicio, fin, freq="D")
    habiles = pd.Series((dias.dayofweek < 5) & ~dias.isin(festivos), index=dias)
    por_mes = habiles.groupby(dias.to_period("M")).sum()
    return por_mes.reindex(meses.to_period("M")).to_numpy(dtype=float)


def meses_futuros(corte: pd.Timestamp, hasta: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(corte + pd.offsets.MonthBegin(1), hasta, freq="MS")


# ---------------------------------------------------------------- utilidades

def _ridge(n_filas: int):
    """Pipeline escalador + Ridge con alfa por validación temporal dentro del train."""
    pipe = make_pipeline(StandardScaler(), Ridge())
    cv = TimeSeriesSplit(n_splits=3, test_size=min(12, n_filas // 4))
    return GridSearchCV(pipe, {"ridge__alpha": ALFAS}, cv=cv,
                        scoring="neg_mean_squared_error")


def _gbm():
    return HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20,
        random_state=SEMILLA,
    )


# ---------------------------------------------------------------- ingenuo

def _ingenuo(hist: pd.DataFrame, futuros: pd.DatetimeIndex) -> pd.DataFrame:
    """Repite los últimos 12 meses observados (con corte en diciembre: el último año)."""
    base = hist.iloc[-12:].copy()
    base.index = base.index.month
    pred = base.loc[futuros.month].to_numpy()
    return pd.DataFrame(pred, index=futuros, columns=hist.columns)


# ---------------------------------------------------------------- ridge_tendencia

def _x_tendencia(meses: pd.DatetimeIndex, escenario: str) -> pd.DataFrame:
    meses = pd.DatetimeIndex(meses)
    t = (meses.year - 2012) * 12 + meses.month - 1
    x = pd.DataFrame({"t": t, "pandemia": pandemia(meses),
                      "dias_habiles": dias_habiles(meses)}, index=meses)
    for m in range(2, 13):  # enero es la referencia
        x[f"mes_{m}"] = (meses.month == m).astype(int)
    if escenario == "reciente":
        t0 = (INICIO_QUIEBRE.year - 2012) * 12
        x["t_post"] = np.maximum(0, t - t0)
    return x


def _ridge_tendencia(hist, futuros, escenario):
    x_ent, x_fut = _x_tendencia(hist.index, escenario), _x_tendencia(futuros, escenario)
    pred = {}
    for serie in hist.columns:
        modelo = _ridge(len(hist)).fit(x_ent, np.log(hist[serie]))
        pred[serie] = np.exp(modelo.predict(x_fut))
    return pd.DataFrame(pred, index=futuros)


# ---------------------------------------------------------------- modelos de crecimiento (VAR)

def _x_crecimiento(log_y: pd.DataFrame, meses: pd.DatetimeIndex, escenario: str) -> pd.DataFrame:
    """Variables para el crecimiento interanual de los meses dados.

    log_y debe cubrir meses − 24 para poder calcular g_{t−12}. Solo usa valores de hasta
    t−12, así que con un corte en T sirve para proyectar hasta T+12 sin valores futuros.
    """
    meses = pd.DatetimeIndex(meses)
    x = pd.DataFrame(index=meses)
    for serie in log_y.columns:
        g = log_y[serie] - log_y[serie].shift(12)
        x[f"g12_{serie}"] = g.shift(12).reindex(meses).to_numpy()
    previos = meses - pd.DateOffset(years=1)
    # La pandemia es un cambio de nivel temporal: sube el crecimiento al entrar (+1) y
    # lo baja en la misma medida al salir (−1). Así el modelo sabe que el brinco se revierte.
    x["cambio_pandemia"] = pandemia(meses) - pandemia(previos)
    x["cambio_dias"] = np.log(dias_habiles(meses) / dias_habiles(previos))
    if escenario == "reciente":
        x["post"] = (meses >= INICIO_QUIEBRE).astype(int)
    return x


def _panel(x: pd.DataFrame, series) -> pd.DataFrame:
    """Apila las 4 series en un panel, con la serie como indicadoras, ordenado por mes."""
    partes = [x.assign(**{f"es_{o}": int(o == s) for o in series}, _serie=s) for s in series]
    return pd.concat(partes).sort_index(kind="stable")


def cv_por_meses(meses: pd.DatetimeIndex, n_bloques: int = 3, tamano: int = 12):
    """Validación temporal para el panel: los últimos n_bloques de 12 meses, ventana creciente.

    Divide por MES (no por fila), así que las 4 series de un mismo mes caen siempre del
    mismo lado: no hay fuga entre series del mismo mes.
    """
    unicos = pd.DatetimeIndex(meses).unique().sort_values()
    tamano = min(tamano, len(unicos) // (n_bloques + 1))
    pliegues = []
    for b in range(n_bloques, 0, -1):
        corte = unicos[-b * tamano]
        fin = unicos[-(b - 1) * tamano] if b > 1 else None
        ent = np.where(meses < corte)[0]
        pru = np.where((meses >= corte) & ((meses < fin) if fin is not None else True))[0]
        pliegues.append((ent, pru))
    return pliegues


def _crecimiento(hist, futuros, escenario, tipo, fabrica=None):
    """Ajusta con los meses de entrenamiento y proyecta año por año, de forma recursiva.

    tipo "ridge": una ecuación por serie (la idea del VAR). tipo "panel": un solo modelo
    para las 4 series; `fabrica(cv)` devuelve el estimador de scikit-learn (o un
    GridSearchCV que usa el cv temporal que recibe).
    """
    log_y = np.log(hist)
    meses_ent = hist.index[24:]  # se pierden 2 años: g_t y su rezago g_{t−12}
    x_ent = _x_crecimiento(log_y, meses_ent, escenario)
    g_ent = (log_y - log_y.shift(12)).loc[meses_ent]

    if tipo == "ridge":
        modelos = {s: _ridge(len(meses_ent)).fit(x_ent, g_ent[s]) for s in hist.columns}
    else:  # panel: un solo modelo para las 4 series
        panel = _panel(x_ent, hist.columns)
        y_panel = np.array([g_ent.loc[m, s] for m, s in zip(panel.index, panel["_serie"])])
        modelo_panel = fabrica(cv_por_meses(panel.index)).fit(panel.drop(columns="_serie"), y_panel)

    # Recursión en bloques de 12 meses: cada bloque solo necesita g de 12 meses antes,
    # que es real (si es anterior al corte) o ya proyectado.
    log_ext = log_y.copy()
    for inicio in range(0, len(futuros), 12):
        bloque = futuros[inicio:inicio + 12]
        x_fut = _x_crecimiento(log_ext.reindex(log_ext.index.union(bloque)), bloque, escenario)
        for s in hist.columns:
            if tipo == "ridge":
                g = modelos[s].predict(x_fut)
            else:
                x_s = x_fut.assign(**{f"es_{o}": int(o == s) for o in hist.columns})
                g = modelo_panel.predict(x_s)
            previo = log_ext[s].reindex(bloque - pd.DateOffset(years=1)).to_numpy()
            nuevo = pd.Series(previo + g, index=bloque)
            log_ext = log_ext.reindex(log_ext.index.union(bloque))
            log_ext.loc[bloque, s] = nuevo
    return np.exp(log_ext.loc[futuros])


def proyectar_crecimiento(fabrica, tabla: pd.DataFrame, corte, hasta, escenario: str = "larga") -> pd.DataFrame:
    """Como proyectar(), pero con cualquier estimador en el panel de crecimientos."""
    corte, hasta = pd.Timestamp(corte), pd.Timestamp(hasta)
    hist = tabla[tabla.index <= corte]
    return _crecimiento(hist, meses_futuros(corte, hasta), escenario, "panel", fabrica)


# ---------------------------------------------------------------- interfaz

def proyectar(modelo: str, tabla: pd.DataFrame, corte, hasta, escenario: str = "larga") -> pd.DataFrame:
    """Proyección mensual de las series de `tabla` de corte+1 a `hasta`.

    Solo se usan las filas de `tabla` con mes <= corte: lo posterior se descarta aquí
    mismo para que no haya fuga de información.
    """
    corte, hasta = pd.Timestamp(corte), pd.Timestamp(hasta)
    hist = tabla[tabla.index <= corte]
    futuros = meses_futuros(corte, hasta)
    if modelo == "ingenuo":
        return _ingenuo(hist, futuros)
    if modelo == "ridge_tendencia":
        return _ridge_tendencia(hist, futuros, escenario)
    if modelo == "ridge_var":
        return _crecimiento(hist, futuros, escenario, "ridge")
    if modelo == "gbm_var":
        return _crecimiento(hist, futuros, escenario, "panel", lambda cv: _gbm())
    if modelo == "ensamble":
        return (_ingenuo(hist, futuros) + _crecimiento(hist, futuros, escenario, "ridge")) / 2
    raise ValueError(f"Modelo desconocido: {modelo}")


def anual_proyectado(tabla: pd.DataFrame, pred: pd.DataFrame, corte) -> pd.DataFrame:
    """Totales anuales: meses reales hasta el corte + meses proyectados después."""
    corte = pd.Timestamp(corte)
    real = tabla[(tabla.index <= corte) & (tabla.index.year >= pred.index.min().year)]
    junto = pd.concat([real, pred])
    return junto.groupby(junto.index.year).sum()


def coeficientes_ridge_var(tabla: pd.DataFrame, corte, escenario="larga") -> pd.DataFrame:
    """Coeficientes del ridge_var (en unidades estandarizadas) para leer la idea del VAR."""
    hist = tabla[tabla.index <= pd.Timestamp(corte)]
    log_y = np.log(hist)
    meses_ent = hist.index[24:]
    x_ent = _x_crecimiento(log_y, meses_ent, escenario)
    g_ent = (log_y - log_y.shift(12)).loc[meses_ent]
    filas = {}
    for s in hist.columns:
        gs = _ridge(len(meses_ent)).fit(x_ent, g_ent[s])
        ridge = gs.best_estimator_.named_steps["ridge"]
        filas[s] = pd.Series(ridge.coef_, index=x_ent.columns)
        filas[s]["alfa"] = gs.best_params_["ridge__alpha"]
        filas[s]["intercepto"] = ridge.intercept_
    return pd.DataFrame(filas).T
