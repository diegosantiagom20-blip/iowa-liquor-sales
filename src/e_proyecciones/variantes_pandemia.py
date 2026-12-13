"""Parte 3. Prueba de variantes de la indicadora de pandemia (análisis de sensibilidad).

Repite la validación de la tendencia larga (cortes de octubre de 2017 a 2024, horizontes
1–3) cambiando
solo cómo entra la pandemia en los modelos:
- actual: una indicadora de marzo de 2020 a diciembre de 2021 (la que usan los modelos);
- sin_pandemia: sin indicadora;
- anios_completos: enero de 2020 a diciembre de 2021;
- 2020_y_2021_separadas: una indicadora para mar–dic 2020 y otra para 2021;
- con_resaca_2022: la actual más una indicadora para 2022.
En ridge_tendencia la indicadora entra en niveles; en los modelos de crecimiento entra como
cambio (indicadora en t menos indicadora en t−12), igual que en modelos_proyeccion.py.

No cambia los modelos ni las salidas oficiales: sustituye las funciones que arman las
variables dentro de cada proceso y vuelve a cargar el módulo en cada corrida.
Salida: reports/e_variantes_pandemia_<variable>.csv.
Uso: python src/e_proyecciones/variantes_pandemia.py [venta_usd] [litros]  (sin argumentos: las dos;
~45 s cada una).
"""
import importlib
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

import modelos_proyeccion as mp
from series import ULTIMO_ANIO_COMPLETO, anual, cargar_series, sufijo, variables_de_argv
from validacion import CORTES, HORIZONTE_MAX, fecha_corte

RAIZ = Path(__file__).resolve().parents[2]
VARIANTES = {
    "actual": [("2020-03-01", "2021-12-01")],
    "sin_pandemia": [],
    "anios_completos": [("2020-01-01", "2021-12-01")],
    "2020_y_2021_separadas": [("2020-03-01", "2020-12-01"), ("2021-01-01", "2021-12-01")],
    "con_resaca_2022": [("2020-03-01", "2021-12-01"), ("2022-01-01", "2022-12-01")],
}
MODELOS = ["ridge_tendencia", "ridge_var", "gbm_var", "ensamble"]


def _indicadora(meses, inicio, fin):
    m = pd.DatetimeIndex(meses)
    return ((m >= inicio) & (m <= fin)).astype(int)


def _instalar(periodos):
    importlib.reload(mp)  # funciones originales, sin sustituciones previas
    x_tendencia, x_crecimiento = mp._x_tendencia, mp._x_crecimiento

    def nueva_tendencia(meses, escenario):
        x = x_tendencia(meses, escenario).drop(columns="pandemia")
        for i, (a, b) in enumerate(periodos):
            x[f"pandemia_{i}"] = _indicadora(x.index, a, b)
        return x

    def nuevo_crecimiento(log_y, meses, escenario):
        x = x_crecimiento(log_y, meses, escenario).drop(columns="cambio_pandemia")
        previos = x.index - pd.DateOffset(years=1)
        for i, (a, b) in enumerate(periodos):
            x[f"cambio_pandemia_{i}"] = _indicadora(x.index, a, b) - _indicadora(previos, a, b)
        return x

    mp._x_tendencia, mp._x_crecimiento = nueva_tendencia, nuevo_crecimiento


def correr(variable, variante, modelo, anio_corte):
    _instalar(VARIANTES[variante])
    tabla = cargar_series(variable)
    real = anual(tabla)
    corte = fecha_corte(anio_corte)
    fin = min(anio_corte + HORIZONTE_MAX, ULTIMO_ANIO_COMPLETO)
    a = mp.anual_proyectado(tabla, mp.proyectar(modelo, tabla, corte, f"{fin}-12-01"), corte)
    return [{"variante": variante, "modelo": modelo, "anio_corte": anio_corte,
             "horizonte": anio - anio_corte, "serie": s,
             "error_pct": (a.loc[anio, s] / real.loc[anio, s] - 1) * 100}
            for anio in a.index for s in tabla.columns]


def comparar_variantes(variable):
    res = Parallel(n_jobs=-1)(delayed(correr)(variable, v, m, c)
                              for v in VARIANTES for m in MODELOS for c in CORTES["larga"])
    d = pd.DataFrame([f for r in res for f in r])
    d.to_csv(RAIZ / "reports" / f"e_variantes_pandemia{sufijo(variable)}.csv", index=False)
    d["ape"] = d["error_pct"].abs()
    print(f"\n===== {variable} =====")
    for titulo, sub in [("Todos los cortes (2017–2024)", d),
                        ("Solo cortes 2020–2024 (ven la pandemia al entrenar)", d[d["anio_corte"] >= 2020])]:
        t = sub[sub["horizonte"].between(1, HORIZONTE_MAX)].pivot_table(
            index=["modelo", "variante"], columns="horizonte", values="ape")
        t["promedio_1_a_3"] = t.mean(axis=1)
        print(f"\nMAPE del total anual (%), {titulo}:")
        print(t.round(2).to_string())


if __name__ == "__main__":
    for v in variables_de_argv(sys.argv):
        comparar_variantes(v)
