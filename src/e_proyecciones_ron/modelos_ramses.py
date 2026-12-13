"""Parte 3 (ron). Prueba los modelos de Ramsés (ensamble y ridge_var) con las series del ron.

Pregunta: ¿alguno de los modelos de la parte de Ramsés predice el ron mejor que la central
actual? Cada parte usa el modelo que mejor predice sus series, así que sus modelos se prueban
como candidatos más.

- Se usa el código de Ramsés tal cual (src/e_proyecciones/modelos_proyeccion.py, función
  proyectar), con su escenario "larga", que es el de su central. No se copia ni se cambia.
- Sistema del ridge_var: las 12 series del ron sin minis (en Ramsés son sus 4 series). Cada
  ecuación usa el crecimiento de hace 12 meses de las 12. Los minis quedan fuera, como en la
  regla de la central: su cambio de registro de agosto de 2019 contaminaría los rezagos.
- ensamble = promedio mes a mes de ingenuo y ridge_var, igual que en Ramsés.
- ingenuo de Ramsés: se corre también para comprobar que es idéntico a nuestro baseline.
- Misma validación que validacion.py: cortes en octubre de 2017 a 2024, totales anuales de
  0 a 3 años adelante, y la misma regla (elegir_central) con todos los modelos del ron.

Salidas (no cambian la salida oficial ni reports/e_ron_validacion_detalle.csv):
- reports/e_ron_modelos_ramses_detalle.csv: una fila por variable, modelo, serie, corte y año;
- reports/e_ron_modelos_ramses.csv: mejora contra el baseline con el corte como unidad, y si
  cada modelo cumple la regla.
Uso: python src/e_proyecciones_ron/modelos_ramses.py  (antes: validacion.py)
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from series import GRUPO_DE, SERIE_MINIS, SERIES, VARIABLES, cargar_panel
from validacion import (HORIZONTES, ORIGENES, ULTIMO_ANIO_REAL, comparar_con_baseline,
                        elegir_central, totales_anuales)

RAIZ = Path(__file__).resolve().parents[2]
CARPETA_RAMSES = RAIZ / "src" / "e_proyecciones"
RUTA_DETALLE = RAIZ / "reports" / "e_ron_validacion_detalle.csv"
MODELOS_RAMSES = ["ingenuo", "ridge_var", "ensamble"]
SISTEMA = [s for s in SERIES if s != SERIE_MINIS]


def _cargar_modelos_ramses():
    """Carga modelos_proyeccion.py de Ramsés. Su `from series import pandemia` debe ver SU
    series.py, no el del ron: se pone el suyo en sys.modules mientras se carga."""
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
        sys.modules["series"] = del_ron


ramses = _cargar_modelos_ramses()


def evaluar_origen(panel, variable, origen):
    """Totales anuales de los modelos de Ramsés desde el corte de octubre de `origen`."""
    datos = panel[variable][SISTEMA]
    corte = pd.Timestamp(f"{origen}-10-01")
    hasta = pd.Timestamp(f"{min(origen + max(HORIZONTES), ULTIMO_ANIO_REAL)}-12-01")
    ingenuo = ramses.proyectar("ingenuo", datos, corte, hasta)
    ridge_var = ramses.proyectar("ridge_var", datos, corte, hasta)
    proyecciones = {"ingenuo": ingenuo, "ridge_var": ridge_var,
                    "ensamble": (ingenuo + ridge_var) / 2}  # como su "ensamble"
    real_anual = datos.groupby(datos.index.year).sum()
    filas = []
    for modelo, proyectado in proyecciones.items():
        totales = totales_anuales(datos, proyectado, origen)
        for anio in totales.index:
            h = anio - origen
            if h not in HORIZONTES:
                continue
            for serie in SISTEMA:
                pred, obs = totales.loc[anio, serie], real_anual.loc[anio, serie]
                filas.append({"variable": variable, "modelo": f"{modelo}_ramses", "serie": serie,
                              "grupo": GRUPO_DE[serie], "origen": origen, "anio": anio,
                              "horizonte": h, "real": obs, "proyectado": pred,
                              "error_pct": (pred / obs - 1) * 100,
                              "score": abs(np.log(pred) - np.log(obs))})
    return filas


def cumple_regla(comparacion, variable):
    """Por modelo: la mejora mínima y promedio en los horizontes 1 a 3 (los dos periodos). Como
    en elegir_central, un modelo sin los 3 horizontes en los dos periodos (el quiebre de 2022)
    no puede cumplir."""
    c = comparacion[(comparacion["variable"] == variable) & (comparacion["horizonte"] >= 1)]
    tabla = c.groupby("modelo")["mejora_pts"].agg(mejora_minima="min", mejora_promedio="mean")
    completos = c.groupby("modelo").size() == 2 * max(HORIZONTES)
    tabla["cumple_regla"] = (tabla["mejora_minima"] > 0) & completos.reindex(tabla.index)
    return tabla


if __name__ == "__main__":
    panel = cargar_panel()
    nuevo = pd.DataFrame([f for v in VARIABLES for o in ORIGENES
                          for f in evaluar_origen(panel, v, o)])
    nuestro = pd.read_csv(RUTA_DETALLE)

    # Comprobación: el ingenuo de Ramsés debe ser nuestro baseline.
    llaves = ["variable", "serie", "origen", "anio"]
    par = nuevo[nuevo["modelo"] == "ingenuo_ramses"].merge(
        nuestro[nuestro["modelo"] == "baseline"], on=llaves, suffixes=("", "_nuestro"))
    dif_max = (par["proyectado"] / par["proyectado_nuestro"] - 1).abs().max() * 100
    print(f"Ingenuo de Ramsés contra nuestro baseline: diferencia máxima {dif_max:.4f}% "
          f"({len(par)} filas)")

    todos = pd.concat([nuestro, nuevo[nuevo["modelo"] != "ingenuo_ramses"]], ignore_index=True)
    comparacion = comparar_con_baseline(todos)
    filas = []
    for variable in VARIABLES:
        central_antes = elegir_central(comparar_con_baseline(nuestro), variable)
        central_con_ramses = elegir_central(comparacion, variable)
        print(f"\n===== {variable} =====")
        print(f"Central con los modelos del ron: {central_antes}; "
              f"agregando los de Ramsés: {central_con_ramses}")
        c = comparacion[(comparacion["variable"] == variable) & (comparacion["horizonte"] >= 1)]
        c = c[c["modelo"].isin(["ridge_var_ramses", "ensamble_ramses", central_antes])]
        c = c.assign(txt=c["mejora_pts"].map("{:+.1f}".format) + " ± "
                     + c["mejora_de"].map("{:.1f}".format)
                     + " (gana " + c["cortes_que_gana_pct"].map("{:.0f}".format) + "%)")
        print("Mejora contra el baseline, puntos de MAPE (corte como unidad):")
        print(c.pivot_table(index=["periodo", "horizonte"], columns="modelo", values="txt",
                            aggfunc="first").to_string())
        regla = cumple_regla(comparacion, variable)
        print("Cumplen la regla:", sorted(regla.index[regla["cumple_regla"]]) or "ninguno")
        filas.append(comparacion[comparacion["variable"] == variable].merge(
            regla.reset_index(), on="modelo").assign(central_con_ramses=central_con_ramses))

    salida = pd.concat(filas, ignore_index=True)
    salida = salida[salida["modelo"].isin(["ridge_var_ramses", "ensamble_ramses"])]
    nuevo.round(4).to_csv(RAIZ / "reports" / "e_ron_modelos_ramses_detalle.csv", index=False)
    salida.round(3).to_csv(RAIZ / "reports" / "e_ron_modelos_ramses.csv", index=False)
    print("\nEscrito reports/e_ron_modelos_ramses.csv y reports/e_ron_modelos_ramses_detalle.csv")
