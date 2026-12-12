"""B4. Pronóstico final de noviembre de 2026 a diciembre de 2027.

1. Lee reports/b_validacion_resumen.csv (de validacion.py) y elige, por variable, la
   combinación modelo-escala con menor MASE promedio en 2023–2025.
2. Comprueba que el elegido le gane al ingenuo estacional en MASE en cada año de prueba.
3. Reentrena con toda la serie (ene 2012 – oct 2026) y pronostica 14 meses.
4. Escribe:
   - data/pronostico_2027.parquet: mes, variable, modelo, esperado, li_80, ls_80, li_95, ls_95
     (contrato de HANDOFF B4; "esperado" es el pronóstico puntual del modelo);
   - reports/b_pronostico_anual.csv: totales de 2025, 2026 y 2027 con intervalos, y el
     cambio % de 2027 contra 2025 (la cifra del titular).

Los intervalos del total anual salen de sumar trayectorias simuladas, no intervalos mensuales.
Uso: python src/b_pronostico/pronostico.py  (antes: python src/b_pronostico/validacion.py)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from modelos import pronosticar
from serie import VARIABLES, calendario, cargar_serie

RAIZ = Path(__file__).resolve().parents[2]
RUTA_RESUMEN = RAIZ / "reports" / "b_validacion_resumen.csv"
RUTA_DETALLE = RAIZ / "reports" / "b_validacion_detalle.csv"
RUTA_SALIDA = RAIZ / "data" / "pronostico_2027.parquet"
RUTA_ANUAL = RAIZ / "reports" / "b_pronostico_anual.csv"
FIN_PRONOSTICO = "2027-12-01"


def elegir_modelos():
    resumen = pd.read_csv(RUTA_RESUMEN)
    detalle = pd.read_csv(RUTA_DETALLE)
    elegidos = {}
    for variable in VARIABLES:
        mejor = resumen[resumen["variable"] == variable].sort_values("mase").iloc[0]
        anual = detalle[(detalle["variable"] == variable) & (detalle["escala"] == mejor["escala"])]
        mase = anual.pivot(index="anio_prueba", columns="modelo", values="mase")
        gana = (mase[mejor["modelo"]] < mase["ingenuo"]).all()
        elegidos[variable] = (mejor["modelo"], mejor["escala"], bool(gana), mase)
    return elegidos


def intervalo(valores, nivel):
    cola = (1 - nivel) / 2
    return np.quantile(valores, [cola, 1 - cola], axis=0)


def pronosticar_variable(serie, variable, modelo, escala):
    meses_fut = pd.date_range(
        serie.index.max() + pd.offsets.MonthBegin(1), FIN_PRONOSTICO, freq="MS"
    )
    cal_fut = calendario(meses_fut)
    punto, sims, detalle = pronosticar(modelo, serie[variable], serie, cal_fut, escala)
    li80, ls80 = intervalo(sims, 0.80)
    li95, ls95 = intervalo(sims, 0.95)
    tabla = pd.DataFrame(
        {
            "mes": meses_fut,
            "variable": variable,
            "modelo": f"{modelo}_{escala}",
            "esperado": punto,
            "li_80": li80,
            "ls_80": ls80,
            "li_95": li95,
            "ls_95": ls95,
        }
    )
    return tabla, sims, meses_fut, detalle


def totales_anuales(serie, variable, sims, meses_fut):
    """Totales de 2025 (real), 2026 (real ene–oct + pronóstico) y 2027, con intervalos."""
    real_2025 = serie.loc[serie.index.year == 2025, variable].sum()
    real_2026 = serie.loc[serie.index.year == 2026, variable].sum()
    en_2026 = meses_fut.year == 2026
    total_2026 = real_2026 + sims[:, en_2026].sum(axis=1)
    total_2027 = sims[:, meses_fut.year == 2027].sum(axis=1)
    filas = [{"variable": variable, "anio": 2025, "mediana": real_2025, "li_80": real_2025,
              "ls_80": real_2025, "li_95": real_2025, "ls_95": real_2025}]
    for anio, total in [(2026, total_2026), (2027, total_2027)]:
        li80, ls80 = intervalo(total, 0.80)
        li95, ls95 = intervalo(total, 0.95)
        filas.append({"variable": variable, "anio": anio, "mediana": np.median(total),
                      "li_80": li80, "ls_80": ls80, "li_95": li95, "ls_95": ls95})
    cambio = (total_2027 / real_2025 - 1) * 100
    li80, ls80 = intervalo(cambio, 0.80)
    li95, ls95 = intervalo(cambio, 0.95)
    filas.append({"variable": variable, "anio": "cambio_2027_vs_2025_pct",
                  "mediana": np.median(cambio), "li_80": li80, "ls_80": ls80,
                  "li_95": li95, "ls_95": ls95})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    serie = cargar_serie()
    elegidos = elegir_modelos()
    tablas, anuales = [], []
    for variable, (modelo, escala, gana, mase) in elegidos.items():
        print(f"\n{variable}: modelo elegido {modelo} en {escala}. MASE por año de prueba:")
        print(mase.round(3).to_string())
        print(f"¿Le gana al ingenuo en los 3 años? {'sí' if gana else 'NO'}")
        tabla, sims, meses_fut, detalle = pronosticar_variable(serie, variable, modelo, escala)
        if detalle:
            print(f"Órdenes SARIMA con toda la serie: {detalle}")
        tablas.append(tabla)
        anuales.append(totales_anuales(serie, variable, sims, meses_fut))
    salida = pd.concat(tablas, ignore_index=True)
    salida.to_parquet(RUTA_SALIDA, index=False)
    anual = pd.concat(anuales, ignore_index=True)
    anual.round(2).to_csv(RUTA_ANUAL, index=False)
    pd.set_option("display.width", 200)
    print(f"\nEscrito {RUTA_SALIDA.relative_to(RAIZ)} ({len(salida)} filas)")
    print(salida.round(0).to_string(index=False))
    print(f"\nTotales anuales ({RUTA_ANUAL.relative_to(RAIZ)}):")
    print(anual.round(1).to_string(index=False))
