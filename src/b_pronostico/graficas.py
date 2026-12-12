"""Gráfica y tablas del bloque B para el reporte -> reports/b_pronostico.html.

Lee la serie real, data/pronostico_2027.parquet y los CSV de validación. No ajusta nada.
Uso: python src/b_pronostico/graficas.py  (después de validacion.py y pronostico.py)
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from serie import cargar_serie

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / "reports" / "b_pronostico.html"
AZUL, NARANJA = "#257de0", "#f47230"
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
NOMBRES = {"venta_usd": ("Venta (dólares)", "$"), "litros": ("Litros", "")}


def figura(serie, pron, variable):
    titulo, prefijo = NOMBRES[variable]
    real = serie.loc[serie.index >= "2019-01-01", variable]
    p = pron[pron["variable"] == variable].sort_values("mes")
    # El pronóstico arranca en el último mes real para que la línea no tenga hueco.
    union = pd.DataFrame({"mes": [real.index[-1]], "esperado": [real.iloc[-1]],
                          "li_80": [real.iloc[-1]], "ls_80": [real.iloc[-1]],
                          "li_95": [real.iloc[-1]], "ls_95": [real.iloc[-1]]})
    p = pd.concat([union, p], ignore_index=True)
    fig = go.Figure()
    for nivel, opacidad in [("95", 0.10), ("80", 0.22)]:
        fig.add_trace(go.Scatter(x=p["mes"], y=p[f"ls_{nivel}"], mode="lines",
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(
            x=p["mes"], y=p[f"li_{nivel}"], mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=f"rgba(244,114,48,{opacidad})",
            name=f"Intervalo {nivel}%", hovertemplate=f"{nivel}%%: %{{y:,.0f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=real.index, y=real, mode="lines", name="Real",
                             line=dict(color=AZUL, width=2),
                             hovertemplate="Real: " + prefijo + "%{y:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=p["mes"], y=p["esperado"], mode="lines", name="Pronóstico",
                             line=dict(color=NARANJA, width=2),
                             hovertemplate="Pronóstico: " + prefijo + "%{y:,.0f}<extra></extra>"))
    fig.update_layout(
        title=dict(text=f"Ron Bacardi en Iowa: {titulo.lower()} mensual, real y pronóstico a 2027",
                   font=dict(color=TEXTO, size=16)),
        template="plotly_white", hovermode="x unified", height=420,
        font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"),
        legend=dict(orientation="h", y=-0.15), margin=dict(l=60, r=20, t=60, b=60),
        yaxis=dict(gridcolor=REJILLA, tickprefix=prefijo, tickformat=",.0f", rangemode="tozero"),
        xaxis=dict(gridcolor=REJILLA),
    )
    return fig


def tabla_html(df):
    return df.to_html(index=False, border=0, classes="tabla", float_format=lambda x: f"{x:,.1f}")


if __name__ == "__main__":
    serie = cargar_serie()
    pron = pd.read_parquet(RAIZ / "data" / "pronostico_2027.parquet")
    resumen = pd.read_csv(RAIZ / "reports" / "b_validacion_resumen.csv")
    anual = pd.read_csv(RAIZ / "reports" / "b_pronostico_anual.csv")
    metricas = resumen[["variable", "escala", "modelo", "mape", "mase", "mase_desv",
                        "error_anual_pct", "cobertura_80", "cobertura_95", "anual_en_80"]].copy()
    metricas["anual_en_80"] = (metricas["anual_en_80"] * 3).round().astype(int).astype(str) + " de 3"
    metricas.columns = ["Variable", "Escala", "Modelo", "MAPE %", "MASE", "Desv. MASE",
                        "Error total anual %", "Cobertura mensual 80 %", "Cobertura mensual 95 %",
                        "Años con total en IC 80"]
    graficas = "".join(
        figura(serie, pron, v).to_html(full_html=False, include_plotlyjs=(i == 0) and "cdn")
        for i, v in enumerate(["venta_usd", "litros"])
    )
    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Bloque B: pronóstico 2027 del ron Bacardi</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.85rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 10px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666}}.nota{{color:#666;font-size:0.9rem}}</style></head><body>
<h1>Bloque B: pronóstico 2027 del ron Bacardi</h1>
<p>Modelo elegido: <b>SARIMA en logaritmos</b> para dólares y litros. Tuvo el menor MASE en la validación de origen móvil (prueba en 2023, 2024 y 2025) y le ganó al ingenuo estacional en los 3 años.</p>
{graficas}
<h2>Totales anuales y cambio de 2027 contra 2025</h2>
<p class="nota">2025 es real. 2026 = enero–octubre real + noviembre–diciembre pronosticados. Intervalos de las trayectorias simuladas.</p>
{tabla_html(anual)}
<h2>Validación 2023–2025 (promedio de los 3 años, ordenado por MASE)</h2>
<p class="nota">MASE &lt; 1: mejor que el ingenuo estacional dentro del entrenamiento. Error total anual positivo: el modelo sobreestimó.</p>
{tabla_html(metricas)}
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
