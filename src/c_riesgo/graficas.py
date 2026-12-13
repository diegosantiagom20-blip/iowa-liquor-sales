"""Gráficas y tablas del bloque C para el reporte -> reports/c_riesgo.html.

Lee data/tiendas_riesgo.parquet y los CSV de reports/ que escriben validacion.py y
riesgo.py. No ajusta nada: todos los números del HTML salen de esos archivos.
Uso: python src/c_riesgo/graficas.py  (después de validacion.py y riesgo.py)
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

RAIZ = Path(__file__).resolve().parents[2]
REPORTES = RAIZ / "reports"
SALIDA = REPORTES / "c_riesgo.html"
AZUL, NARANJA = "#257de0", "#f47230"
TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
MODELOS = {"logistica": "Logística (baseline)", "bosque": "Random Forest",
           "boosting": "Gradient Boosting"}
VARIABLES = {
    "venta_bacardi": "Venta de Bacardi", "litros_bacardi": "Litros de Bacardi",
    "cambio_1": "Cambio contra t−1", "cambio_2": "Cambio contra t−2",
    "meses_activos": "Meses con compra", "meses_sin_compra": "Meses sin compra al cierre",
    "pct_ultimo_semestre": "% de la venta en may–oct", "share_bacardi": "Share de Bacardi en el ron",
    "venta_captain": "Venta de Captain Morgan", "venta_malibu": "Venta de Malibu",
    "venta_ron": "Venta total de ron", "cambio_ron_1": "Cambio del ron de la tienda contra t−1",
    "precio_litro_rel": "Precio por litro relativo", "canal": "Canal", "condado": "Condado",
}


def _estilo(fig, titulo, alto=420):
    fig.update_layout(
        title=dict(text=titulo, font=dict(color=TEXTO, size=16)), template="plotly_white",
        height=alto, font=dict(color=TEXTO_2, family="Segoe UI, Helvetica, Arial, sans-serif"),
        legend=dict(orientation="h", y=-0.2), margin=dict(l=60, r=20, t=60, b=60))
    fig.update_xaxes(gridcolor=REJILLA)
    fig.update_yaxes(gridcolor=REJILLA)
    return fig


def figura_importancia(importancia):
    datos = importancia.sort_values("baja_pr_auc")
    fig = go.Figure(go.Bar(
        x=datos["baja_pr_auc"], y=datos["variable"].map(VARIABLES), orientation="h",
        marker_color=AZUL, error_x=dict(type="data", array=datos["desviacion"], color=TEXTO_2),
        hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title_text="Baja del PR-AUC al revolver la variable")
    fig.update_layout(margin=dict(l=260))
    return _estilo(fig, "Figura C1. Importancia por permutación (prueba en el periodo 2025)", 480)


def figura_calibracion(calibracion, modelo):
    datos = calibracion[calibracion["modelo"] == modelo]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Calibración perfecta",
                             line=dict(color=TEXTO_2, dash="dash", width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=datos["prob_media"], y=datos["tasa_observada"], mode="lines+markers",
        name=MODELOS[modelo], line=dict(color=NARANJA, width=2),
        hovertemplate="Predicho %{x:.0%}, observado %{y:.0%}<extra></extra>"))
    fig.update_xaxes(title_text="Probabilidad predicha (promedio del decil)", tickformat=".0%",
                     range=[0, 1])
    fig.update_yaxes(title_text="Tiendas que cayeron (observado)", tickformat=".0%", range=[0, 1])
    return _estilo(fig, "Figura C2. Calibración por deciles, 3 cortes de validación juntos")


def tabla_html(df, decimales=1):
    return df.to_html(index=False, border=0, classes="tabla",
                      float_format=lambda x: f"{x:,.{decimales}f}")


def nombre_coeficiente(variable):
    """Nombre legible de una columna del preprocesador (indicadoras y one-hot incluidas)."""
    if variable.startswith("missingindicator_"):
        return "Sin historia: " + VARIABLES[variable.removeprefix("missingindicator_")]
    if variable.startswith("canal_"):
        return "Canal: " + variable.removeprefix("canal_")
    return VARIABLES.get(variable, variable)


def tabla_metricas(tabla):
    """Qué tan bien ordena y qué tan calibrado está cada modelo."""
    columnas = {"modelo": "Modelo", "prevalencia": "Prevalencia %", "auc": "AUC",
                "pr_auc": "PR-AUC", "precision_top100": "Precisión top 100 %",
                "precision_top300": "Precisión top 300 %", "brier": "Brier",
                "brier_referencia": "Brier de referencia",
                "prob_media": "Probabilidad media %"}
    if "periodo_prueba" in tabla:
        columnas = {"periodo_prueba": "Periodo de prueba", **columnas}
    salida = tabla[list(columnas)].rename(columns=columnas)
    salida["Modelo"] = salida["Modelo"].map(MODELOS)
    return tabla_html(salida, decimales=3)


def tabla_dolares(detalle, modelo):
    """La venta en riesgo contra lo que pasó de verdad, por corte, para el modelo elegido."""
    columnas = {"periodo_prueba": "Periodo de prueba",
                "venta_en_riesgo_pct": "Venta en riesgo %",
                "venta_tiendas_caen_pct": "Venta de las tiendas que cayeron %",
                "perdida_pct": "Dólares perdidos %",
                "razon_perdida": "Dólares perdidos / venta en riesgo",
                "perdida_top100_pct": "Pérdida en el top 100 por venta en riesgo %",
                "perdida_top100_tamano_pct": "Pérdida en las 100 más grandes %",
                "precision_top100_venta_riesgo": "Precisión del top 100 por venta en riesgo %",
                "precision_top100_tamano": "Precisión de las 100 más grandes %"}
    salida = detalle.loc[detalle["modelo"] == modelo, list(columnas)].rename(columns=columnas)
    return tabla_html(salida, decimales=2)


if __name__ == "__main__":
    resumen = pd.read_csv(REPORTES / "c_validacion_resumen.csv")
    detalle = pd.read_csv(REPORTES / "c_validacion_detalle.csv")
    calibracion = pd.read_csv(REPORTES / "c_calibracion.csv")
    importancia = pd.read_csv(REPORTES / "c_importancia.csv")
    coeficientes = pd.read_csv(REPORTES / "c_coeficientes.csv")
    canal = pd.read_csv(REPORTES / "c_riesgo_por_canal.csv")
    top = pd.read_csv(REPORTES / "c_top_tiendas.csv", dtype={"tienda": str})
    perfil = pd.read_csv(REPORTES / "c_perfil_top100.csv")
    lista = pd.read_csv(REPORTES / "c_resumen_lista.csv").set_index("concepto")["valor"]

    resumen = resumen.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    elegido, segundo = resumen.iloc[0], resumen.iloc[1]
    base = resumen[resumen["modelo"] == "logistica"].iloc[0]
    nombre = MODELOS[elegido["modelo"]]

    sin_condado = coeficientes[~coeficientes["variable"].str.startswith("condado_")].copy()
    sin_condado["variable"] = sin_condado["variable"].map(nombre_coeficiente)
    sin_condado.columns = ["Variable", "Coeficiente"]
    canal["prob_media"] *= 100
    canal.columns = ["Canal", "Tiendas", "Probabilidad media %", "Venta actual $",
                     "Venta en riesgo $", "Venta en riesgo %"]
    top["prob_riesgo"] *= 100
    top.columns = ["Tienda", "Nombre", "Probabilidad %", "Venta actual $", "Venta en riesgo $",
                   "Canal", "Condado"]
    perfil["variable"] = perfil["variable"].map(VARIABLES)
    perfil.columns = ["Variable", "Top 100 por probabilidad", "Resto"]
    importancia_tabla = importancia.assign(variable=importancia["variable"].map(VARIABLES))
    importancia_tabla.columns = ["Variable", "Baja del PR-AUC", "Desviación"]

    graficas = (figura_importancia(importancia).to_html(full_html=False, include_plotlyjs="cdn")
                + figura_calibracion(calibracion, elegido["modelo"]).to_html(
                    full_html=False, include_plotlyjs=False))
    html = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>Bloque C: tiendas en riesgo del ron Bacardi</title>
<style>body{{font-family:'Segoe UI',Helvetica,Arial,sans-serif;color:#191919;max-width:1100px;margin:2rem auto;padding:0 1rem;line-height:1.5}}
.tabla{{border-collapse:collapse;font-size:0.85rem;margin:1rem 0}}.tabla th,.tabla td{{padding:4px 10px;border-bottom:1px solid #e6e6e6;text-align:right}}
.tabla th{{color:#666}}.nota{{color:#666;font-size:0.9rem}}</style></head><body>
<h1>Bloque C: tiendas en riesgo del ron Bacardi</h1>
<p><b>Pregunta:</b> de las tiendas que compraron Bacardi entre nov 2025 y oct 2026, ¿cuáles van a comprar más de 20% menos (o nada) en los 12 meses siguientes?</p>
<p><b>Modelo elegido: {nombre}.</b> En la validación temporal (prueba en los periodos 2023, 2024 y 2025) tuvo un PR-AUC promedio de {elegido["pr_auc"]:.3f} y un AUC de {elegido["auc"]:.3f}, contra {base["pr_auc"]:.3f} y {base["auc"]:.3f} de la logística, que es el baseline. Al azar, el PR-AUC sería la prevalencia: {elegido["prevalencia"] / 100:.3f}. Con {MODELOS[segundo["modelo"]]} es prácticamente un empate: la diferencia de PR-AUC es {elegido["pr_auc"] - segundo["pr_auc"]:.3f}, menor que la desviación entre cortes ({elegido["pr_auc_desv"]:.3f}).</p>
<h2>Cómo leer la lista</h2>
<ul>
<li><b>La probabilidad ordena bien.</b> De las 100 tiendas con mayor probabilidad, {elegido["precision_top100"]:.0f}% cayó de verdad (prevalencia: {elegido["prevalencia"]:.0f}%). Pero esas tiendas son chicas y casi todas ya habían dejado de comprar (Tabla C9).</li>
<li><b>La venta en riesgo (probabilidad × venta) no son dólares perdidos.</b> Es la venta de las tiendas que probablemente caen. En la validación sumó {elegido["venta_en_riesgo_pct"]:.0f}% de la venta del periodo y la venta de las tiendas que cayeron fue {elegido["venta_tiendas_caen_pct"]:.0f}%, pero los dólares que de verdad se perdieron en ellas fueron {elegido["perdida_pct"]:.1f}%: una tienda que cae rara vez pierde toda su venta (Tabla C3).</li>
<li><b>Lista final:</b> {lista["tiendas"]:,.0f} tiendas con ${lista["venta_actual"] / 1e6:.2f}M de compra de Bacardi. Venta en riesgo: <b>${lista["venta_en_riesgo"] / 1e6:.2f}M ({lista["venta_en_riesgo_pct"]:.0f}%)</b>. Pérdida esperada: <b>${lista["perdida_esperada_min"] / 1e6:.2f}M a ${lista["perdida_esperada_max"] / 1e6:.2f}M</b>. Es una estimación: la venta en riesgo por la razón "dólares perdidos / venta en riesgo" de los 3 cortes ({lista["razon_perdida_min"]:.2f} a {lista["razon_perdida_max"]:.2f}), con el supuesto de que esa razón se mantiene.</li>
<li><b>El orden por venta en riesgo es casi el orden por tamaño.</b> De las 100 tiendas con más venta en riesgo de la lista final, {lista["top100_coinciden_con_mas_grandes"]:.0f} están entre las 100 más grandes. En la validación, ese top 100 tuvo {elegido["perdida_top100_pct"]:.0f}% de los dólares perdidos, contra {elegido["perdida_top100_tamano_pct"]:.0f}% de las 100 más grandes sin modelo, y solo {elegido["precision_top100_venta_riesgo"]:.0f}% de esas tiendas cayó (menos que la prevalencia, porque las tiendas grandes caen menos). El modelo aporta la probabilidad; para encontrar dólares ayuda poco.</li>
</ul>
<h2>Tabla C1. Validación temporal, promedio de los 3 cortes</h2>
<p class="nota">Entrena con los periodos anteriores al de prueba. Precisión top 100: de las 100 tiendas con mayor probabilidad, las que cayeron. Brier de referencia: el de predecir la prevalencia para todas.</p>
{tabla_metricas(resumen)}
<h2>Tabla C2. Validación por corte</h2>
{tabla_metricas(detalle)}
<h2>Tabla C3. Venta en riesgo contra lo que pasó, por corte ({nombre})</h2>
<p class="nota">Porcentajes de la venta de Bacardi del periodo de prueba, salvo las columnas de "pérdida en", que son porcentajes de los dólares perdidos, y las de precisión.</p>
{tabla_dolares(detalle, elegido["modelo"])}
<p class="nota"><b>Advertencias.</b> (1) La probabilidad media ({elegido["prob_media"]:.0f}%) quedó debajo de la prevalencia observada ({elegido["prevalencia"]:.0f}%): el modelo aprende de años en que caían menos tiendas, así que subestima cuántas tiendas caen (Figura C2). (2) El modelo se eligió con estos mismos 3 cortes, así que sus métricas son algo optimistas. (3) La importancia y los coeficientes describen al modelo; no son efectos causales.</p>
{graficas}
<h2>Tabla C4. Importancia por permutación ({nombre})</h2>
<p class="nota">Baja del PR-AUC en el periodo de prueba 2025 al revolver cada variable (20 repeticiones). Se reparte entre variables correlacionadas.</p>
{tabla_html(importancia_tabla, decimales=3)}
<h2>Tabla C5. Coeficientes de la logística (variables estandarizadas, sin los condados)</h2>
<p class="nota">Los montos entran en logaritmo. <b>No leer el signo de cada variable por separado:</b> la venta y los litros de Bacardi son casi la misma variable, y la venta total de ron se relaciona con ambas a través del share, así que sus coeficientes se compensan entre sí. Para saber qué variables pesan, usar la Tabla C4. Los coeficientes de los condados (muchos, con pocas tiendas cada uno) están en reports/c_coeficientes.csv.</p>
{tabla_html(sin_condado, decimales=3)}
<h2>Tabla C6. Venta en riesgo por canal (periodo nov 2025 – oct 2026)</h2>
{tabla_html(canal)}
<h2>Tabla C7. Las 20 tiendas con más venta en riesgo</h2>
<p class="nota">Son sobre todo tiendas grandes, varias con probabilidad baja: están arriba por su tamaño.</p>
{tabla_html(top)}
<h2>Tabla C8. Resumen de la lista final</h2>
{tabla_html(lista.reset_index().rename(columns={"concepto": "Concepto", "valor": "Valor"}), decimales=2)}
<h2>Tabla C9. Perfil de las 100 tiendas de mayor probabilidad (medianas)</h2>
<p class="nota">Las tiendas de mayor probabilidad son chicas y ya dejaron de comprar en los últimos meses del periodo.</p>
{tabla_html(perfil, decimales=2)}
</body></html>"""
    SALIDA.write_text(html, encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(RAIZ)}")
