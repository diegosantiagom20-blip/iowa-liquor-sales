# Guía para agentes de IA (Claude, Codex, Gemini…)

Proyecto escolar de Aprendizaje Estadístico. Lee también `README.md` (propuesta, hallazgos, pendientes), `PLAN.md` (los 4 bloques, entregables y reparto), `HANDOFF.md` (obligatorio si vas a escribir código: tareas pendientes, contratos, trampas y el flujo programador → revisor) y `data/DICCIONARIO.md` (columnas y limpieza).

## Qué es
Pronosticar la venta de 2027 del ron Bacardi en Iowa con datos públicos (Iowa Liquor Sales, 2012–2026) y convertir el pronóstico en un caso de negocio: venta = tiendas que la venden × venta por tienda × precio por litro; cada tienda es una "cuenta"; las palancas comerciales (portafolio, formatos, canal, ejecución) son las acciones a cuantificar.

## Dónde está cada cosa
- `src/00`–`05`: descarga → Parquet por año (sin duplicados) → reportes → dataset exportado. Se corren en orden.
- `data/`: tablas mensuales chicas, listas para modelar. **No subir archivos de más de ~20 MB** (el `.gitignore` ya excluye zips y CSV grandes).
- Dato completo (no está en el repo): `~/Datos/iowa_liquor_sales/parquet/iowa_<año>.parquet`.
- `reports/`: HTML generados por los scripts; se regeneran, no se editan a mano.

## Reglas
- Todo en español: comentarios, textos de reportes, nombres de variables nuevas.
- Cada número que se afirme debe salir de los datos; si es supuesto, marcarlo como supuesto.
- Usar `litros_calc`, no `sales_liters`. El precio es `sales_dollars / litros_calc` (las columnas de precio por botella vienen vacías casi todo el periodo).
- Respetar las trampas de datos listadas en el README (duplicados 2021/2025, minis como paquetes antes de 2020, categorías que cambian en 2016, 2026 incompleto).
- Validación de modelos siempre temporal (entrenar con el pasado, probar con meses posteriores), nunca partición aleatoria.
- No tocar la limpieza de `01` o `05` sin avisar: cambia los números de todos los reportes.
- Trabajar en una rama por tarea y juntar a `main` con pull request.
