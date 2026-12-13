# Guía para agentes de IA (Claude, Codex, Gemini…)

Proyecto escolar de Aprendizaje Estadístico. **Empieza por `TAREAS.md`** (la fuente de verdad: reparto, fechas, alcance y decisiones). Lee también `README.md` (propuesta, hallazgos, pendientes), `PLAN.md` (el plan vigente, replanteado el 12 de diciembre después del EDA), `HANDOFF.md` (obligatorio si vas a escribir código: tareas pendientes, contratos, trampas y el flujo programador → revisor) y `data/DICCIONARIO.md` (columnas y limpieza).

## Qué es
Proyectar a 2029 la venta del ron Bacardi en Iowa y de lo que la rodea, con datos públicos (Iowa Liquor Sales, 2012–2026), y de ahí sacar las acciones para la marca. En el EDA la venta se descompone en tiendas que la venden × venta por tienda × precio por litro. El plan original (pronóstico mensual de 2027 y tiendas en riesgo, bloques B y C) se quitó del repo el 12 de diciembre; sigue en el historial de git.

**Replanteamiento (12 de diciembre, falta que el equipo lo confirme):** el EDA mostró que la caída de Bacardi se explica casi toda por el ron y por la línea de ron blanco. El plan nuevo proyecta a 2029 el mercado, los licores principales, el ron y sus líneas (parte 3, ya hecha), ubica qué movió las tendencias y de ahí saca las acciones para Bacardi. Ver `PLAN.md`.

## Dónde está cada cosa
- `src/00`, `01` y `05`: descarga → Parquet por año (sin duplicados) → dataset exportado. Se corren en orden. `src/marcas_curadas.py` es la lista de marcas que usa `05`.
- `src/e_proyecciones/` y `src/e_proyecciones_ron/`: las proyecciones a 2029 (parte 3).
- `src/06_eda_exploracion.py`: reporte de exploración que sale solo de `data/` (no necesita el dato completo).
- `data/`: tablas mensuales chicas, listas para modelar. **No subir archivos de más de ~20 MB** (el `.gitignore` ya excluye zips y CSV grandes).
- Dato completo (no está en el repo): `~/Datos/iowa_liquor_sales/parquet/iowa_<año>.parquet`.
- `reports/`: HTML generados por los scripts; se regeneran, no se editan a mano.

## Reglas
- Todo en español: comentarios, textos de reportes, nombres de variables nuevas.
- Cada número que se afirme debe salir de los datos; si es supuesto, marcarlo como supuesto.
- Respetar las trampas de datos de `HANDOFF.md` §4: usar `litros_calc` y no `sales_liters`, precio = dólares / litros, minis, categorías de 2016, no interpolar, validación siempre temporal, entre otras.
- No tocar la limpieza de `01` o `05` sin avisar: cambia los números de todos los reportes.
- Trabajar en la rama de la persona (`rama_<nombre>`), nunca en `main`, y juntar a `main` con pull request.
