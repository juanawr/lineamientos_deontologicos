# Clasificación automática de códigos deontológicos de profesiones de la salud

Proyecto final de Aprendizaje Automático (Grado en Ingeniería Matemática, UFV, curso 2025-2026).

Se clasifican párrafos de códigos deontológicos según la profesión a la que pertenecen, a partir del
Anexo III de los *Lineamientos para la elaboración y actualización de códigos deontológicos de las
profesiones del Talento Humano en Salud* (Ministerio de Salud y Protección Social de Colombia, 2022).

## Estructura

```
src/extract_dataset.py   Extrae y limpia los párrafos del Excel (Anexo III, pestaña A III P1 CDTHS)
src/comun.py             Carga del dataset y enmascarado de nombres de profesión
src/eda.py               Análisis exploratorio: tamaños, longitudes, vocabulario, temas NMF
src/experimentos.py      Entrega 2: experimentos E1, E2, E3 (TF-IDF + NB / regresión logística / SVM)
src/ajuste.py            Ajuste de hiperparámetros con validación cruzada anidada (E1m, E3m)
src/red_neuronal.py      Perceptrones multicapa frente a los modelos lineales (E3m)
src/genetico.py          Selección de términos con algoritmo genético (DEAP) frente a chi-cuadrado
src/generalizacion.py    E4: validación por documento; E5: 13 profesiones
src/no_supervisado.py    Agrupamiento (k-medias, Ward) y comparación con profesión/documento/origen
src/interpretabilidad.py Términos por clase, matriz de confusión, errores y enmascarado reforzado
src/figuras_articulo.py  Figuras de resumen del artículo final
src/figuras_informe.py   Figuras compuestas del informe de la Entrega 2
data/processed/          Dataset limpio (parrafos.csv)
figures/                 Figuras generadas
results/                 Tablas y salidas de los experimentos
```

## Reproducción

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Copiar el Excel del Anexo III a data/raw/ (no se versiona por su tamaño, 13 MB)
python src/extract_dataset.py --xlsx "data/raw/Lineamientos Codigos Deontologicos Parte 4 de 4 Anexo III.xlsx"
python src/eda.py
python src/experimentos.py
# Entrega 3 (artículo final)
python src/ajuste.py             # ~2 min
python src/red_neuronal.py       # ~4 min
python src/genetico.py           # ~3 min, 5 procesos en paralelo
python src/generalizacion.py     # ~2 min
python src/no_supervisado.py     # ~1 min
python src/interpretabilidad.py  # ~1 min
python src/figuras_articulo.py
```

Los scripts se ejecutan desde la raíz del repositorio. Todos los procesos aleatorios usan la
semilla 42 y todos los modelos comparten los mismos 5 pliegues (`particion_cv` en `src/comun.py`).

## Resultados principales (F1-macro, 9 profesiones)

| Escenario | Texto original | Profesión enmascarada |
|---|---|---|
| E3: validación agrupada por artículo, SVM de la Entrega 2 | 0,749 | 0,516 |
| E3: SVM ajustada (validación anidada) | | 0,558 |
| E3: perceptrón multicapa | | 0,44–0,46 |
| E3: SVM con 7 % del vocabulario (genético / chi²) | | 0,491 / 0,535 |
| E2: leyes CO → códigos internacionales | 0,322 | 0,141 |
| E4: validación por documento | 0,318 | 0,048 |

El azar con 9 clases equilibradas da ≈ 0,11. Detalle en `results/`.

## Dataset (`data/processed/parrafos.csv`)

| Columna | Descripción |
|---|---|
| doc_id | Identificador del documento (p. ej. `CO_MED`, `INT_APA`) |
| profesion | Etiqueta: profesión del código |
| origen | `Colombia` (ley nacional) o `Internacional` |
| documento | Nombre del código o ley |
| fila_excel | Fila de origen en el Excel, para trazabilidad |
| grupo | Artículo o sección al que pertenece el párrafo (se usa en la validación agrupada) |
| texto | Párrafo limpio |
| n_palabras | Número de palabras |

## Fuente

Ministerio de Salud y Protección Social de Colombia (2022). Lineamientos para la elaboración y
actualización de códigos deontológicos de las profesiones del Talento Humano en Salud. Anexo III.
Las leyes colombianas son normas públicas (Juriscol, Secretaría del Senado). Los códigos
internacionales se citan con su fuente original dentro del propio Excel.
