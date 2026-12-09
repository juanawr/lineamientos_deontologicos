# Clasificación automática de códigos deontológicos de profesiones de la salud

Proyecto final de Aprendizaje Automático (Grado en Ingeniería Matemática, UFV, curso 2025-2026).

**Artículo final:** [`articulo/articulo.pdf`](articulo/articulo.pdf) (fuente LaTeX en `articulo/`).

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
src/teoria.py            Algoritmos de clase a mano (NumPy): PCA, SOM de Kohonen, MLP ReLU-softmax, regresión logística Newton-Raphson
src/modelos_clase.py     Modelos de clase sobre PCA (Newton, MLP a mano, SVM de referencia) en E3m
src/pca_som.py           PCA (varianza explicada, PC1-PC2) y mapa de Kohonen; NMI/ARI con profesión, documento y origen
src/genetico.py          Selección de términos con algoritmo genético manual (torneo 2, cruce de un punto, volteo de bit, elitismo) frente a chi-cuadrado
src/generalizacion.py    E4: validación por documento; E5: 13 profesiones
src/no_supervisado.py    Agrupamiento (k-medias, Ward) y comparación con profesión/documento/origen
src/interpretabilidad.py Términos por clase, matriz de confusión, errores y enmascarado reforzado
src/figuras_articulo.py  Figuras de resumen del artículo final
src/figuras_informe.py   Figuras compuestas del informe de la Entrega 2
reproducir.sh            Ejecuta todo el pipeline y compila el artículo
articulo/                Artículo final (LaTeX, bibliografía, figuras y PDF)
data/processed/          Dataset limpio (parrafos.csv)
figures/                 Figuras generadas
results/                 Tablas y salidas de los experimentos
```

## Reproducción

Requisitos: Python 3.11 o superior. El Excel del Anexo III no se versiona por su tamaño (13 MB):
descárgalo de la publicación del Ministerio de Salud (ver *Fuente*) y cópialo en `data/raw/` con
su nombre original.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash reproducir.sh          # todo el pipeline, unos 15 minutos; compila el artículo si hay latexmk
```

O paso a paso:

```bash
python src/extract_dataset.py --xlsx "data/raw/Lineamientos Codigos Deontologicos Parte 4 de 4 Anexo III.xlsx"
python src/eda.py
python src/experimentos.py
# Entrega 3 (artículo final)
python src/ajuste.py             # ~2 min
python src/red_neuronal.py       # ~4 min
python src/modelos_clase.py      # <1 min
python src/genetico.py           # ~5 min, 5 procesos en paralelo
python src/pca_som.py            # <1 min
python src/generalizacion.py     # ~2 min
python src/no_supervisado.py     # ~1 min
python src/interpretabilidad.py  # ~1 min
python src/figuras_articulo.py
python src/figuras_informe.py
```

Los scripts se ejecutan desde la raíz del repositorio y escriben en `results/` y `figures/`. Todos los procesos aleatorios usan la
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

## Defensa oral

La carpeta `defensa/` contiene la presentación (`presentacion_defensa.pptx`, con notas del orador,
y su versión en PDF). Para la demostración en directo:

```bash
python src/modelos_clase.py   # PCA + regresión logística Newton + red ReLU a mano (< 1 min)
python src/pca_som.py         # PCA y mapa de Kohonen (< 1 min)
```

## Fuente

Ministerio de Salud y Protección Social de Colombia (2022). Lineamientos para la elaboración y
actualización de códigos deontológicos de las profesiones del Talento Humano en Salud. Anexo III.
Las leyes colombianas son normas públicas (Juriscol, Secretaría del Senado). Los códigos
internacionales se citan con su fuente original dentro del propio Excel.

## Uso de inteligencia artificial

En el desarrollo se ha utilizado Claude (Anthropic) como asistente de programación y redacción.
El detalle (partes, versión, verificación y reflexión crítica) está en el apartado
*Uso de herramientas de inteligencia artificial* del artículo.
