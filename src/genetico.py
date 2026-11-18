"""
Selección de términos con un algoritmo genético (DEAP) frente a chi-cuadrado (Entrega 3).

Hipótesis H4 de la propuesta: con un 10 % del vocabulario o menos se pierden menos de 5 puntos
de F1-macro.

- Espacio de búsqueda: los CANDIDATOS términos con mayor chi-cuadrado en el entrenamiento
  (enfoque híbrido filtro + envoltura). Una primera versión sobre todo el vocabulario (~14.000
  bits) apenas se alejaba de la población inicial aleatoria en 40 generaciones.
- Individuo: máscara binaria sobre esos candidatos (TF-IDF de palabras 1-2, texto enmascarado).
- Aptitud: F1-macro de una SVM lineal en una partición de validación agrupada, tomada solo del
  conjunto de entrenamiento, menos LAMBDA x (fracción de términos usados).
- Operadores: torneo de 3, cruce uniforme, mutación bit a bit, élite (Hall of Fame).
- Para cada pliegue externo de E3m se ejecuta el GA y el mejor individuo se evalúa en el pliegue
  de prueba, que el GA no ha visto. Se compara con chi-cuadrado con el mismo número de términos y
  con el vocabulario completo.

Uso: python src/genetico.py   (unos minutos; usa un proceso por pliegue)
"""
import random
from multiprocessing import Pool

import numpy as np
import pandas as pd
from deap import algorithms, base, creator, tools
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from comun import SEMILLA, cargar, datos_nueve, enmascarar, particion_cv

CANDIDATOS = 3000         # términos preseleccionados por chi-cuadrado sobre los que busca el GA
POBLACION, GENERACIONES = 80, 100
P_CRUCE, P_MUTACION = 0.7, 0.3
P_INICIAL = 0.30          # probabilidad de que un candidato esté activo al crear un individuo
LAMBDA = 0.10             # penalización por fracción del vocabulario completo usada

creator.create("Aptitud", base.Fitness, weights=(1.0,))
creator.create("Individuo", np.ndarray, fitness=creator.Aptitud)


def svm():
    return LinearSVC(C=1, class_weight="balanced")


def cruce_uniforme(a, b, indpb=0.5):
    m = np.random.random(len(a)) < indpb
    a[m], b[m] = b[m].copy(), a[m].copy()
    return a, b


def mutacion(ind, n_flips):
    idx = np.random.randint(0, len(ind), n_flips)
    ind[idx] = ~ind[idx]
    return (ind,)


def ejecutar_pliegue(args):
    k, tr, te, textos, y, grupos = args
    random.seed(SEMILLA + k); np.random.seed(SEMILLA + k)
    vect = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_tr = vect.fit_transform(textos[tr]); X_te = vect.transform(textos[te])
    y_tr, y_te, g_tr = y[tr], y[te], grupos[tr]
    V = X_tr.shape[1]
    cand = np.argsort(-np.nan_to_num(chi2(X_tr, y_tr)[0]))[:CANDIDATOS]

    # Partición interna (entrenamiento / validación) para la aptitud; no toca el pliegue de prueba
    interna = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEMILLA)
    a, v = next(interna.split(X_tr, y_tr, g_tr))

    def aptitud(ind):
        cols = cand[np.flatnonzero(ind)]
        if len(cols) == 0:
            return (0.0,)
        m = svm().fit(X_tr[a][:, cols], y_tr[a])
        f1 = f1_score(y_tr[v], m.predict(X_tr[v][:, cols]), average="macro")
        return (f1 - LAMBDA * len(cols) / V,)

    tb = base.Toolbox()
    tb.register("individual", lambda: creator.Individuo(np.random.random(len(cand)) < P_INICIAL))
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", aptitud)
    tb.register("mate", cruce_uniforme)
    tb.register("mutate", mutacion, n_flips=10)
    tb.register("select", tools.selTournament, tournsize=3)

    pob = tb.population(n=POBLACION)
    hof = tools.HallOfFame(1, similar=np.array_equal)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max); stats.register("media", np.mean)
    pob, log = algorithms.eaSimple(pob, tb, cxpb=P_CRUCE, mutpb=P_MUTACION, ngen=GENERACIONES,
                                   stats=stats, halloffame=hof, verbose=False)
    mejor = cand[np.flatnonzero(hof[0])]; n = len(mejor)

    def f1_test(cols):
        m = svm().fit(X_tr[:, cols], y_tr)
        return f1_score(y_te, m.predict(X_te[:, cols]), average="macro")

    chi = SelectKBest(chi2, k=n).fit(X_tr, y_tr).get_support(indices=True)
    fila = {"pliegue": k + 1, "vocabulario": V, "terminos_ga": n, "fraccion": n / V,
            "f1_completo": f1_test(np.arange(V)), "f1_ga": f1_test(mejor), "f1_chi2": f1_test(chi)}
    evolucion = pd.DataFrame(log).assign(pliegue=k + 1)
    terminos = vect.get_feature_names_out()[mejor]
    print(fila, flush=True)
    return fila, evolucion, terminos


def main():
    df = datos_nueve(cargar())
    textos = df.texto.map(enmascarar).to_numpy(); y = df.profesion.to_numpy(); grupos = df.grupo.to_numpy()
    tareas = [(k, tr, te, textos, y, grupos) for k, (tr, te) in enumerate(particion_cv().split(textos, y, grupos))]
    with Pool(min(5, len(tareas))) as p:
        salidas = p.map(ejecutar_pliegue, tareas)
    res = pd.DataFrame([s[0] for s in salidas]).round(3)
    res.to_csv("results/genetico_pliegues.csv", index=False)
    pd.concat([s[1] for s in salidas]).to_csv("results/genetico_evolucion.csv", index=False)
    pd.Series(salidas[0][2]).to_csv("results/genetico_terminos_pliegue1.csv", index=False, header=["termino"])
    print(res.to_string(index=False))
    print(res[["fraccion", "f1_completo", "f1_ga", "f1_chi2"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
