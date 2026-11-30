"""
Selección de términos con un algoritmo genético programado a mano, con los operadores de los
apuntes de clase ("Implementación de un algoritmo genético manual"), frente a chi-cuadrado.

Hipótesis H4 de la propuesta: con un 10 % del vocabulario o menos se pierden menos de 5 puntos
de F1-macro.

- Cromosoma: cadena binaria de K = 3.000 bits; el bit i indica si se usa el término candidato i.
  Los candidatos son los 3.000 términos con mayor chi-cuadrado en el entrenamiento (enfoque
  híbrido filtro + envoltura). Una primera versión sobre todo el vocabulario (~14.000 bits)
  apenas se alejaba de la población inicial aleatoria.
- Aptitud (mayor es mejor): F1-macro de una SVM lineal en una partición de validación agrupada,
  tomada solo del conjunto de entrenamiento, menos LAMBDA x (fracción del vocabulario usada).
- Ciclo de clase: selección por torneo de 2, cruce de un punto (p = 0,7), mutación por volteo
  de bit (p = 0,001 por bit, unos 3 bits por hijo), elitismo de 2 individuos.
- Parada: 100 generaciones o 25 generaciones sin mejorar la mejor aptitud (estancamiento).
- Para cada pliegue externo de E3m se ejecuta el GA y el mejor individuo se evalúa en el pliegue
  de prueba, que el GA no ha visto. Se compara con chi-cuadrado con el mismo número de términos y
  con el vocabulario completo.

Uso: python src/genetico.py   (unos minutos; usa un proceso por pliegue)
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC

from comun import SEMILLA, cargar, datos_nueve, enmascarar, particion_cv

CANDIDATOS = 3000         # K: longitud del cromosoma
POBLACION, GENERACIONES, ESTANCAMIENTO = 80, 100, 25
P_CRUCE = 0.7             # probabilidad de cruce de un punto
P_MUTACION = 0.001        # probabilidad de voltear cada bit
ELITE = 2                 # mejores individuos que pasan intactos
P_INICIAL = 0.30          # probabilidad de que un bit valga 1 en la población inicial
LAMBDA = 0.10             # penalización por fracción del vocabulario completo usada


def svm():
    return LinearSVC(C=1, class_weight="balanced")


def torneo(pob, apt, rng):
    """Selección por torneo: se escogen 2 individuos al azar y gana el de mayor aptitud."""
    i, j = rng.integers(len(pob), size=2)
    return pob[i] if apt[i] >= apt[j] else pob[j]


def cruce_un_punto(p1, p2, rng):
    """Con probabilidad P_CRUCE se elige un punto de corte y se intercambian las colas."""
    if rng.random() < P_CRUCE:
        c = rng.integers(1, len(p1))
        return np.concatenate([p1[:c], p2[c:]]), np.concatenate([p2[:c], p1[c:]])
    return p1.copy(), p2.copy()


def mutar(ind, rng):
    """Volteo de bit: cada bit cambia (0 <-> 1) con probabilidad P_MUTACION."""
    voltear = rng.random(len(ind)) < P_MUTACION
    ind[voltear] = ~ind[voltear]
    return ind


def ejecutar_pliegue(args):
    k, tr, te, textos, y, grupos = args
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

    rng = np.random.default_rng(SEMILLA + k)
    pob = [rng.random(len(cand)) < P_INICIAL for _ in range(POBLACION)]       # población inicial
    apt = np.array([aptitud(ind)[0] for ind in pob])
    log, mejor_apt, sin_mejora = [], -np.inf, 0
    for gen in range(GENERACIONES + 1):
        log.append({"gen": gen, "max": apt.max(), "media": apt.mean()})
        if apt.max() > mejor_apt + 1e-4:
            mejor_apt, sin_mejora = apt.max(), 0
        else:
            sin_mejora += 1
        if gen == GENERACIONES or sin_mejora >= ESTANCAMIENTO:               # condiciones de parada
            break
        orden = np.argsort(-apt)
        nueva = [pob[i].copy() for i in orden[:ELITE]]                         # elitismo
        nueva_apt = list(apt[orden[:ELITE]])
        while len(nueva) < POBLACION:
            h1, h2 = cruce_un_punto(torneo(pob, apt, rng), torneo(pob, apt, rng), rng)
            for h in (mutar(h1, rng), mutar(h2, rng)):
                if len(nueva) < POBLACION:
                    nueva.append(h); nueva_apt.append(aptitud(h)[0])
        pob, apt = nueva, np.array(nueva_apt)
    hof = [pob[int(np.argmax(apt))]]
    mejor = cand[np.flatnonzero(hof[0])]; n = len(mejor)

    def f1_test(cols):
        m = svm().fit(X_tr[:, cols], y_tr)
        return f1_score(y_te, m.predict(X_te[:, cols]), average="macro")

    chi = SelectKBest(chi2, k=n).fit(X_tr, y_tr).get_support(indices=True)
    fila = {"pliegue": k + 1, "vocabulario": V, "terminos_ga": n, "fraccion": n / V,
            "f1_completo": f1_test(np.arange(V)), "f1_ga": f1_test(mejor), "f1_chi2": f1_test(chi)}
    fila["generaciones"] = len(log) - 1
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
