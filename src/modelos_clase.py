"""
Modelos supervisados de la teoría de clase, programados a mano en teoria.py, sobre PCA (Entrega 3).

Para cada uno de los mismos 5 pliegues externos de E3m (texto enmascarado):
  1. TF-IDF de palabras 1-2 con los 2.000 términos más frecuentes (ajustado solo con el
     entrenamiento del pliegue).
  2. PCA de clase (covarianza + vectores propios) ajustado con el entrenamiento; se conservan los
     k componentes que explican el 80 % de la varianza.
  3. Sobre esas k variables: regresión logística uno-contra-resto ajustada con Newton-Raphson
     (IRLS), perceptrón multicapa ReLU-softmax con retropropagación a mano y, como referencia,
     la SVM lineal.
Se añade la SVM sobre los mismos 2.000 términos sin PCA para medir lo que se pierde al reducir.

Uso: python src/modelos_clase.py   (menos de 1 minuto)
"""
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from comun import cargar, datos_nueve, enmascarar, particion_cv
from teoria import PCA, LogisticaUnoContraResto, MLPReLU, k_para_varianza

N_TERMINOS, UMBRAL = 2000, 0.80


def main():
    df = datos_nueve(cargar())
    textos, y, grupos = df.texto.map(enmascarar), df.profesion.to_numpy(), df.grupo
    filas, curvas = [], []
    for k, (tr, te) in enumerate(particion_cv().split(textos, y, grupos)):
        vect = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=N_TERMINOS)
        A = vect.fit_transform(textos.iloc[tr]).toarray(); B = vect.transform(textos.iloc[te]).toarray()
        pca = PCA(N_TERMINOS).fit(A)
        pca.k = k_para_varianza(pca.varianza_explicada_, UMBRAL); pca.W_ = pca.vectores_propios_[:, :pca.k]
        Ztr, Zte = pca.transform(A), pca.transform(B)
        modelos = {
            "SVM lineal (2.000 términos)": (LinearSVC(C=1, class_weight="balanced"), A, B),
            "SVM lineal (PCA 80 %)": (LinearSVC(C=1, class_weight="balanced"), Ztr, Zte),
            "Reg. logística Newton (PCA 80 %)": (LogisticaUnoContraResto(), Ztr, Zte),
            "MLP ReLU a mano (PCA 80 %)": (MLPReLU(n_ocultas=128, eta=0.1, lote=32, paciencia=10), Ztr, Zte),
        }
        for nombre, (m, Xa, Xb) in modelos.items():
            t0 = time.time()
            m.fit(Xa, y[tr])
            f1 = f1_score(y[te], m.predict(Xb), average="macro")
            fila = {"pliegue": k + 1, "modelo": nombre, "k_pca": pca.k, "f1_macro": f1, "segundos": time.time() - t0}
            if isinstance(m, LogisticaUnoContraResto):
                fila["iter_newton"] = float(np.mean(m.iteraciones_))
            if isinstance(m, MLPReLU):
                fila["epocas"] = len(m.curva_)
                curvas.append(pd.DataFrame(m.curva_, columns=["epoca", "perdida_entrenamiento", "perdida_validacion"]).assign(pliegue=k + 1))
            filas.append(fila); print(fila, flush=True)
    res = pd.DataFrame(filas).round(3)
    res.to_csv("results/modelos_clase_pliegues.csv", index=False)
    pd.concat(curvas).round(4).to_csv("results/mlp_curvas.csv", index=False)
    resumen = res.groupby("modelo", sort=False).agg(f1_media=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
                                                    k_pca=("k_pca", "mean"), segundos=("segundos", "mean")).round(3)
    resumen.to_csv("results/modelos_clase_resumen.csv")
    print(resumen)


if __name__ == "__main__":
    main()
