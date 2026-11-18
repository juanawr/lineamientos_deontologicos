"""
Red neuronal (perceptrón multicapa) frente a los modelos lineales (Entrega 3).

Entrada: TF-IDF de palabras (1-2 gramas). Red: una capa oculta ReLU, salida softmax, optimizador
Adam, regularización L2 (alpha) y parada temprana con un 10 % de validación interna.
Se evalúa en E3m con los mismos 5 pliegues externos que el resto de modelos, para que la
comparación sea pareada pliegue a pliegue.

Uso: python src/red_neuronal.py
"""
import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from comun import SEMILLA, cargar, datos_nueve, enmascarar, modelo_final, particion_cv


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def modelos():
    return {
        "Regresión logística": make_pipeline(tfidf(), LogisticRegression(max_iter=2000, C=10, class_weight="balanced")),
        "SVM lineal (E2)": make_pipeline(tfidf(), LinearSVC(C=1, class_weight="balanced")),
        "SVM lineal ajustada": modelo_final(),
        "MLP 1 capa (256)": make_pipeline(tfidf(), MLPClassifier(
            hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=5, max_iter=200, random_state=SEMILLA)),
        "MLP 2 capas (512, 128)": make_pipeline(tfidf(), MLPClassifier(
            hidden_layer_sizes=(512, 128), alpha=1e-3, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=5, max_iter=200, random_state=SEMILLA)),
    }


def main():
    df = datos_nueve(cargar())
    textos, y, grupos = df.texto.map(enmascarar), df.profesion, df.grupo
    filas = []
    for k, (tr, te) in enumerate(particion_cv().split(textos, y, grupos)):
        for nombre, m in modelos().items():
            t0 = time.time()
            m.fit(textos.iloc[tr], y.iloc[tr])
            f1 = f1_score(y.iloc[te], m.predict(textos.iloc[te]), average="macro")
            filas.append({"pliegue": k + 1, "modelo": nombre, "f1_macro": f1, "segundos": time.time() - t0})
            print(filas[-1])
    res = pd.DataFrame(filas).round(3)
    res.to_csv("results/red_neuronal_pliegues.csv", index=False)
    resumen = res.groupby("modelo", sort=False).agg(f1_media=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
                                                    segundos=("segundos", "mean")).round(3)
    resumen.to_csv("results/red_neuronal_resumen.csv")
    print(resumen)


if __name__ == "__main__":
    main()
