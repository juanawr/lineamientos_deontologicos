"""
Ajuste de hiperparámetros con validación cruzada anidada (Entrega 3).

Bucle externo: la misma StratifiedGroupKFold de 5 pliegues que en experimentos.py (agrupada por
artículo/sección). Bucle interno: StratifiedGroupKFold de 3 pliegues dentro de cada conjunto de
entrenamiento externo, con GridSearchCV. Así el F1 externo no está contaminado por la búsqueda.

Se explora la representación del texto (palabras, n-gramas de caracteres o ambas) y la
regularización C de la SVM lineal. Se ejecuta sobre los escenarios enmascarados (E1m y E3m), que
son los que miden si el modelo aprende algo más que el nombre de la profesión.

Uso: python src/ajuste.py
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from comun import SEMILLA, cargar, datos_nueve, enmascarar, particion_cv

PALABRAS = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
CARACTERES = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)


def pipeline():
    return Pipeline([("tfidf", PALABRAS), ("svm", LinearSVC(class_weight="balanced"))])


REJILLA = {
    "tfidf": [
        TfidfVectorizer(ngram_range=(1, 1), min_df=2, sublinear_tf=True),
        PALABRAS,
        CARACTERES,
        FeatureUnion([("palabras", PALABRAS), ("caracteres", CARACTERES)]),
    ],
    "svm__C": [0.1, 0.3, 1, 3],
}
NOMBRES_REP = ["palabras 1-1", "palabras 1-2", "caracteres 2-5", "palabras+caracteres"]


def nombre_rep(vect):
    for v, n in zip(REJILLA["tfidf"], NOMBRES_REP):
        if repr(v) == repr(vect):
            return n
    return "?"


def anidada(textos, y, grupos, etiqueta):
    filas = []
    for k, (tr, te) in enumerate(particion_cv().split(textos, y, grupos)):
        interna = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
        gs = GridSearchCV(pipeline(), REJILLA, scoring="f1_macro", cv=interna, n_jobs=-1)
        gs.fit(textos.iloc[tr], y.iloc[tr], groups=grupos.iloc[tr])
        f1_ajustado = f1_score(y.iloc[te], gs.predict(textos.iloc[te]), average="macro")
        # Referencia: la SVM de la Entrega 2 (palabras 1-2, C = 1) en el mismo pliegue
        ref = pipeline().fit(textos.iloc[tr], y.iloc[tr])
        f1_ref = f1_score(y.iloc[te], ref.predict(textos.iloc[te]), average="macro")
        filas.append({"escenario": etiqueta, "pliegue": k + 1, "f1_svm_e2": f1_ref, "f1_ajustado": f1_ajustado,
                      "representacion": nombre_rep(gs.best_params_["tfidf"]), "C": gs.best_params_["svm__C"],
                      "f1_interno": gs.best_score_})
        print(filas[-1])
    return filas


def main():
    df = cargar()
    co = df[df.origen == "Colombia"].reset_index(drop=True)
    nueve = datos_nueve(df)
    filas = anidada(co.texto.map(enmascarar), co.profesion, co.grupo, "E1m")
    filas += anidada(nueve.texto.map(enmascarar), nueve.profesion, nueve.grupo, "E3m")
    res = pd.DataFrame(filas).round(3)
    res.to_csv("results/ajuste_pliegues.csv", index=False)
    resumen = res.groupby("escenario")[["f1_svm_e2", "f1_ajustado"]].agg(["mean", "std"]).round(3)
    resumen.to_csv("results/ajuste_resumen.csv")
    print(res.to_string(index=False))
    print(resumen)


if __name__ == "__main__":
    main()
