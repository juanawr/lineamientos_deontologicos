"""
Interpretabilidad y análisis de errores del modelo final (Entrega 3).

1. Términos con mayor peso por clase en una SVM lineal sobre TF-IDF de palabras (texto
   enmascarado, todos los párrafos de las 9 profesiones). Se usa solo la representación de
   palabras porque los n-gramas de caracteres son difíciles de leer.
2. Matriz de confusión e informe por clase de la SVM ajustada en E3m (predicciones fuera de
   pliegue con la misma validación agrupada).
3. Ejemplos de párrafos mal clasificados con alta confianza, para el análisis cualitativo.
4. Robustez del enmascarado: se repiten E3m y E4m (por documento) con el enmascarado reforzado,
   que además oculta siglas de asociaciones, variantes como "optométrica" y números de leyes.

Uso: python src/interpretabilidad.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import cross_val_predict
from sklearn.svm import LinearSVC

from comun import cargar, datos_nueve, enmascarar, enmascarar_reforzado, modelo_final, particion_cv

N_TERMINOS = 10


def main():
    df = datos_nueve(cargar())
    textos, y = df.texto.map(enmascarar), df.profesion

    # 1. Términos más característicos por clase
    vect = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X = vect.fit_transform(textos)
    svm = LinearSVC(C=1, class_weight="balanced").fit(X, y)
    vocab = vect.get_feature_names_out()
    filas = [{"profesion": c, "terminos": ", ".join(vocab[np.argsort(-svm.coef_[i])[:N_TERMINOS]])}
             for i, c in enumerate(svm.classes_)]
    pd.DataFrame(filas).to_csv("results/terminos_por_clase.csv", index=False)
    for f in filas:
        print(f"{f['profesion']:<22} {f['terminos']}")

    # 2. Matriz de confusión e informe por clase (E3m, SVM ajustada)
    modelo = modelo_final()
    pred = cross_val_predict(modelo, textos, y, groups=df.grupo, cv=particion_cv())
    rep = pd.DataFrame(classification_report(y, pred, output_dict=True, zero_division=0)).T.round(3)
    rep.to_csv("results/e3m_informe_por_clase.csv")
    print(rep)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, xticks_rotation=60, normalize="true",
                                            values_format=".2f", colorbar=False, cmap="Blues")
    ax.set_xlabel("Predicción"); ax.set_ylabel("Profesión real")
    ax.set_title("Matriz de confusión normalizada, E3m (SVM ajustada)")
    plt.tight_layout(); plt.savefig("figures/fig9_confusion_e3m.png", dpi=150); plt.close()

    # 3. Errores con alta confianza
    margen = cross_val_predict(modelo, textos, y, groups=df.grupo, cv=particion_cv(), method="decision_function")
    clases = np.unique(y)
    conf = margen.max(axis=1)
    err = df.assign(prediccion=pred, confianza=conf)[pred != y].sort_values("confianza", ascending=False)
    err[["doc_id", "profesion", "prediccion", "confianza", "texto"]].head(30).round(3).to_csv(
        "results/errores_alta_confianza.csv", index=False)
    print(err[["doc_id", "profesion", "prediccion", "confianza"]].head(10))
    print("Errores:", len(err), "de", len(df))

    # 4. Robustez del enmascarado
    filas = []
    for nombre, f in [("básico", enmascarar), ("reforzado", enmascarar_reforzado)]:
        t = df.texto.map(f)
        p_cv = cross_val_predict(modelo_final(), t, y, groups=df.grupo, cv=particion_cv())
        p_doc = pd.Series(index=df.index, dtype=object)
        for doc in df.doc_id.unique():
            te = df.doc_id == doc
            p_doc[te] = modelo_final().fit(t[~te], y[~te]).predict(t[te])
        filas.append({"enmascarado": nombre, "f1_E3m": f1_score(y, p_cv, average="macro"),
                      "f1_E4m_por_documento": f1_score(y, p_doc, average="macro")})
        print(filas[-1])
    pd.DataFrame(filas).round(3).to_csv("results/robustez_enmascarado.csv", index=False)


if __name__ == "__main__":
    main()
