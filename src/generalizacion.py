"""
Generalización entre documentos y experimento con 13 profesiones (Entrega 3).

E4  Validación "leave-one-document-out" con las 9 profesiones con ley: cada documento (ley o
    código) se usa una vez como prueba y el modelo se entrena con todos los demás, incluidos los
    otros documentos de la misma profesión. Mide si el modelo reconoce la profesión en un
    documento que nunca ha visto, no el estilo de ese documento.
E5  13 profesiones (todas salvo Gerontología e Instrumentación Quirúrgica, con < 20 párrafos),
    validación cruzada agrupada como en E3.

Modelo: SVM lineal ajustada (palabras + caracteres), con y sin enmascarado.

Uso: python src/generalizacion.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import cross_val_predict

from comun import cargar, datos_nueve, enmascarar, modelo_final, particion_cv

EXCLUIDAS = ["Gerontología", "Instrumentación Quirúrgica"]


def lodo(df, enmascarado):
    textos = df.texto.map(enmascarar) if enmascarado else df.texto
    pred = pd.Series(index=df.index, dtype=object)
    for doc in df.doc_id.unique():
        te = df.doc_id == doc
        m = modelo_final().fit(textos[~te], df.profesion[~te])
        pred[te] = m.predict(textos[te])
    return pred


def main():
    df = cargar()
    nueve = datos_nueve(df)
    filas_doc, resumen = [], []
    for enm in (False, True):
        etiqueta = "E4m (enmascarado)" if enm else "E4 (texto original)"
        pred = lodo(nueve, enm)
        for doc, g in nueve.groupby("doc_id", sort=False):
            filas_doc.append({"experimento": etiqueta, "doc_id": doc, "profesion": g.profesion.iloc[0],
                              "origen": g.origen.iloc[0], "parrafos": len(g),
                              "acierto": accuracy_score(g.profesion, pred[g.index]),
                              "prediccion_mas_frecuente": pred[g.index].mode().iloc[0]})
        resumen.append({"experimento": etiqueta, "f1_macro": f1_score(nueve.profesion, pred, average="macro"),
                        "accuracy": accuracy_score(nueve.profesion, pred)})
        print(resumen[-1])

    trece = df[~df.profesion.isin(EXCLUIDAS)].reset_index(drop=True)
    for enm in (False, True):
        textos = trece.texto.map(enmascarar) if enm else trece.texto
        pred = cross_val_predict(modelo_final(), textos, trece.profesion, groups=trece.grupo, cv=particion_cv())
        resumen.append({"experimento": "E5m (13 clases, enmascarado)" if enm else "E5 (13 clases)",
                        "f1_macro": f1_score(trece.profesion, pred, average="macro"),
                        "accuracy": accuracy_score(trece.profesion, pred)})
        print(resumen[-1])

    por_doc = pd.DataFrame(filas_doc).round(3)
    por_doc.to_csv("results/generalizacion_por_documento.csv", index=False)
    pd.DataFrame(resumen).round(3).to_csv("results/generalizacion_resumen.csv", index=False)
    print(por_doc.to_string(index=False))

    # Figura: acierto por documento en E4m
    d = por_doc[por_doc.experimento.str.startswith("E4m")].sort_values(["profesion", "origen"])
    fig, ax = plt.subplots(figsize=(8, 6))
    colores = np.where(d.origen == "Colombia", "#2a6f97", "#e09f3e")
    ax.barh(d.profesion + " · " + d.doc_id, d.acierto, color=colores)
    ax.axvline(1 / 9, ls="--", c="grey", lw=1)
    ax.invert_yaxis(); ax.set_xlabel("Proporción de párrafos asignados a su profesión")
    ax.set_title("E4m: acierto por documento no visto (texto enmascarado)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#2a6f97", label="Ley colombiana"), Patch(color="#e09f3e", label="Código internacional"),
                       plt.Line2D([], [], ls="--", c="grey", label="Azar (1/9)")], loc="lower right")
    plt.tight_layout(); plt.savefig("figures/fig7_lodo_por_documento.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
