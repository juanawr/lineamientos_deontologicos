"""
Agrupamiento no supervisado de los párrafos (Entrega 3). Hipótesis H5 de la propuesta: los
grupos naturales del texto separan antes el documento o el ámbito (ley colombiana frente a código
internacional) que la profesión.

Representación: TF-IDF (palabras 1-2, texto enmascarado) reducido con SVD truncada (LSA, 100
dimensiones) y normalizado. Algoritmos: k-medias y aglomerativo de Ward. Se compara cada partición
con tres etiquetas externas mediante información mutua normalizada (NMI) e índice de Rand
ajustado (ARI): profesión, documento y origen. También se calcula la silueta para k = 2..20.

Uso: python src/no_supervisado.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from comun import SEMILLA, cargar, datos_nueve, enmascarar


def main():
    df = datos_nueve(cargar())
    lsa = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                        TruncatedSVD(100, random_state=SEMILLA), Normalizer())
    Z = lsa.fit_transform(df.texto.map(enmascarar))

    etiquetas = {"profesión": df.profesion, "documento": df.doc_id, "origen": df.origen}
    filas = []
    for k in (2, 9, 20):
        particiones = {
            "k-medias": KMeans(k, n_init=10, random_state=SEMILLA).fit_predict(Z),
            "Ward": AgglomerativeClustering(k, linkage="ward").fit_predict(Z),
        }
        for alg, c in particiones.items():
            for nombre, ref in etiquetas.items():
                filas.append({"algoritmo": alg, "k": k, "referencia": nombre,
                              "NMI": normalized_mutual_info_score(ref, c), "ARI": adjusted_rand_score(ref, c)})
    res = pd.DataFrame(filas).round(3)
    res.to_csv("results/clustering_nmi_ari.csv", index=False)
    print(res.pivot_table(index=["algoritmo", "k"], columns="referencia", values=["NMI", "ARI"]))

    sil = pd.DataFrame([{"k": k, "silueta": silhouette_score(
        Z, KMeans(k, n_init=10, random_state=SEMILLA).fit_predict(Z), random_state=SEMILLA)} for k in range(2, 21)])
    sil.round(4).to_csv("results/clustering_silueta.csv", index=False)
    print(sil.round(4).to_string(index=False))

    # Figura: NMI de k-medias con cada etiqueta según k
    filas = []
    for k in range(2, 21):
        c = KMeans(k, n_init=10, random_state=SEMILLA).fit_predict(Z)
        for nombre, ref in etiquetas.items():
            filas.append({"k": k, "referencia": nombre, "NMI": normalized_mutual_info_score(ref, c)})
    curva = pd.DataFrame(filas).pivot(index="k", columns="referencia", values="NMI")
    curva.round(3).to_csv("results/clustering_nmi_por_k.csv")
    ax = curva[["documento", "profesión", "origen"]].plot(figsize=(6.5, 3.8), marker="o", ms=3,
                                                         color=["#e09f3e", "#2a6f97", "#7a7a7a"])
    ax.axvline(9, ls=":", c="grey", lw=1); ax.set_xticks(range(2, 21, 2))
    ax.set_ylabel("NMI con la etiqueta"); ax.set_xlabel("Número de grupos (k-medias)")
    ax.set_title("¿Qué separan los grupos? (texto enmascarado, LSA-100)")
    plt.tight_layout(); plt.savefig("figures/fig8_clustering_nmi.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
