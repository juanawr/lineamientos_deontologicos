"""
PCA y mapa auto-organizado de Kohonen (SOM) sobre los párrafos, con los algoritmos de clase
programados en teoria.py (Entrega 3). Complementa a no_supervisado.py (hipótesis H5).

  1. TF-IDF de palabras 1-2 (2.000 términos más frecuentes, texto enmascarado, 9 profesiones).
  2. PCA: varianza explicada de cada componente y número de componentes para el 80 % y el 95 %.
     Proyección en los dos primeros componentes coloreada por profesión.
  3. SOM sobre los componentes que explican el 80 % (filas normalizadas): una rejilla 3x3
     (9 neuronas, comparable con k-medias con k = 9) y una 8x8 para visualizar. Se compara la
     neurona ganadora (BMU) de cada párrafo con profesión, documento y origen (NMI y ARI).
     Se reportan el error de cuantización y el error topográfico.

Uso: python src/pca_som.py   (menos de 1 minuto)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from comun import SEMILLA, cargar, datos_nueve, enmascarar
from teoria import PCA, SOM, k_para_varianza


def main():
    df = datos_nueve(cargar())
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=2000) \
        .fit_transform(df.texto.map(enmascarar)).toarray()
    pca = PCA(2000).fit(X)
    ve = pca.varianza_explicada_
    k80, k95 = k_para_varianza(ve, 0.80), k_para_varianza(ve, 0.95)
    resumen = {"dimension": X.shape[1], "var_pc1": ve[0], "var_pc2": ve[1], "var_10": ve[:10].sum(),
               "k_80": k80, "k_95": k95}
    pd.Series(resumen).round(4).to_csv("results/pca_resumen.csv", header=["valor"])
    print(resumen)

    pca.k, pca.W_ = k80, pca.vectores_propios_[:, :k80]
    Z = pca.transform(X)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True).clip(1e-12)   # normalizar (apuntes SOM: preprocesado)

    etiquetas = {"profesión": df.profesion, "documento": df.doc_id, "origen": df.origen}
    filas, mapas = [], {}
    for f, c in ((3, 3), (8, 8)):
        som = SOM(f, c, alpha0=0.5, t_max=30000, semilla=SEMILLA).fit(Z)
        bmu = som.asignar(Z)
        mapas[(f, c)] = (som, bmu)
        for nombre, ref in etiquetas.items():
            filas.append({"rejilla": f"{f}x{c}", "referencia": nombre,
                          "NMI": normalized_mutual_info_score(ref, bmu), "ARI": adjusted_rand_score(ref, bmu),
                          "error_cuantizacion": som.error_cuantizacion(Z), "error_topografico": som.error_topografico(Z)})
    res = pd.DataFrame(filas).round(3)
    res.to_csv("results/som_nmi_ari.csv", index=False)
    print(res.to_string(index=False))

    # Figura: (a) varianza acumulada, (b) PC1-PC2, (c) SOM 8x8 con la profesión mayoritaria y U-matriz
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(np.arange(1, len(ve) + 1), np.cumsum(ve), c="#2a6f97")
    for u, k in ((0.80, k80), (0.95, k95)):
        ax[0].axhline(u, ls=":", c="grey", lw=1); ax[0].axvline(k, ls=":", c="grey", lw=1)
        ax[0].text(k + 20, u - 0.07, f"k={k}", fontsize=8)
    ax[0].set_xlabel("Número de componentes k"); ax[0].set_ylabel("Varianza explicada acumulada")
    ax[0].set_title("(a) PCA: varianza explicada")
    T2 = (X - pca.media_) @ pca.vectores_propios_[:, :2]
    profs = sorted(df.profesion.unique()); cmap = plt.get_cmap("tab10")
    for i, p in enumerate(profs):
        m = (df.profesion == p).to_numpy()
        ax[1].scatter(T2[m, 0], T2[m, 1], s=4, alpha=0.5, color=cmap(i), label=p)
    ax[1].set_xlabel(f"PC1 ({ve[0]:.1%})"); ax[1].set_ylabel(f"PC2 ({ve[1]:.1%})")
    ax[1].set_title("(b) Proyección en PC1-PC2"); ax[1].legend(fontsize=5.5, markerscale=2, loc="best")
    som, bmu = mapas[(8, 8)]
    U = som.u_matriz()
    ax[2].imshow(U, cmap="Greys")
    for j in range(64):
        m = bmu == j
        if m.sum() == 0:
            continue
        top = df.profesion[m].value_counts()
        i = profs.index(top.index[0])
        ax[2].scatter(j % 8, j // 8, s=15 + 2.5 * m.sum(), color=cmap(i), alpha=0.35 + 0.65 * top.iloc[0] / m.sum(),
                      edgecolor="k", lw=0.3)
    ax[2].set_xticks([]); ax[2].set_yticks([])
    ax[2].set_title("(c) SOM 8x8: U-matriz y profesión mayoritaria")
    plt.tight_layout(); plt.savefig("figures/fig10_pca_som.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
