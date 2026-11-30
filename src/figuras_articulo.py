"""
Figuras de resumen para el artículo final (Entrega 3), a partir de los CSV de results/.
Requiere haber ejecutado antes ajuste.py, red_neuronal.py y genetico.py.

Uso: python src/figuras_articulo.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AZUL, NARANJA, GRIS = "#2a6f97", "#e09f3e", "#7a7a7a"


def comparativa_modelos():
    r = pd.read_csv("results/red_neuronal_pliegues.csv")
    g = pd.read_csv("results/genetico_pliegues.csv")
    c = pd.read_csv("results/modelos_clase_pliegues.csv")
    pct = f"{100 * g.fraccion.mean():.0f} %"
    filas = [r.rename(columns={"f1_macro": "f1"})[["modelo", "f1"]],
             c.rename(columns={"f1_macro": "f1"})[["modelo", "f1"]]]
    filas.append(pd.DataFrame({"modelo": f"SVM + GA ({pct} vocab.)", "f1": g.f1_ga}))
    filas.append(pd.DataFrame({"modelo": f"SVM + chi² ({pct} vocab.)", "f1": g.f1_chi2}))
    d = pd.concat(filas).groupby("modelo", sort=False).f1.agg(["mean", "std"]).sort_values("mean")
    colores = ["#3a9e5f" if ("PCA" in m or "Newton" in m or "a mano" in m) else
               (AZUL if "SVM" in m or "logística" in m else NARANJA) for m in d.index]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(d.index, d["mean"], xerr=d["std"], color=colores, capsize=3)
    for i, v in enumerate(d["mean"]):
        ax.text(v + d["std"].iloc[i] + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.axvline(1 / 9, ls="--", c=GRIS, lw=1)
    ax.set_xlim(0, 0.7); ax.set_xlabel("F1-macro (media ± desv. típica en 5 pliegues)")
    ax.set_title("E3m: comparación de modelos (texto enmascarado)")
    plt.tight_layout(); plt.savefig("figures/fig5_comparativa_modelos.png", dpi=150); plt.close()


def evolucion_genetico():
    e = pd.read_csv("results/genetico_evolucion.csv")
    g = pd.read_csv("results/genetico_pliegues.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, d in e.groupby("pliegue"):
        ax.plot(d.gen, d["max"], c=AZUL, lw=1, alpha=0.8, label="Mejor aptitud (validación interna)" if k == 1 else None)
        ax.plot(d.gen, d["media"], c=AZUL, lw=0.8, ls=":", alpha=0.6, label="Aptitud media" if k == 1 else None)
    ax.axhline(g.f1_ga.mean(), c=NARANJA, lw=1.5, label=f"F1 en prueba del mejor individuo ({g.f1_ga.mean():.2f})")
    ax.axhline(g.f1_completo.mean(), c=GRIS, ls="--", lw=1, label=f"F1 en prueba, vocabulario completo ({g.f1_completo.mean():.2f})")
    ax.set_xlabel("Generación"); ax.set_ylabel("Aptitud / F1-macro")
    ax.set_title("Algoritmo genético: evolución en los 5 pliegues")
    ax.legend(fontsize=7, loc="lower right")
    plt.tight_layout(); plt.savefig("figures/fig6_evolucion_genetico.png", dpi=150); plt.close()


if __name__ == "__main__":
    comparativa_modelos()
    evolucion_genetico()
    print("-> figures/fig5_comparativa_modelos.png, figures/fig6_evolucion_genetico.png")
