#!/usr/bin/env bash
# Reproduce todo el proyecto desde el Excel original: dataset, experimentos, figuras y artículo.
# Uso (desde la raíz del repositorio, con el entorno instalado):
#   bash reproducir.sh                 # todo (unos 15 minutos)
#   bash reproducir.sh --sin-articulo  # sin compilar el LaTeX
set -euo pipefail
cd "$(dirname "$0")"
export MPLBACKEND=Agg

XLSX="data/raw/Lineamientos Codigos Deontologicos Parte 4 de 4 Anexo III.xlsx"
if [ ! -f "$XLSX" ]; then
  echo "Falta el Excel del Anexo III en data/raw/ (ver README)." >&2
  exit 1
fi

python src/extract_dataset.py --xlsx "$XLSX"
for script in eda experimentos ajuste red_neuronal modelos_clase genetico generalizacion \
              no_supervisado pca_som interpretabilidad figuras_articulo figuras_informe; do
  echo "== src/$script.py"
  SECONDS=0
  python "src/$script.py"
  echo "   ($SECONDS s)"
done

# El artículo usa copias de las figuras para poder compilarse solo (p. ej. en Overleaf).
cp figures/informe_fig1_eda.png figures/fig4_f1_experimentos.png figures/fig5_comparativa_modelos.png \
   figures/fig6_evolucion_genetico.png figures/fig7_lodo_por_documento.png \
   figures/fig8_clustering_nmi.png figures/fig9_confusion_e3m.png figures/fig10_pca_som.png articulo/figuras/

if [ "${1:-}" != "--sin-articulo" ] && command -v latexmk >/dev/null; then
  (cd articulo && latexmk -pdf -interaction=nonstopmode -quiet articulo.tex)
fi
echo "Hecho. Resultados en results/, figuras en figures/, artículo en articulo/articulo.pdf"
