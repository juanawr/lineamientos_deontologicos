"""Utilidades compartidas: carga del dataset y enmascarado de nombres de profesión."""
import re
import pandas as pd

PROFESIONES_CON_LEY = [
    "Medicina", "Odontología", "Fisioterapia", "Optometría", "Enfermería",
    "Terapia Ocupacional", "Terapia Respiratoria", "Bacteriología", "Psicología",
]

# Raíces que delatan la profesión (p. ej. "odontólogo", "enfermería", "fisioterapeuta").
# Se sustituyen por un token neutro para comprobar si el modelo aprende algo más que el nombre.
RAICES_PROFESION = [
    r"m[ée]dic\w*", r"medicina\w*", r"odont\w*", r"dental\w*", r"dentist\w*", r"fisioterap\w*",
    r"terapia f[íi]sica", r"opt[óo]metr\w*", r"optometr\w*", r"[óo]ptic\w*", r"enfermer\w*",
    r"terap\w* ocupacional\w*", r"terap\w* respiratori\w*", r"cuidados respiratorios",
    r"bacteri[óo]log\w*", r"microbi[óo]log\w*", r"qu[íi]mic\w* cl[íi]nic\w*", r"psic[óo]log\w*",
    r"fonoaudi[óo]log\w*", r"nutricionist\w*", r"farmac[ée]utic\w*", r"trabajador\w* social\w*",
    r"geront[óo]log\w*", r"instrumentador\w*", r"terapeut\w*",
]
RE_PROFESION = re.compile(r"\b(" + "|".join(RAICES_PROFESION) + r")\b", re.IGNORECASE)


def enmascarar(texto: str) -> str:
    return RE_PROFESION.sub(" PROFESION ", texto)


def cargar(ruta="data/processed/parrafos.csv") -> pd.DataFrame:
    return pd.read_csv(ruta)


SEMILLA = 42


def datos_nueve(df: pd.DataFrame) -> pd.DataFrame:
    """Párrafos de las 9 profesiones con ley colombiana (ley + códigos internacionales)."""
    return df[df.profesion.isin(PROFESIONES_CON_LEY)].reset_index(drop=True)


def particion_cv(n_splits=5, semilla=SEMILLA):
    """Validación cruzada estratificada y agrupada por artículo/sección (la misma en todos los scripts)."""
    from sklearn.model_selection import StratifiedGroupKFold
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=semilla)


def modelo_final(C=1.0):
    """SVM lineal con TF-IDF de palabras (1-2) + n-gramas de caracteres (2-5): la configuración
    que más veces gana en la validación anidada (ajuste.py)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, make_pipeline
    from sklearn.svm import LinearSVC
    rep = FeatureUnion([
        ("palabras", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return make_pipeline(rep, LinearSVC(C=C, class_weight="balanced"))


# Enmascarado reforzado (Entrega 3). El análisis de los términos con más peso mostró pistas que el
# enmascarado básico deja pasar: variantes como "optométrica", siglas de las asociaciones que
# firman cada código (AOTA, APA, ASHA, HOD...) y números de leyes y artículos ("1981", "2003").
SIGLAS = ["AOTA", "APA", "APTA", "ASHA", "AARC", "CFN", "CIE", "CMQC", "CNOO", "HOD", "NAPG", "OMC",
          "OTR", "PCNZ", "SASW", "ANIC", "AMM", "CIEM"]
RE_EXTRA = re.compile(r"\b(opt\w*metr\w*|terapia\w*|" + "|".join(SIGLAS) + r")\b", re.IGNORECASE)
RE_NUMERO = re.compile(r"\b\d+\b")


def enmascarar_reforzado(texto: str) -> str:
    texto = RE_EXTRA.sub(" PROFESION ", enmascarar(texto))
    return RE_NUMERO.sub(" NUM ", texto)
