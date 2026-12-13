import re

PATRON_TOKEN = re.compile(r"(?u)\b\w\w+\b")
PATRON_NUMERO = re.compile(r"\d+(?:[.,]\d+)?")
PATRON_PUNTUACION = re.compile(r"[^\w\s]")
PATRON_ESPACIOS = re.compile(r"\s+")
SIMBOLO_NUMERO = " num "
ESPACIO = " "


def normalizar(texto: str) -> str:
    texto_normalizado = texto.lower()
    texto_normalizado = PATRON_NUMERO.sub(SIMBOLO_NUMERO, texto_normalizado)
    texto_normalizado = PATRON_PUNTUACION.sub(ESPACIO, texto_normalizado)
    texto_normalizado = PATRON_ESPACIOS.sub(ESPACIO, texto_normalizado)
    return texto_normalizado.strip()


class LemmaTokenizer:

    def __init__(self):
        self._lemmatizer = None

    def __call__(self, texto: str):
        if self._lemmatizer is None:
            from nltk.stem import WordNetLemmatizer
            self._lemmatizer = WordNetLemmatizer()
        lemas = [self._lemmatizer.lemmatize(token) for token in PATRON_TOKEN.findall(texto)]
        return lemas

    def __repr__(self):
        representacion = f"{type(self).__name__}()"
        return representacion

    def __getstate__(self):
        estado_sin_lematizador = dict.fromkeys(vars(self))
        return estado_sin_lematizador
