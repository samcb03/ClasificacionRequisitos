import re

TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def normalizar(texto: str) -> str:
    texto = texto.lower()
    texto = re.sub(r"\d+(?:[.,]\d+)?", " num ", texto)
    texto = re.sub(r"[^\w\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto)
    return texto.strip()


class LemmaTokenizer:

    def __init__(self):
        self._lemmatizer = None

    def __call__(self, texto: str):
        if self._lemmatizer is None:
            from nltk.stem import WordNetLemmatizer
            self._lemmatizer = WordNetLemmatizer()
        return [self._lemmatizer.lemmatize(t) for t in TOKEN_RE.findall(texto)]

    def __repr__(self):
        return "LemmaTokenizer()"

    def __getstate__(self):
        return {"_lemmatizer": None}
