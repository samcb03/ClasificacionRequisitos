"""Interfaz para clasificar requisitos de software en 4 categorías.

Ejecutar con:  streamlit run app.py

Usa el Pipeline exportado por el notebook (modelo.joblib). Mientras ese archivo no
exista, entrena un modelo de prueba con la misma interfaz (predict / predict_proba)
a partir de data/requisitos_4clases.csv, para poder desarrollar la interfaz sin esperar.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# El Pipeline guardado referencia funciones de texto.py: hay que importarlo antes de cargarlo.
from texto import normalizar, LemmaTokenizer  # noqa: F401

RAIZ = Path(__file__).parent
RUTA_MODELO = RAIZ / 'modelo.joblib'
RUTA_META = RAIZ / 'modelo_meta.json'
RUTA_DATOS = RAIZ / 'data' / 'requisitos_4clases.csv'

NOMBRES = {'F': 'Funcional', 'PE': 'Rendimiento', 'SE': 'Seguridad', 'US': 'Usabilidad'}
DESCRIPCIONES = {
    'F': 'Describe una función o comportamiento que el sistema debe ofrecer.',
    'PE': 'Tiempos de respuesta, capacidad, carga o velocidad del sistema.',
    'SE': 'Acceso, autenticación, autorización y protección de datos.',
    'US': 'Facilidad de uso, aprendizaje y satisfacción del usuario.',
}
EJEMPLOS = [
    'The system shall allow the administrator to generate a monthly sales report.',
    'The system shall respond to any search query within 2 seconds.',
    'Only authorized users shall be able to modify patient records.',
    'A new user shall be able to complete a purchase without training in less than 5 minutes.',
]


@st.cache_resource
def cargar_modelo():
    """Devuelve (modelo, metadatos, es_de_prueba)."""
    if RUTA_MODELO.exists():
        try:
            import nltk
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
        except Exception:
            pass
        modelo = joblib.load(RUTA_MODELO)
        meta = json.loads(RUTA_META.read_text(encoding='utf-8')) if RUTA_META.exists() else {}
        return modelo, meta, False

    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline

    datos = pd.read_csv(RUTA_DATOS)
    modelo = Pipeline([
        ('vect', CountVectorizer(preprocessor=normalizar)),
        ('clf', MultinomialNB()),
    ])
    modelo.fit(datos['texto'], datos['etiqueta'])
    return modelo, {'modelo': 'Naive Bayes (modelo de prueba)'}, True


def clasificar(modelo, texto):
    probabilidades = modelo.predict_proba([texto])[0]
    tabla = pd.DataFrame({
        'clase': list(modelo.classes_),
        'probabilidad': probabilidades,
    })
    tabla['categoría'] = tabla['clase'].map(lambda c: NOMBRES.get(c, c))
    return tabla.sort_values('probabilidad', ascending=False).reset_index(drop=True)


st.set_page_config(page_title='Clasificador de requisitos', page_icon='📋', layout='centered')
st.title('Clasificador de requisitos de software')
st.write('Escribe un requisito **en inglés** y el modelo indica si es Funcional, de Rendimiento, '
         'de Seguridad o de Usabilidad, junto con la probabilidad de cada categoría.')

modelo, meta, es_de_prueba = cargar_modelo()
if es_de_prueba:
    st.warning('Todavía no hay `modelo.joblib`: se está usando un modelo de prueba entrenado con todo el '
               'conjunto de datos. Sus resultados no son los del artículo.')

if 'texto' not in st.session_state:
    st.session_state['texto'] = ''

with st.expander('Usar un ejemplo'):
    for i, ejemplo in enumerate(EJEMPLOS):
        if st.button(ejemplo, key=f'ejemplo_{i}', width='stretch'):
            st.session_state['texto'] = ejemplo

texto = st.text_area('Requisito', key='texto', height=120,
                     placeholder='The system shall ...')

if st.button('Clasificar', type='primary', disabled=not texto.strip()):
    tabla = clasificar(modelo, texto.strip())
    ganadora = tabla.iloc[0]

    st.subheader(f'Categoría: {ganadora["categoría"]}')
    st.caption(DESCRIPCIONES.get(ganadora['clase'], ''))
    st.metric('Confianza', f'{ganadora["probabilidad"]:.1%}')
    if ganadora['probabilidad'] < 0.5:
        st.info('La confianza es baja: el requisito podría pertenecer a más de una categoría.')

    st.bar_chart(tabla.set_index('categoría')['probabilidad'], horizontal=True)
    st.dataframe(
        tabla[['categoría', 'probabilidad']].style.format({'probabilidad': '{:.1%}'}),
        hide_index=True, width='stretch',
    )

with st.sidebar:
    st.header('Modelo')
    st.write(meta.get('modelo', 'Desconocido'))
    if 'f1_macro_cv' in meta:
        st.write(f'F1 macro (validación cruzada): {meta["f1_macro_cv"]}')
    if meta.get('parametros'):
        st.json(meta['parametros'], expanded=False)
    st.caption('Representación: Bag of Words (CountVectorizer) dentro de un Pipeline de scikit-learn.')
