# Clasificación automática de requisitos de software

Clasifica requisitos de software escritos en inglés en cuatro categorías:
**Funcional (F)**, **Rendimiento (PE)**, **Seguridad (SE)** y **Usabilidad (US)**.
Usa una representación Bag of Words y compara dos clasificadores, Naive Bayes y Random Forest,
dentro de un `Pipeline` de scikit-learn.

## Conjunto de datos

*Software Requirements Dataset* (Kaggle, iamsouvik), basado en PROMISE NFR.
Los archivos originales están en `data/nfr.txt` y `data/test.txt`. El notebook los une, se queda con
las 4 clases, quita duplicados y textos con etiquetas contradictorias, y guarda el resultado en
`data/requisitos_4clases.csv` (438 requisitos).

## Estructura

```
├── Clasificacion_requisitos.ipynb   # análisis, experimentos, evaluación y exportación del modelo
├── texto.py                         # preprocesamiento (lo usan el notebook y la interfaz)
├── app.py                           # interfaz en Streamlit
├── requirements.txt
├── data/
│   ├── nfr.txt, test.txt            # datos originales
│   └── requisitos_4clases.csv       # conjunto final
└── resultados/
    ├── figuras/                     # gráficas del análisis y de los experimentos
    └── *.csv                        # tablas de configuraciones y resultados
```

## Cómo reproducir los experimentos

### En Google Colab

1. Abrir `Clasificacion_requisitos.ipynb` en Colab.
2. Ejecutar todas las celdas. La celda de carga pide subir `nfr.txt` y `test.txt` (carpeta `data/`).
3. Al terminar se generan `modelo.joblib`, `modelo_meta.json`, las tablas en `resultados/` y las figuras.

### En local

```bash
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook Clasificacion_requisitos.ipynb
```

Todas las semillas están fijas (`SEED = 42`), así que los resultados deben salir iguales.

## Cómo usar la interfaz

```bash
pip install -r requirements.txt
streamlit run app.py
```

Se abre en el navegador (por defecto en http://localhost:8501). Escribe un requisito en inglés y
presiona **Clasificar**: se muestra la categoría con su confianza y la probabilidad de cada clase.

La interfaz carga `modelo.joblib` (lo genera el notebook) y necesita `texto.py` en la misma carpeta.
Si `modelo.joblib` no existe, entrena un modelo de prueba con el conjunto completo y lo indica con un aviso.

> El modelo se guarda con la versión de scikit-learn del notebook. Para cargarlo sin advertencias,
> usa la misma versión (aparece en `modelo_meta.json`).

## Autores

- Persona A — datos y modelos
- Persona B — interfaz, repositorio y artículo
