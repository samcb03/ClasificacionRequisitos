# Clasificación automática de requisitos de software

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samcb03/ClasificacionRequisitos/blob/main/Clasificacion_requisitos.ipynb)

Proyecto final de Inteligencia Artificial (Facultad de Estadística e Informática, Universidad Veracruzana).

Clasifica requisitos de software escritos en inglés en cuatro categorías:
**Funcional (F)**, **Rendimiento (PE)**, **Seguridad (SE)** y **Usabilidad (US)**.
Usa una representación Bag of Words y compara dos clasificadores, Naive Bayes multinomial y Random Forest,
dentro de un `Pipeline` de scikit-learn.

## Conjunto de datos

[*Software Requirements Dataset*](https://www.kaggle.com/datasets/iamsouvik/software-requirements-dataset)
(Kaggle, iamsouvik), basado en PROMISE NFR. Los archivos originales están en `data/nfr.txt` y `data/test.txt`,
así que no hace falta descargarlos. El notebook los une (626 requisitos), se queda con las 4 clases, quita duplicados
y textos con etiquetas contradictorias, y guarda el resultado en `data/requisitos_4clases.csv` (438 requisitos).

## Resultados principales

Selección con validación cruzada estratificada de 5 particiones sobre el 80 % de los datos (350 requisitos)
y evaluación única con el 20 % restante (88 requisitos).

| Modelo | F1 macro (validación cruzada) |
|---|---|
| Naive Bayes, α = 0.1, con lematización, conservando stop words (**seleccionado**) | 0.809 ± 0.068 |
| Random Forest, 200 árboles, profundidad 20, `class_weight="balanced"` | 0.791 ± 0.043 |

Modelo seleccionado en el conjunto de prueba: **Accuracy 0.784** y **F1 macro 0.724**.
Las métricas por clase, la matriz de confusión y las predicciones están en `resultados/`.

## Estructura

```
├── Clasificacion_requisitos.ipynb   # análisis, experimentos, evaluación y exportación del modelo
├── texto.py                         # preprocesamiento (lo usan el notebook y la interfaz)
├── app.py                           # interfaz de escritorio (Tkinter)
├── modelo.joblib                    # Pipeline final (vectorizador + Naive Bayes)
├── modelo_meta.json                 # configuración, semilla y versiones del modelo final
├── requirements.txt
├── data/
│   ├── nfr.txt, test.txt            # datos originales de Kaggle
│   ├── requisitos_4clases.csv       # conjunto final (438 requisitos)
│   └── test_congelado.csv           # conjunto de prueba (88 requisitos)
└── resultados/
    ├── experimentos_NB.csv          # 16 configuraciones de Naive Bayes
    ├── experimentos_RF.csv          # 36 configuraciones de Random Forest
    ├── tabla_configuraciones.csv    # las 52 configuraciones juntas
    ├── reporte_test.csv             # Precision, Recall, F1 y Support por clase en prueba
    ├── matriz_confusion_test.csv    # matriz de confusión en prueba
    ├── predicciones_test.csv        # predicción y confianza de cada requisito de prueba
    ├── palabras_influyentes.csv     # palabras con más peso por clase en Naive Bayes
    └── figuras/                     # gráficas del análisis y de los experimentos
```

## Cómo reproducir los experimentos

### En Google Colab

1. Abrir el notebook con el botón **Abrir en Colab** de arriba.
2. *Entorno de ejecución → Ejecutar todas*. La primera celda clona este repositorio (datos y `texto.py`)
   e instala scikit-learn 1.9.1, la versión con la que se hicieron los experimentos.

### En local

```bash
git clone https://github.com/samcb03/ClasificacionRequisitos.git
cd ClasificacionRequisitos
python -m venv venv
# Windows: venv\Scripts\activate    |    Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook Clasificacion_requisitos.ipynb
```

Todas las semillas están fijas (`SEED = 42`): partición entre entrenamiento y prueba, particiones de la
validación cruzada y Random Forest. Con scikit-learn 1.9.1 los resultados salen iguales.
Los experimentos se ejecutaron con Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5 y NLTK 3.10.4.

La evaluación con el conjunto de prueba (sección 12) se ejecutó una sola vez, con el modelo ya elegido y exportado.
Está controlada por la variable `EVALUAR_TEST`.

## Cómo usar la interfaz

La interfaz es una ventana de escritorio hecha con Tkinter, que viene incluido con Python en Windows.

```bash
pip install -r requirements.txt
python app.py
```

Escribe un requisito en inglés y presiona **Clasificar**: se muestra la categoría, una breve explicación de
lo que significa y la probabilidad de cada categoría. Si el modelo no está seguro (menos de 50 %), lo indica
con un aviso. **Limpiar** borra el texto y el resultado.

La interfaz carga `modelo.joblib` y necesita `texto.py` en la misma carpeta; descarga WordNet de NLTK
la primera vez. Si `modelo.joblib` no existe, muestra un mensaje para ejecutar primero el notebook.

> `modelo.joblib` se guardó con scikit-learn 1.9.1 (fijado en `requirements.txt`). Con otra versión
> scikit-learn muestra una advertencia al cargarlo y los resultados podrían cambiar.

## Autores

- Sam (@samcb03): datos y modelos
- @dennys1020: interfaz, repositorio y artículo
