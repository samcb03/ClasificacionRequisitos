import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import joblib
import nltk

CARPETA_APLICACION = Path(__file__).parent
RUTA_MODELO = CARPETA_APLICACION / 'modelo.joblib'
RECURSOS_NLTK = ['wordnet', 'omw-1.4']

CLASES = ['F', 'PE', 'SE', 'US']
NOMBRES = {'F': 'Funcional', 'PE': 'Rendimiento', 'SE': 'Seguridad', 'US': 'Usabilidad'}
DESCRIPCIONES = {
    'F': 'Describe una función o un comportamiento que el sistema debe ofrecer.',
    'PE': 'Habla de tiempos de respuesta, capacidad, carga o velocidad del sistema.',
    'SE': 'Habla de acceso, autenticación, permisos o protección de los datos.',
    'US': 'Habla de qué tan fácil es usar o aprender a usar el sistema.',
}
TITULO_VENTANA = 'Clasificador de requisitos'
MENSAJE_TEXTO_VACIO = 'Escribe un requisito antes de presionar Clasificar.'
MENSAJE_CONFIANZA_BAJA = 'El sistema no está muy seguro: el requisito podría pertenecer a más de una categoría.'
TEXTO_VACIO = ''
INICIO_CAJA_TEXTO = '1.0'

UMBRAL_CONFIANZA_BAJA = 0.5
SIN_PROBABILIDAD = 0.0
ESCALA_PORCENTAJE = 100
FORMATO_PORCENTAJE = '.0%'

MARGEN_VENTANA = 20
SEPARACION = 8
ANCHO_TEXTO_PIXELES = 520
ANCHO_CAJA_TEXTO = 62
ALTO_CAJA_TEXTO = 5
LARGO_BARRA = 330
ANCHO_NOMBRE_CLASE = 12
COLUMNA_NOMBRE = 0
COLUMNA_BARRA = 1
COLUMNA_PORCENTAJE = 2
FUENTE_TITULO = ('Segoe UI', 16, 'bold')
FUENTE_RESULTADO = ('Segoe UI', 13, 'bold')
FUENTE_NORMAL = ('Segoe UI', 10)
FUENTE_NOTA = ('Segoe UI', 8)
COLOR_AVISO = '#B26A00'
COLOR_NOTA = '#666666'


def cargar_modelo(ruta_modelo):
    for recurso in RECURSOS_NLTK:
        nltk.download(recurso, quiet=True)
    modelo = joblib.load(ruta_modelo)
    return modelo


def calcular_probabilidades(modelo, requisito):
    probabilidades = modelo.predict_proba([requisito]).ravel()
    probabilidades_por_clase = {clase: float(probabilidad) for clase, probabilidad in zip(modelo.classes_, probabilidades)}
    return probabilidades_por_clase


class VentanaClasificador:

    def __init__(self, ventana, modelo):
        self.modelo = modelo
        ventana.title(TITULO_VENTANA)
        marco = ttk.Frame(ventana, padding=MARGEN_VENTANA)
        marco.pack(fill=tk.BOTH, expand=True)

        ttk.Label(marco, text='Clasificador de requisitos de software', font=FUENTE_TITULO).pack(anchor=tk.W)
        ttk.Label(marco, text='Escribe un requisito en inglés y presiona Clasificar. El sistema te dirá si es '
                              'Funcional, de Rendimiento, de Seguridad o de Usabilidad.',
                  font=FUENTE_NORMAL, wraplength=ANCHO_TEXTO_PIXELES).pack(anchor=tk.W, pady=SEPARACION)

        ttk.Label(marco, text='Requisito', font=FUENTE_NORMAL).pack(anchor=tk.W)
        self.caja_requisito = tk.Text(marco, width=ANCHO_CAJA_TEXTO, height=ALTO_CAJA_TEXTO, wrap=tk.WORD,
                                      font=FUENTE_NORMAL)
        self.caja_requisito.pack(fill=tk.X)
        ttk.Label(marco, text='Ejemplo: The system shall respond to any search query within 2 seconds.',
                  font=FUENTE_NOTA, foreground=COLOR_NOTA).pack(anchor=tk.W)

        botones = ttk.Frame(marco)
        botones.pack(anchor=tk.W, pady=SEPARACION)
        ttk.Button(botones, text='Clasificar', command=self.clasificar).pack(side=tk.LEFT)
        ttk.Button(botones, text='Limpiar', command=self.limpiar).pack(side=tk.LEFT, padx=SEPARACION)

        self.etiqueta_resultado = ttk.Label(marco, font=FUENTE_RESULTADO)
        self.etiqueta_resultado.pack(anchor=tk.W)
        self.etiqueta_descripcion = ttk.Label(marco, font=FUENTE_NORMAL, wraplength=ANCHO_TEXTO_PIXELES)
        self.etiqueta_descripcion.pack(anchor=tk.W)
        self.etiqueta_aviso = ttk.Label(marco, font=FUENTE_NORMAL, foreground=COLOR_AVISO, wraplength=ANCHO_TEXTO_PIXELES)
        self.etiqueta_aviso.pack(anchor=tk.W, pady=SEPARACION)

        ttk.Label(marco, text='Probabilidad de cada categoría', font=FUENTE_NORMAL).pack(anchor=tk.W)
        self.barras_por_clase = self.crear_barras(marco)
        ttk.Label(marco, text='Modelo: Naive Bayes entrenado con requisitos del conjunto PROMISE NFR. '
                              'Solo funciona con requisitos en inglés.',
                  font=FUENTE_NOTA, foreground=COLOR_NOTA).pack(anchor=tk.W, pady=SEPARACION)
        self.caja_requisito.focus_set()

    def crear_barras(self, contenedor):
        tabla_barras = ttk.Frame(contenedor)
        tabla_barras.pack(anchor=tk.W, pady=SEPARACION)
        barras_por_clase = {}
        for fila, clase in enumerate(CLASES):
            ttk.Label(tabla_barras, text=NOMBRES[clase], width=ANCHO_NOMBRE_CLASE,
                      font=FUENTE_NORMAL).grid(row=fila, column=COLUMNA_NOMBRE, sticky=tk.W)
            barra = ttk.Progressbar(tabla_barras, length=LARGO_BARRA, maximum=ESCALA_PORCENTAJE)
            barra.grid(row=fila, column=COLUMNA_BARRA, padx=SEPARACION, pady=SEPARACION)
            etiqueta_porcentaje = ttk.Label(tabla_barras, text=f'{SIN_PROBABILIDAD:{FORMATO_PORCENTAJE}}',
                                            font=FUENTE_NORMAL)
            etiqueta_porcentaje.grid(row=fila, column=COLUMNA_PORCENTAJE, sticky=tk.W)
            barras_por_clase[clase] = (barra, etiqueta_porcentaje)
        return barras_por_clase

    def actualizar_barras(self, probabilidades):
        for clase, (barra, etiqueta_porcentaje) in self.barras_por_clase.items():
            probabilidad = probabilidades.get(clase, SIN_PROBABILIDAD)
            barra.config(value=probabilidad * ESCALA_PORCENTAJE)
            etiqueta_porcentaje.config(text=f'{probabilidad:{FORMATO_PORCENTAJE}}')
        return probabilidades

    def mostrar_resultado(self, probabilidades):
        clase_predicha = max(probabilidades, key=probabilidades.get)
        confianza_baja = probabilidades[clase_predicha] < UMBRAL_CONFIANZA_BAJA
        self.etiqueta_resultado.config(text=f'Resultado: {NOMBRES[clase_predicha]}')
        self.etiqueta_descripcion.config(text=DESCRIPCIONES[clase_predicha])
        self.etiqueta_aviso.config(text=MENSAJE_CONFIANZA_BAJA if confianza_baja else TEXTO_VACIO)
        self.actualizar_barras(probabilidades)
        return clase_predicha

    def reiniciar_resultado(self, mensaje_aviso):
        self.etiqueta_resultado.config(text=TEXTO_VACIO)
        self.etiqueta_descripcion.config(text=TEXTO_VACIO)
        self.etiqueta_aviso.config(text=mensaje_aviso)
        self.actualizar_barras({})
        return mensaje_aviso

    def clasificar(self):
        requisito = self.caja_requisito.get(INICIO_CAJA_TEXTO, tk.END).strip()
        if requisito:
            resultado = self.mostrar_resultado(calcular_probabilidades(self.modelo, requisito))
        else:
            resultado = self.reiniciar_resultado(MENSAJE_TEXTO_VACIO)
        return resultado

    def limpiar(self):
        self.caja_requisito.delete(INICIO_CAJA_TEXTO, tk.END)
        self.caja_requisito.focus_set()
        resultado = self.reiniciar_resultado(TEXTO_VACIO)
        return resultado


if __name__ == '__main__':
    ventana_principal = tk.Tk()
    if RUTA_MODELO.exists():
        VentanaClasificador(ventana_principal, cargar_modelo(RUTA_MODELO))
        ventana_principal.mainloop()
    else:
        ventana_principal.withdraw()
        messagebox.showerror(TITULO_VENTANA, 'No se encontró el archivo modelo.joblib. '
                                             'Ejecuta primero el notebook Clasificacion_requisitos.ipynb.')
