"""Todos los ajustes del algoritmo en un solo sitio. Si quieres probar algo, se cambia aquí."""
import os
from pathlib import Path

# Carpetas del repositorio (este archivo vive en src/utils/algoritmo/). Cada una se puede cambiar con una
# variable de entorno: así la Lambda de AWS, que lleva los modelos en otra ruta, usa el mismo código.
SRC = Path(__file__).resolve().parents[2]
CARPETA_DATOS = Path(os.getenv('SCRYN_DATOS', SRC / 'data' / 'exportados'))            # Parquet de exportar_dataset
CARPETA_MODELOS = Path(os.getenv('SCRYN_MODELOS', SRC / 'model' / 'production'))       # los que usa la web
CARPETA_EXPERIMENTOS = Path(os.getenv('SCRYN_EXPERIMENTOS', SRC / 'model'))            # redes neuronales y comparativas
CARPETA_GRAFICAS = Path(os.getenv('SCRYN_GRAFICAS', SRC / 'resources' / 'img'))         # gráficas de graficas.py

HORIZONTES = [1, 2, 7, 10, 20]   # días vista que se predicen (el selector del front)
VENTANA = 30                     # cuántos días de historial mira el modelo para predecir
DIAS_TEST = 20                   # los últimos N días se guardan para el examen final (nunca se entrena con ellos)
PRECIO_MINIMO = 0.50             # cartas por debajo de esto son "a granel": su precio es casi ruido
MIN_DIAS_HISTORIAL = 60          # cartas con menos días de precio se descartan
HUECO_MAXIMO = 3                 # días seguidos sin precio que se rellenan con el último conocido
UMBRAL_CONGELADO = 0.80          # si en un día no cambia el precio de más del 80 % de las cartas, ese día no cuenta
                                 # (un día normal ronda el 40-65 %; el 19-10 salió con un 82 %: actualización a medias)

INCLUIR_FOILS = True             # la versión foil / etched de cada carta es una serie más (otro producto)

MUESTRA_CARTAS = None            # para iterar rápido; None = todas (para el resultado final)

# --- Detector de subidones: cartas "dormidas" que pegan un estirón (como Lively Dirge: 0,95 -> 4,49 € en un mes)
PRECIO_BULK_MINIMO = 0.10        # por debajo, el precio es ruido de céntimos
SUBIDON_PRECIO_MAX = 5.00        # hasta qué precio se vigilan los estirones
SUBIDON_HORIZONTE = 7            # ¿sube en los próximos N días?
SUBIDON_PCT = 0.50               # ...más de un 50 %
SUBIDON_EUR = 0.10               # ...y más de 10 céntimos (para que 0,02 -> 0,03 no cuente como subidón)
MUESTRA_BARATAS = None          # None = todas

# --- Detector de movimientos (cartas de PRECIO_MINIMO o más): ¿se moverá más de un X % en N días?
MOVIMIENTO_HORIZONTE = 7
UMBRALES_MOVIMIENTO = [0.10, 0.20, 0.30]   # se prueban todos para elegir el que tenga sentido
UMBRAL_MOVIMIENTO_API = 0.20               # el elegido para la web: pasa un 3-6 % de las veces, AUC > 0,8
SEMILLA = 42
