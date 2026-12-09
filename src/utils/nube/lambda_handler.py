"""
El algoritmo en AWS Lambda.

Django le manda por HTTPS la serie de precios y los datos de la carta; esto llama al MISMO predecir()
que se usa en local y devuelve la predicción en JSON. Los modelos van dentro de la imagen de Docker.

Seguridad: la URL de la Lambda es pública, así que se exige una clave en la cabecera 'x-clave'
(variable de entorno CLAVE en la Lambda, y CLAVE_NUBE en el .env de Django). Sin clave, 403.
"""
import base64
import json
import os
import time

import pandas as pd

from algoritmo import predecir as P

# Se cargan los modelos al arrancar la Lambda (no en la primera petición): el "arranque en frío"
# se paga una vez y las peticiones siguientes van rápidas.
_t0 = time.time()
for _nombre in ('lightgbm', 'movimientos', 'subidones', 'comite'):
    try:
        P._cargar(_nombre)
    except FileNotFoundError:
        pass
P._contexto('', 'normal', 'contexto')               # los parquet de contexto y los días congelados, también
P._contexto('', 'normal', 'contexto_baratas')
P._sin_dias_congelados(pd.Series(dtype='float64', index=pd.DatetimeIndex([])))
ARRANQUE_S = round(time.time() - _t0, 2)


def _respuesta(codigo, cuerpo):
    return {'statusCode': codigo, 'headers': {'Content-Type': 'application/json'},
            'body': json.dumps(cuerpo, default=lambda x: float(x) if hasattr(x, '__float__') else str(x))}


def handler(event, context):
    cabeceras = {k.lower(): v for k, v in (event.get('headers') or {}).items()}
    clave = os.environ.get('CLAVE')
    if clave and cabeceras.get('x-clave') != clave:
        return _respuesta(403, {'error': 'clave incorrecta'})

    cuerpo = event.get('body') or '{}'
    if event.get('isBase64Encoded'):
        cuerpo = base64.b64decode(cuerpo).decode()
    datos = json.loads(cuerpo) if isinstance(cuerpo, str) else cuerpo

    if datos.get('calentar'):                     # para despertar la Lambda antes de la demo
        return _respuesta(200, {'ok': True, 'carga_modelos_s': ARRANQUE_S})

    try:
        serie = pd.Series(datos['serie']['precios'], index=pd.to_datetime(datos['serie']['fechas']), dtype='float64')
        carta = dict(datos['carta'])
        if carta.get('fecha_salida'):
            carta['fecha_salida'] = pd.Timestamp(carta['fecha_salida'])
        t = time.time()
        resultado = P.predecir(serie, carta)
        resultado['segundos_en_la_nube'] = round(time.time() - t, 3)
        return _respuesta(200, resultado)
    except ValueError as e:                       # p. ej. menos de 31 días de precios
        return _respuesta(400, {'error': str(e)})
    except (KeyError, TypeError) as e:
        return _respuesta(400, {'error': f'petición mal formada: {e}'})
