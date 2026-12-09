"""
El puente entre la web y el algoritmo. Saca de la base de datos lo que necesita predecir() y le da
a la web lo que tiene que pintar. El algoritmo no sabe nada de Django: recibe números y devuelve números.
"""
import json
import logging
import urllib.request
from functools import lru_cache

import pandas as pd
from django.conf import settings

from algoritmo import config as alg_config
from algoritmo import datos as alg_datos
from algoritmo.predecir import predecir, _sin_dias_congelados
from cartas.models import Carta, Precio
from cartas.servicios.dataset import FORMATOS, tabla_cartas

DIAS_HISTORIAL = 120      # cuántos días de precios se mandan a la gráfica
log = logging.getLogger(__name__)


def _a_json(v):
    """Lo que no sabe convertir json (fechas, números de numpy) a algo que sí. Los NaN se quedan NaN:
    Python los manda y los lee en JSON igual que en local (un None rompería las cuentas del modelo)."""
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if hasattr(v, 'item'):                        # numpy.int64, numpy.float32...
        return v.item()
    return v


def _llamar_a_la_nube(serie, datos_carta):
    """POST a la Lambda con la serie y los datos de la carta. Devuelve su respuesta (dict)."""
    cuerpo = {'serie': {'fechas': [f.strftime('%Y-%m-%d') for f in serie.index],
                        'precios': [float(p) for p in serie]},
              'carta': {k: _a_json(v) for k, v in datos_carta.items()}}
    peticion = urllib.request.Request(settings.URL_NUBE, data=json.dumps(cuerpo).encode(), method='POST',
                                      headers={'Content-Type': 'application/json', 'x-clave': settings.CLAVE_NUBE})
    try:
        with urllib.request.urlopen(peticion, timeout=30) as r:
            resultado = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code == 400:                         # la nube dice que los datos no valen (p. ej. pocos días)
            raise ValueError(json.load(e).get('error', 'datos no válidos'))
        raise
    if 'predicciones' in resultado:               # en JSON los horizontes llegan como texto: '7' -> 7
        resultado['predicciones'] = {int(h): v for h, v in resultado['predicciones'].items()}
    return resultado


def predecir_carta(serie, datos_carta):
    """
    En la nube (AWS Lambda) si USAR_NUBE está activo; si la nube falla (sin internet, apagada...),
    con el modelo local. La web funciona siempre: es el plan B de la demo.
    """
    if getattr(settings, 'USAR_NUBE', False) and getattr(settings, 'URL_NUBE', ''):
        try:
            resultado = _llamar_a_la_nube(serie, datos_carta)
            resultado['origen'] = 'nube'
            return resultado
        except ValueError:
            raise
        except Exception as e:                    # cualquier otro fallo de la nube -> modelo local
            log.warning('La nube no responde (%s): uso el modelo local', e)
    resultado = predecir(serie, datos_carta)
    resultado['origen'] = 'local'
    return resultado


def _imagenes(datos):
    """Las cartas de dos caras guardan la imagen dentro de cada cara."""
    uris = datos.get('image_uris') or ((datos.get('card_faces') or [{}])[0].get('image_uris')) or {}
    return {'pequena': uris.get('small'), 'normal': uris.get('normal'), 'arte': uris.get('art_crop')}


def _texto(datos, campo):
    if datos.get(campo):
        return datos[campo]
    caras = [c.get(campo) for c in datos.get('card_faces') or [] if c.get(campo)]
    return ' // '.join(caras) if campo in ('mana_cost', 'type_line') else '\n—\n'.join(caras)


def buscar_nombres(texto, limite=10):
    """Para el autocompletado: nombres distintos que contienen el texto (primero los que empiezan por él)."""
    texto = texto.strip()
    if len(texto) < 2:
        return []
    nombres = list(Carta.objects.filter(nombre__icontains=texto)
                   .values_list('nombre', flat=True).distinct().order_by('nombre')[:200])
    nombres.sort(key=lambda n: (not n.lower().startswith(texto.lower()), len(n), n))
    return nombres[:limite]


def _ultimos_precios(ids):
    """El último precio conocido de cada carta y acabado (para las miniaturas)."""
    filas = (Precio.objects.filter(carta_id__in=ids).order_by('carta_id', '-fecha')
             .values('carta_id', 'eur', 'eur_foil', 'eur_etched'))
    salida = {}
    for f in filas:
        actual = salida.setdefault(str(f['carta_id']), {})
        for col, nombre in alg_datos.ACABADOS.items():
            if nombre not in actual and f[col] is not None:
                actual[nombre] = float(f[col])
    return salida


def impresiones(nombre):
    """Todas las impresiones de una carta (por nombre exacto), de la más nueva a la más antigua."""
    cartas = list(Carta.objects.filter(nombre__iexact=nombre.strip()).order_by('-fecha_salida', 'set_codigo'))
    precios = _ultimos_precios([c.scryfall_id for c in cartas])
    salida = []
    for c in cartas:
        if c.datos.get('digital'):
            continue                                    # MTGO / Arena: no tienen precio en Cardmarket
        salida.append({
            'id': str(c.scryfall_id), 'set': c.set_codigo.upper(), 'set_nombre': c.set_nombre,
            'numero': c.numero, 'rareza': c.rareza,
            'imagen': _imagenes(c.datos)['pequena'],
            'precios': precios.get(str(c.scryfall_id), {}),
        })
    return salida


def _serie_precios(carta_id):
    filas = pd.DataFrame(Precio.objects.filter(carta_id=carta_id)
                         .values('fecha', 'fuente', 'eur', 'eur_foil', 'eur_etched'))
    if filas.empty:
        return {}
    filas['scryfall_id'] = str(carta_id)
    filas['fecha'] = pd.to_datetime(filas['fecha'])
    for col in alg_datos.ACABADOS:
        filas[col] = pd.to_numeric(filas[col], errors='coerce')
    return alg_datos.series_de_una_carta(filas)          # {acabado: serie}, el principal primero


@lru_cache(maxsize=1)
def tasas_normales():
    """Lo que pasa 'de normal' (en el examen), para que un 12 % se entienda: ¿es mucho o poco?"""
    tasas = {'subir': None, 'bajar': None, 'estiron': None}
    ruta = alg_config.CARPETA_MODELOS / 'resultados_movimientos.csv'
    if ruta.exists():
        r = pd.read_csv(ruta, dtype={'umbral': str}).set_index(['umbral', 'direccion'])
        u = f'{alg_config.UMBRAL_MOVIMIENTO_API:.0%}'
        for direccion, clave in (('sube', 'subir'), ('baja', 'bajar')):
            if (u, direccion) in r.index:
                tasas[clave] = float(r.loc[(u, direccion), 'pasa_de_verdad_%']) / 100
    ruta = alg_config.CARPETA_MODELOS / 'resultados_subidones.csv'
    if ruta.exists():
        r = pd.read_csv(ruta, index_col=0).iloc[:, 0]
        if 'subidones_reales_%' in r.index:
            tasas['estiron'] = float(r['subidones_reales_%']) / 100
    return tasas


def ficha(carta_id, acabado=None):
    """Todo lo que pinta la web para una impresión: datos, imagen, historial de precios y predicción."""
    carta = Carta.objects.get(pk=carta_id)
    d = carta.datos
    series = _serie_precios(carta.scryfall_id)
    acabados = list(series)
    if acabado not in series:
        acabado = acabados[0] if acabados else 'normal'

    info = {
        'id': str(carta.scryfall_id), 'nombre': carta.nombre, 'set': carta.set_codigo.upper(),
        'set_nombre': carta.set_nombre, 'numero': carta.numero, 'rareza': carta.rareza,
        'fecha_salida': carta.fecha_salida.isoformat() if carta.fecha_salida else None,
        'coste': _texto(d, 'mana_cost'), 'tipo': _texto(d, 'type_line'), 'texto': _texto(d, 'oracle_text'),
        'artista': d.get('artist'), 'edhrec_rank': d.get('edhrec_rank'),
        'legalidades': {f: (d.get('legalities') or {}).get(f) for f in FORMATOS},
        'imagen': _imagenes(d)['normal'], 'scryfall': d.get('scryfall_uri'),
    }
    respuesta = {'carta': info, 'acabado': acabado, 'acabados': acabados, 'historial': [],
                 'prediccion': None, 'tasas_normales': tasas_normales()}
    if not series:
        respuesta['prediccion'] = {'tipo': 'sin_datos', 'motivo': 'Esta impresión no tiene precios guardados.'}
        return respuesta

    serie = _sin_dias_congelados(series[acabado].sort_index().dropna())
    respuesta['historial'] = [{'fecha': f.strftime('%Y-%m-%d'), 'precio': round(float(p), 2)}
                              for f, p in serie.iloc[-DIAS_HISTORIAL:].items()]
    datos_carta = tabla_cartas(Carta.objects.filter(pk=carta.pk)).iloc[0].to_dict()
    datos_carta['acabado_serie'] = acabado
    try:
        respuesta['prediccion'] = predecir_carta(serie, datos_carta)
    except ValueError as e:                     # p. ej. menos de 31 días de precios
        respuesta['prediccion'] = {'tipo': 'sin_datos', 'motivo': str(e)}
    except FileNotFoundError:
        respuesta['prediccion'] = {'tipo': 'sin_datos', 'motivo': 'Faltan los modelos: entrena primero.'}
    return respuesta
