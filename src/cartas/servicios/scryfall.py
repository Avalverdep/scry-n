"""
Descarga diaria de Scryfall ("Default Cards": todas las cartas, una por impresión, en inglés)
y volcado a la base de datos: actualiza las cartas y guarda el precio del día.

Se usa desde el comando `python manage.py actualizar_diario` y, más adelante, desde el botón del front.
"""
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

import ijson
import requests
from django.conf import settings
import gzip
import json

from cartas.models import Carta, Precio

URL_BULK = 'https://api.scryfall.com/bulk-data/default-cards'
TAMANO_LOTE = 2000


def _cabeceras():
    return {'User-Agent': settings.SCRYFALL_USER_AGENT, 'Accept': 'application/json'}


def descargar_bulk(carpeta: Path = None) -> Path:
    """Descarga el archivo 'Default Cards' de hoy (unos cientos de MB) y devuelve su ruta."""
    carpeta = Path(carpeta or settings.CARPETA_DESCARGAS)
    carpeta.mkdir(parents=True, exist_ok=True)

    info = requests.get(URL_BULK, headers=_cabeceras(), timeout=30)   # dónde está el archivo de hoy
    info.raise_for_status()

    datos = info.json()
    url_descarga = datos.get('download_uri') or datos.get('jsonl_download_uri')   
    if not url_descarga:
        raise RuntimeError(f'Scryfall no ha dado enlace de descarga: {datos}')

    extension = '.jsonl.gz' if url_descarga.endswith('.jsonl.gz') else '.json'
    ruta = carpeta / f'scryfall_default_cards_{date.today():%Y%m%d}{extension}'

    
    if ruta.exists():
        return ruta                                                  # ya descargado hoy
    with requests.get(url_descarga, headers=_cabeceras(), stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(ruta, 'wb') as f:
            for trozo in r.iter_content(chunk_size=1024 * 1024):       # de 1 MB en 1 MB, sin llenar la RAM
                f.write(trozo)
    return ruta


def _decimal(valor):
    try:
        return Decimal(str(valor)) if valor is not None else None
    except InvalidOperation:
        return None


def _carta_desde_json(c: dict) -> Carta:
    return Carta(
        scryfall_id=c['id'],
        oracle_id=c.get('oracle_id'),
        nombre=c.get('name', '')[:300],
        set_codigo=c.get('set', ''),
        set_nombre=c.get('set_name', '')[:200],
        numero=c.get('collector_number', '')[:20],
        rareza=c.get('rarity', ''),
        idioma=c.get('lang', ''),
        fecha_salida=c.get('released_at'),
        datos=c,
    )


def _precio_desde_json(c: dict, fecha: date) -> Precio:
    p = c.get('prices') or {}
    return Precio(
        carta_id=c['id'], fecha=fecha, fuente='scryfall',
        eur=_decimal(p.get('eur')), eur_foil=_decimal(p.get('eur_foil')), eur_etched=_decimal(p.get('eur_etched')),
        usd=_decimal(p.get('usd')), usd_foil=_decimal(p.get('usd_foil')),
    )


def _guardar_lote(cartas, precios):
    # Cartas: si ya existe (mismo scryfall_id), se actualizan sus datos en vez de dar error
    Carta.objects.bulk_create(
        cartas, update_conflicts=True, unique_fields=['scryfall_id'],
        update_fields=['oracle_id', 'nombre', 'set_codigo', 'set_nombre', 'numero', 'rareza', 'idioma',
                       'fecha_salida', 'datos', 'actualizada'])
    # Precios: si ya hay precio de esa carta ese día, se actualiza 
    Precio.objects.bulk_create(
        precios, update_conflicts=True, unique_fields=['carta', 'fecha', 'fuente'],
        update_fields=['eur', 'eur_foil', 'eur_etched', 'usd', 'usd_foil'])

def _abrir(ruta):
    """Abre el archivo, descomprimiéndolo si viene en .gz."""
    with open(ruta, 'rb') as f:
        comprimido = f.read(2) == b'\x1f\x8b'          # así empiezan siempre los .gz
    return gzip.open(ruta, 'rb') if comprimido else open(ruta, 'rb')


def _leer_cartas(ruta):
    """Devuelve las cartas una a una, sea el formato viejo (lista JSON) o el nuevo (una por línea)."""
    with _abrir(ruta) as f:
        primero = f.read(1)
        while primero in b' \r\n\t':
            primero = f.read(1)
        f.seek(0)
        if primero == b'[':
            yield from ijson.items(f, 'item', use_float=True)
        else:
            for linea in f:
                linea = linea.strip()
                if linea:
                    yield json.loads(linea)

def volcar_bulk(ruta: Path, fecha: date = None, aviso=print) -> dict:
    """Lee el JSON de Scryfall carta a carta (streaming) y lo guarda en la base de datos por lotes."""
    fecha = fecha or date.today()
    cartas, precios = [], []
    total = con_precio = 0
    for c in _leer_cartas(ruta):
        cartas.append(_carta_desde_json(c))
        if any((c.get('prices') or {}).get(k) for k in ('eur', 'eur_foil', 'eur_etched', 'usd', 'usd_foil')):
            precios.append(_precio_desde_json(c, fecha))
            con_precio += 1
        total += 1
        if len(cartas) >= TAMANO_LOTE:
            _guardar_lote(cartas, precios)
            cartas, precios = [], []
            if total % 20000 == 0:
                aviso(f'  {total:,} cartas procesadas...')
    if cartas:
        _guardar_lote(cartas, precios)
    return {'cartas': total, 'con_precio': con_precio, 'fecha': fecha}


def actualizar_diario(archivo: Path = None, borrar_archivo=True, aviso=print) -> dict:
    """Todo el proceso diario: descargar (o usar un archivo ya descargado) y volcar a la base de datos."""
    ruta = Path(archivo) if archivo else descargar_bulk()
    aviso(f'Leyendo {ruta.name}...')
    resumen = volcar_bulk(ruta, aviso=aviso)
    if borrar_archivo and not archivo:
        ruta.unlink(missing_ok=True)                           # el JSON ya está en la base de datos
    return resumen
