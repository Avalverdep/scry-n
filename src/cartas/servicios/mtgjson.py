"""
Carga inicial del histórico de precios (unos 90 días) desde MTGJSON, precios de Cardmarket en euros.
Se ejecuta UNA vez (`python manage.py cargar_historico`); a partir de ahí el histórico crece con Scryfall cada día.

Archivos (se descargan solos con --descargar, o los bajas tú de https://mtgjson.com/downloads/all-files/):
  - AllIdentifiers.json.gz : para traducir el uuid de MTGJSON al scryfall_id de nuestra tabla Carta
  - AllPrices.json.gz      : ~90 días de precios de todas las cartas
"""
import gzip
from datetime import date
from decimal import Decimal
from pathlib import Path

import ijson
import requests
from django.conf import settings

from cartas.models import Carta, CartaColeccion, Precio

URL_BASE = 'https://mtgjson.com/api/v5/'
TAMANO_LOTE = 5000


def descargar(nombre: str, carpeta: Path = None) -> Path:
    carpeta = Path(carpeta or settings.CARPETA_DESCARGAS)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / nombre
    if not ruta.exists():
        with requests.get(URL_BASE + nombre, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(ruta, 'wb') as f:
                for trozo in r.iter_content(chunk_size=1024 * 1024):
                    f.write(trozo)
    return ruta


def _abrir(ruta: Path):
    return gzip.open(ruta, 'rb') if str(ruta).endswith('.gz') else open(ruta, 'rb')


def mapa_uuid_a_scryfall(ruta_identificadores: Path, ids_validos: set) -> dict:
    """uuid de MTGJSON -> scryfall_id, solo para las cartas que tenemos en la tabla Carta."""
    mapa = {}
    with _abrir(ruta_identificadores) as f:
        for uuid, carta in ijson.kvitems(f, 'data'):
            scryfall_id = (carta.get('identifiers') or {}).get('scryfallId')
            if scryfall_id in ids_validos:
                mapa[uuid] = scryfall_id
    return mapa


def cargar_historico(ruta_precios: Path, ruta_identificadores: Path, solo_coleccion=False, aviso=print) -> dict:
    if solo_coleccion:
        ids_validos = {str(i) for i in CartaColeccion.objects.values_list('carta_id', flat=True)}
    else:
        ids_validos = {str(i) for i in Carta.objects.values_list('scryfall_id', flat=True)}
    if not ids_validos:
        raise RuntimeError('La tabla Carta está vacía: ejecuta antes `python manage.py actualizar_diario`.')

    aviso(f'Traduciendo identificadores de MTGJSON ({len(ids_validos):,} cartas)...')
    mapa = mapa_uuid_a_scryfall(ruta_identificadores, ids_validos)
    aviso(f'  {len(mapa):,} uuid de MTGJSON encontrados')

    aviso('Leyendo precios (tarda unos minutos)...')
    filas = {}                                    # (scryfall_id, fecha) -> {'eur': .., 'eur_foil': .., 'eur_etched': ..}
    guardadas = 0
    with _abrir(ruta_precios) as f:
        for uuid, formatos in ijson.kvitems(f, 'data'):
            scryfall_id = mapa.get(uuid)
            if scryfall_id is None:
                continue
            retail = ((formatos.get('paper') or {}).get('cardmarket') or {}).get('retail') or {}
            for acabado, campo in (('normal', 'eur'), ('foil', 'eur_foil'), ('etched', 'eur_etched')):
                for dia, precio in (retail.get(acabado) or {}).items():
                    filas.setdefault((scryfall_id, dia), {})[campo] = Decimal(str(precio))
            if len(filas) >= TAMANO_LOTE:
                guardadas += _guardar(filas)
                filas = {}
    if filas:
        guardadas += _guardar(filas)
    return {'filas_precio': guardadas, 'cartas': len(set(mapa.values()))}


def _guardar(filas: dict) -> int:
    objetos = [Precio(carta_id=sid, fecha=date.fromisoformat(dia), fuente='mtgjson', **valores)
               for (sid, dia), valores in filas.items()]
    Precio.objects.bulk_create(objetos, update_conflicts=True, unique_fields=['carta', 'fecha', 'fuente'],
                               update_fields=['eur', 'eur_foil', 'eur_etched'])
    return len(objetos)
