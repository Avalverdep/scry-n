"""
De la tabla Carta (con su JSON de Scryfall) a la tabla de datos que entiende el algoritmo.

La usan DOS sitios y por eso vive aquí, una sola vez:
  - exportar_dataset: para TODAS las cartas -> cartas.parquet (con lo que se entrena)
  - la web: para la carta que se consulta -> datos_carta de predecir()
Si cada uno lo calculara a su manera, el modelo vería en la web datos distintos a los del entrenamiento.
"""
import json

import pandas as pd
from django.db.models import Count
from django.db.models.fields.json import KT

from cartas.models import Carta

FORMATOS = ['standard', 'pioneer', 'modern', 'legacy', 'vintage', 'commander', 'pauper']

CAMPOS_JSON = {
    'cmc': KT('datos__cmc'),
    'tipo': KT('datos__type_line'),
    'edhrec_rank': KT('datos__edhrec_rank'),
    'reservada': KT('datos__reserved'),
    'reimpresion': KT('datos__reprint'),
    'game_changer': KT('datos__game_changer'),
    'promo': KT('datos__promo'),
    'digital': KT('datos__digital'),
    # Ediciones especiales y tipo de colección
    'set_tipo': KT('datos__set_type'),
    'borde': KT('datos__border_color'),
    'arte_completo': KT('datos__full_art'),
    'sin_texto': KT('datos__textless'),
    'sello': KT('datos__security_stamp'),       # 'triangle' = Universes Beyond
    'efectos_marco': KT('datos__frame_effects'),  # lista: showcase, extendedart, etched...
    'tipos_promo': KT('datos__promo_types'),      # lista: serialized, galaxyfoil, surgefoil...
    'acabados': KT('datos__finishes'),            # lista: nonfoil, foil, etched
    # Lo que HACE la carta (para saber a qué tipo de mazo sirve)
    'texto': KT('datos__oracle_text'),
    'texto_cara1': KT('datos__card_faces__0__oracle_text'),   # cartas de dos caras: el texto va por cara
    'texto_cara2': KT('datos__card_faces__1__oracle_text'),
    'palabras_clave': KT('datos__keywords'),
    **{f'legal_{f}': KT(f'datos__legalities__{f}') for f in FORMATOS},
}


def _lista_a_texto(valor):
    """Scryfall guarda algunas cosas como listas (["showcase", "legendary"]); las pasamos a "showcase,legendary"."""
    if valor is None or valor != valor:
        return ''
    if isinstance(valor, (list, tuple)):
        return ','.join(map(str, valor))
    try:
        lista = json.loads(valor)
        return ','.join(map(str, lista)) if isinstance(lista, list) else str(lista)
    except (TypeError, ValueError):
        return str(valor)


def tabla_cartas(consulta=None):
    """Consulta de Carta (por defecto, todas) -> DataFrame con las columnas de cartas.parquet."""
    todas = consulta is None
    consulta = Carta.objects.all() if todas else consulta
    cartas = pd.DataFrame(consulta.annotate(**CAMPOS_JSON).values(
        'scryfall_id', 'oracle_id', 'nombre', 'set_codigo', 'set_nombre', 'rareza', 'idioma',
        'fecha_salida', *CAMPOS_JSON))
    if cartas.empty:
        return cartas

    cartas['scryfall_id'] = cartas['scryfall_id'].astype(str)
    # algunas cartas (las reversibles) no traen oracle_id: usamos su propio id para no juntarlas todas
    sin_oracle = cartas['oracle_id'].isna()
    cartas['oracle_id'] = cartas['oracle_id'].astype('object').where(~sin_oracle, cartas['scryfall_id']).astype(str)
    # Oferta: cuántas impresiones existen de la misma carta, contadas en TODA la base de datos
    if todas:
        cartas['n_impresiones'] = cartas.groupby('oracle_id')['scryfall_id'].transform('count')
    else:
        oracles = list(cartas.loc[~sin_oracle, 'oracle_id'].unique())
        n_por_oracle = {str(f['oracle_id']): f['n'] for f in Carta.objects.filter(oracle_id__in=oracles)
                        .values('oracle_id').annotate(n=Count('scryfall_id')).order_by()}
        cartas['n_impresiones'] = cartas['oracle_id'].map(n_por_oracle).fillna(1).astype(int)

    cartas['cmc'] = pd.to_numeric(cartas['cmc'], errors='coerce')
    cartas['edhrec_rank'] = pd.to_numeric(cartas['edhrec_rank'], errors='coerce')
    for c in ['reservada', 'reimpresion', 'game_changer', 'promo', 'digital', 'arte_completo', 'sin_texto']:
        cartas[c] = cartas[c].astype(str).str.lower().isin(['true', '1']).astype('int8')
    for f in FORMATOS:
        cartas[f'legal_{f}'] = (cartas[f'legal_{f}'] == 'legal').astype('int8')
    cartas['n_formatos_legales'] = cartas[[f'legal_{f}' for f in FORMATOS]].sum(axis=1)
    for c in ['efectos_marco', 'tipos_promo', 'acabados', 'palabras_clave']:   # listas JSON -> "a,b,c"
        cartas[c] = cartas[c].apply(_lista_a_texto)
    cartas['texto'] = (cartas['texto'].fillna('') + ' ' + cartas['texto_cara1'].fillna('') + ' '
                       + cartas['texto_cara2'].fillna('')).str.strip().str.lower()
    cartas = cartas.drop(columns=['texto_cara1', 'texto_cara2'])
    cartas['fecha_salida'] = pd.to_datetime(cartas['fecha_salida'])
    return cartas
