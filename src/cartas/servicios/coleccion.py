"""Importa tu colección de ManaBox (CSV) a la tabla CartaColeccion, enlazando cada fila con su Carta."""
from decimal import Decimal

import pandas as pd

from cartas.models import Carta, CartaColeccion

# Admite el CSV con columnas en castellano (coleccion_magic_limpia.csv) o el original de ManaBox en inglés
COLUMNAS_MANABOX = {'Scryfall ID': 'Scryfall_ID', 'Foil': 'Acabado', 'Quantity': 'Cantidad',
                    'Purchase price': 'Precio_EUR', 'Condition': 'Estado', 'Language': 'Idioma'}


def importar_coleccion(ruta_csv, reemplazar=False, aviso=print) -> dict:
    df = pd.read_csv(ruta_csv).rename(columns=COLUMNAS_MANABOX)
    if 'Caja' not in df.columns:
        df['Caja'] = 'Sin caja'

    existentes = {str(i) for i in Carta.objects.filter(scryfall_id__in=df['Scryfall_ID'].dropna().unique())
                                              .values_list('scryfall_id', flat=True)}
    faltan = df[~df['Scryfall_ID'].astype(str).isin(existentes)]
    if len(faltan):
        aviso(f'Aviso: {len(faltan)} filas con cartas que no están en la tabla Carta (se saltan). '
              f'¿Has ejecutado antes actualizar_diario?')

    if reemplazar:
        CartaColeccion.objects.all().delete()

    nuevas = []
    for fila in df[df['Scryfall_ID'].astype(str).isin(existentes)].itertuples(index=False):
        f = fila._asdict()
        precio = f.get('Precio_EUR')
        nuevas.append(CartaColeccion(
            carta_id=f['Scryfall_ID'], caja=str(f.get('Caja', '')),
            acabado=str(f.get('Acabado', 'normal')), cantidad=int(f.get('Cantidad', 1) or 1),
            precio_compra=Decimal(str(precio)) if pd.notna(precio) else None,
            estado=str(f.get('Estado', '') or ''), idioma=str(f.get('Idioma', '') or '')[:5],
            fecha_alta=pd.to_datetime(f.get('Fecha_alta')).date() if pd.notna(f.get('Fecha_alta')) else None,
        ))
    CartaColeccion.objects.bulk_create(nuevas, batch_size=2000)
    return {'importadas': len(nuevas), 'saltadas': len(faltan)}
