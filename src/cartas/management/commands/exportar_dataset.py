"""
python manage.py exportar_dataset
  -> data/exportados/cartas.parquet   (una fila por carta: rareza, demanda, legalidades...)
  -> data/exportados/precios.parquet  (una fila por carta y día: la serie temporal)
El algoritmo solo lee estos dos archivos: no necesita Django ni la base de datos.
"""
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from django.conf import settings
from django.core.management.base import BaseCommand

from cartas.models import Precio
from cartas.servicios.dataset import tabla_cartas

class Command(BaseCommand):
    help = 'Exporta cartas y series de precios a Parquet para entrenar el algoritmo'

    def add_arguments(self, parser):
        parser.add_argument('--carpeta', default=str(settings.BASE_DIR / 'data' / 'exportados'))

    def handle(self, *args, **o):
        carpeta = Path(o['carpeta'])
        carpeta.mkdir(parents=True, exist_ok=True)

        # ---------- 1. Cartas (la misma función que usa la web: así el modelo ve los mismos datos en los dos sitios)
        self.stdout.write('Exportando cartas...')
        cartas = tabla_cartas()
        cartas.to_parquet(carpeta / 'cartas.parquet', index=False)
        self.stdout.write(f'  {len(cartas):,} cartas -> cartas.parquet')

        # ---------- 2. Precios, por trozos para no llenar la RAM
        self.stdout.write('Exportando precios (millones de filas, tarda un poco)...')
        consulta = (Precio.objects.exclude(eur__isnull=True, eur_foil__isnull=True, eur_etched__isnull=True)
                    .values_list('carta_id', 'fecha', 'fuente', 'eur', 'eur_foil', 'eur_etched')
                    .order_by())
        esquema = pa.schema([('scryfall_id', pa.string()), ('fecha', pa.date32()), ('fuente', pa.string()),
                             ('eur', pa.float64()), ('eur_foil', pa.float64()), ('eur_etched', pa.float64())])
        total, trozo = 0, []
        with pq.ParquetWriter(carpeta / 'precios.parquet', esquema) as escritor:
            for fila in consulta.iterator(chunk_size=100_000):
                trozo.append(fila)
                if len(trozo) >= 500_000:
                    total += self._escribir(escritor, trozo, esquema)
                    trozo = []
                    self.stdout.write(f'  {total:,} filas...')
            if trozo:
                total += self._escribir(escritor, trozo, esquema)
        self.stdout.write(self.style.SUCCESS(f'Hecho: {total:,} precios -> precios.parquet'))

    @staticmethod
    def _escribir(escritor, filas, esquema):
        df = pd.DataFrame(filas, columns=['scryfall_id', 'fecha', 'fuente', 'eur', 'eur_foil', 'eur_etched'])
        df['scryfall_id'] = df['scryfall_id'].astype(str)
        for col in ['eur', 'eur_foil', 'eur_etched']:          # normal, foil y etched (premium)
            df[col] = pd.to_numeric(df[col], errors='coerce')
        escritor.write_table(pa.Table.from_pandas(df, schema=esquema, preserve_index=False))
        return len(df)
