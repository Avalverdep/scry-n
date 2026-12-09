import random
import pandas as pd
from algoritmo import config
from cartas.servicios.prediccion import ficha

ids = [i for i in pd.read_parquet(config.CARPETA_MODELOS / 'contexto.parquet').index if '|' not in i]
random.seed(1)
filas = []
for cid in random.sample(ids, 300):
    r = ficha(cid)['prediccion']
    if r and r.get('tipo') == 'precio':
        for h, v in r['predicciones'].items():
            filas.append({'h': h, 'cambio_%': (v['precio'] / r['hoy'] - 1) * 100,
                          'prob_subir': r['movimiento']['prob_subir'], 'prob_bajar': r['movimiento']['prob_bajar']})
df = pd.DataFrame(filas)
print(df.groupby('h')['cambio_%'].describe(percentiles=[.1, .5, .9]).round(2))
print('\n% de cartas que predice BAJAR (más de -0,5 %):')
print(df.groupby('h')['cambio_%'].apply(lambda s: round((s < -0.5).mean() * 100, 1)))
print('\n% de cartas que predice SUBIR (más de +0,5 %):')
print(df.groupby('h')['cambio_%'].apply(lambda s: round((s > 0.5).mean() * 100, 1)))
print('\nProbabilidades (7 días, más de un 20 %):')
print(df[df.h == 7][['prob_subir', 'prob_bajar']].describe().round(3))