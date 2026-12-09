"""
EL COMITÉ: LightGBM y la red neuronal (LSTM v2) votan juntos. ¿Gana a los dos por separado?

    python -m algoritmo.comite        (después de entrenar --movimientos y --lstm-contexto)

No reentrena nada: carga los dos modelos guardados y los examina con EXACTAMENTE el mismo examen
(mismas series, mismos días). Para que nadie juegue con ventaja, el examen se parte en dos:
  - 1.ª mitad de los días: se aprende la calibración de cada modelo (su "12 %" -> el % real)
  - 2.ª mitad: se comparan LightGBM, la red y el comité (la media de las dos probabilidades calibradas)
El que gane en la 2.ª mitad es el que usa la web. Se guarda en model/production/comite.joblib,
con las calibraciones aprendidas ya con todo el examen.
"""
import os

os.environ.setdefault('KERAS_BACKEND', 'torch')   # siempre ANTES de importar keras

import gc

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import calibrar, config, datos, features
from .modelos import movimientos


def _nota(y, p):
    orden = np.argsort(-p)
    top1 = orden[:max(1, len(y) // 100)]
    return {'auc': round(float(roc_auc_score(y, p)), 3), 'precision_top1_%': round(float(y[top1].mean() * 100), 1)}


def main():
    import keras
    print('1. Cargando datos y modelos...')
    cartas, precios = datos.cargar()
    todas = datos.construir_series(precios)
    del precios
    cartas = datos.cartas_por_serie(cartas, todas)
    series = datos.filtrar(todas, cartas)          # mismo filtro (y misma muestra) que al entrenar
    mov = joblib.load(config.CARPETA_MODELOS / 'movimientos.joblib')
    red = keras.models.load_model(config.CARPETA_EXPERIMENTOS / 'lstm_contexto.keras')
    esc = joblib.load(config.CARPETA_EXPERIMENTOS / 'lstm_contexto_escaladores.joblib')
    h, u = config.MOVIMIENTO_HORIZONTE, config.UMBRAL_MOVIMIENTO_API

    print('2. Pistas de cada día (las mismas para los dos modelos)...')
    anchas = features.features_de_series(series)
    anchas.update(features.features_de_contexto(series, todas, cartas))
    del todas; gc.collect()
    n = len(series)
    origen = n - config.DIAS_TEST - 1
    posiciones = list(range(origen, n - h))            # los días del examen cuyo futuro se conoce
    fechas = series.index[posiciones]

    print('3. LightGBM en el examen...')
    sub = {k: v.loc[fechas] for k, v in anchas.items()}
    sub.update({k: v.loc[fechas] for k, v in features.objetivos(series).items()})
    tabla = features.a_largo(sub)
    tabla.index.names = ['fecha', 'scryfall_id']
    tabla = tabla.reset_index()
    tabla['dia_semana'] = tabla['fecha'].dt.dayofweek.astype('int8')
    fijos = features.datos_fijos(cartas[cartas['scryfall_id'].isin(series.columns)], series.index.max())
    tabla = tabla.merge(fijos, left_on='scryfall_id', right_index=True, how='left')
    del sub; gc.collect()

    print('4. Red neuronal (LSTM v2) en el examen...')
    from .modelos import lstm
    prob_red, _, pos = lstm.probabilidades_contexto(red, esc, series, anchas, fijos, posiciones)
    red_df = pd.DataFrame({'fecha': series.index[pos], 'scryfall_id': np.tile(series.columns, len(posiciones)),
                           'red_sube': prob_red[:, 0], 'red_baja': prob_red[:, 1]})
    tabla = tabla.merge(red_df, on=['fecha', 'scryfall_id'], how='inner')

    print('5. Comparación (calibración con la 1.ª mitad de los días, nota con la 2.ª)...\n')
    m = calibrar.mitades(tabla['fecha'])
    filas, comite = [], {'umbral': u, 'horizonte': h}
    for direccion in ('sube', 'baja'):
        y = movimientos.etiqueta(tabla, direccion, u).to_numpy()
        if (direccion, u) not in mov['modelos'] or not (0 < y[~m].mean() < 1):
            print(f'  {direccion}: sin modelo o sin casos en el examen, se salta')
            continue
        p_lgbm = mov['modelos'][(direccion, u)].predict_proba(tabla[mov['columnas']])[:, 1]
        p_red = tabla[f'red_{direccion}'].to_numpy()
        cal_l, cal_r = calibrar.ajustar(p_lgbm[m], y[m]), calibrar.ajustar(p_red[m], y[m])
        candidatos = {
            'lightgbm': calibrar.aplicar(cal_l, p_lgbm[~m]),
            'red (lstm v2)': calibrar.aplicar(cal_r, p_red[~m]),
            'comité (media)': (calibrar.aplicar(cal_l, p_lgbm[~m]) + calibrar.aplicar(cal_r, p_red[~m])) / 2,
        }
        for nombre, p in candidatos.items():
            filas.append({'direccion': direccion, 'modelo': nombre, 'casos': int((~m).sum()),
                          'pasa_de_verdad_%': round(float(y[~m].mean() * 100), 2), **_nota(y[~m], p)})
        notas = {k: roc_auc_score(y[~m], p) for k, p in candidatos.items()}
        ganador = max(notas, key=notas.get)
        # para la web: calibraciones aprendidas con TODO el examen
        comite[direccion] = {'ganador': ganador,
                             'cal_lightgbm': calibrar.ajustar(p_lgbm, y), 'cal_red': calibrar.ajustar(p_red, y)}
        print(f'  {direccion}: ¿la calibración funciona? (LightGBM, aprendida en la 1.ª mitad, mirada en la 2.ª)')
        tramos, sin = calibrar.comprobar(p_lgbm, y, tabla['fecha'])
        print(tramos.to_string()); print(sin.to_string(index=False)); print()

    res = pd.DataFrame(filas).set_index(['direccion', 'modelo'])
    print(f'=== COMITÉ: subir / bajar más de un {u:.0%} en {h} días (2.ª mitad del examen) ===')
    print(res.to_string())
    for d in ('sube', 'baja'):
        if d in comite:
            print(f'  {d}: gana {comite[d]["ganador"]}')
    joblib.dump(comite, config.CARPETA_MODELOS / 'comite.joblib')
    res.to_csv(config.CARPETA_MODELOS / 'resultados_comite.csv')
    print(f'\nGuardado en {config.CARPETA_MODELOS / "comite.joblib"}')


if __name__ == '__main__':
    main()
