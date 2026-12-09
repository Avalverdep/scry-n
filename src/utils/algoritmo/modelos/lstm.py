"""
LSTM: red neuronal RECURRENTE con DOS entradas.

    últimos VENTANA días de precios ──► LSTM ─────────┐
                                                      ├──► Dense ──► 5 salidas (una por horizonte)
    datos fijos de la carta ──────────► Dense ────────┘

- La LSTM lee la serie día a día y va guardando una "memoria" (subidas, saltos, calma...).
- Los datos fijos (rareza, demanda en Commander, formatos, reimpresiones...) entran por la otra puerta.
- Las 5 salidas son los cambios previstos a 1, 2, 7, 10 y 20 días (en log), todas a la vez.

Igual que ARIMA, se entrena con todo menos los últimos DIAS_TEST días y se examina desde ese corte.
"""
import os

os.environ.setdefault('KERAS_BACKEND', 'torch')   # siempre ANTES de importar keras

import keras
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .. import config
from ..validacion import metricas

PASO = 3   # cada cuántos días se coge una ventana de entrenamiento (1 = todas; 3 = más rápido y casi igual)


# ---------------------------------------------------------------- la red
def construir_red(n_fijos, n_horizontes=len(config.HORIZONTES), ventana=config.VENTANA):
    entrada_serie = keras.Input(shape=(ventana, 1), name='serie')
    entrada_fijos = keras.Input(shape=(n_fijos,), name='fijos')

    x = keras.layers.LSTM(64, name='memoria')(entrada_serie)                    # lee los 30 días
    y = keras.layers.Dense(32, activation='relu', name='carta')(entrada_fijos)  # resume los datos fijos

    juntos = keras.layers.Concatenate()([x, y])
    juntos = keras.layers.Dense(64, activation='relu')(juntos)
    juntos = keras.layers.Dropout(0.2)(juntos)
    salida = keras.layers.Dense(n_horizontes, name='cambios')(juntos)          # sin activación: regresión

    red = keras.Model(inputs=[entrada_serie, entrada_fijos], outputs=salida)
    # Huber en vez de MSE: se parece al MSE con errores pequeños, pero no se vuelve loco con los saltos gordos
    red.compile(optimizer=keras.optimizers.Adam(1e-3), loss=keras.losses.Huber(delta=0.1), metrics=['mae'])
    return red


# ---------------------------------------------------------------- de series a ventanas
def _ventana(log_serie, t, ventana):
    """Los 'ventana' días que acaban en t, relativos al precio de t (así todas las cartas en la misma escala)."""
    return log_serie[t - ventana + 1: t + 1] - log_serie[t]


def preparar_entrenamiento(series, fijos, ventana=config.VENTANA, horizontes=config.HORIZONTES):
    """
    series: DataFrame ancho (filas = fechas, columnas = cartas, precios en €, sin huecos).
    fijos:  DataFrame numérico, índice = carta, columnas = datos fijos (sale de features.datos_fijos).
    Devuelve X_serie (n, ventana, 1), X_fijos (n, k), Y (n, n_horizontes), solo con días ANTERIORES al corte.
    """
    corte = len(series) - config.DIAS_TEST
    h_max = max(horizontes)
    X_s, X_f, Y = [], [], []
    for carta in series.columns:
        if carta not in fijos.index:
            continue
        log_serie = np.log(series[carta].to_numpy(dtype=float))
        # t + h_max tiene que caer ANTES del corte: el objetivo no puede mirar el periodo de test
        for t in range(ventana - 1, corte - 1 - h_max, PASO):
            X_s.append(_ventana(log_serie, t, ventana))
            X_f.append(fijos.loc[carta].to_numpy(dtype=float))
            Y.append([log_serie[t + h] - log_serie[t] for h in horizontes])
    return (np.array(X_s, dtype='float32')[..., None], np.array(X_f, dtype='float32'),
            np.array(Y, dtype='float32'))


def preparar_examen(series, fijos, ventana=config.VENTANA, horizontes=config.HORIZONTES):
    """Una ventana por carta, la que acaba justo en el corte, con lo que pasó de verdad después."""
    corte = len(series) - config.DIAS_TEST
    t = corte - 1
    X_s, X_f, Y, hoy, cartas = [], [], [], [], []
    for carta in series.columns:
        if carta not in fijos.index:
            continue
        log_serie = np.log(series[carta].to_numpy(dtype=float))
        X_s.append(_ventana(log_serie, t, ventana))
        X_f.append(fijos.loc[carta].to_numpy(dtype=float))
        Y.append([log_serie[t + h] - log_serie[t] for h in horizontes])
        hoy.append(np.exp(log_serie[t]))
        cartas.append(carta)
    return (np.array(X_s, dtype='float32')[..., None], np.array(X_f, dtype='float32'),
            np.array(Y, dtype='float32'), np.array(hoy), cartas)


# ---------------------------------------------------------------- entrenar, evaluar, predecir
def entrenar(series, fijos, epochs=50, batch_size=512):
    """Devuelve (red, escalador_fijos, historial)."""
    X_s, X_f, Y = preparar_entrenamiento(series, fijos)
    print(f'  LSTM: {len(Y):,} ventanas de entrenamiento')

    escalador = StandardScaler()            # los datos fijos se estandarizan; la serie ya va en escala relativa
    X_f = escalador.fit_transform(X_f).astype('float32')

    red = construir_red(n_fijos=X_f.shape[1])
    parar = keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    historial = red.fit([X_s, X_f], Y, validation_split=0.15, epochs=epochs, batch_size=batch_size,
                        callbacks=[parar], shuffle=True, verbose=2)
    return red, escalador, historial


def evaluar(red, escalador, series, fijos, horizontes=config.HORIZONTES):
    """La misma tabla que arima.evaluar_muestra: LSTM contra ingenuo, por horizonte."""
    X_s, X_f, Y, hoy, _ = preparar_examen(series, fijos)
    pred = red.predict([X_s, escalador.transform(X_f).astype('float32')], verbose=0)
    filas = []
    for i, h in enumerate(horizontes):
        m_lstm = metricas(Y[:, i], pred[:, i], hoy)
        m_ing = metricas(Y[:, i], np.zeros(len(Y)), hoy)
        filas.append({'horizonte': h, 'cartas': len(Y),
                      **{f'lstm_{k}': v for k, v in m_lstm.items()},
                      **{f'ingenuo_{k}': v for k, v in m_ing.items()}})
    return pd.DataFrame(filas).set_index('horizonte')


def predecir_una(red, escalador, precios, fijos_carta, horizontes=config.HORIZONTES):
    """
    Para la API: precios = lista de los últimos días (al menos VENTANA), fijos_carta = lista de datos fijos
    en el mismo orden que en el entrenamiento. Devuelve {h: precio previsto en €}.
    """
    log_serie = np.log(np.asarray(precios, dtype=float))
    x_s = _ventana(log_serie, len(log_serie) - 1, config.VENTANA)[None, :, None].astype('float32')
    x_f = escalador.transform(np.asarray(fijos_carta, dtype=float)[None, :]).astype('float32')
    cambios = red.predict([x_s, x_f], verbose=0)[0]
    hoy = float(precios[-1])
    return {h: round(hoy * float(np.exp(c)), 2) for h, c in zip(horizontes, cambios)}


# ================================================================ LA LSTM PARA EL DETECTOR DE MOVIMIENTOS
# La misma red de dos entradas, pero contestando a la pregunta que SÍ funcionó:
#   ¿subirá más de un X % en N días?  ¿bajará más de un X %?   -> 2 salidas con sigmoid (probabilidades)
def construir_red_movimientos(n_fijos, ventana=config.VENTANA):
    entrada_serie = keras.Input(shape=(ventana, 1), name='serie')
    entrada_fijos = keras.Input(shape=(n_fijos,), name='fijos')
    x = keras.layers.LSTM(64, name='memoria')(entrada_serie)
    y = keras.layers.Dense(32, activation='relu', name='carta')(entrada_fijos)
    juntos = keras.layers.Concatenate()([x, y])
    juntos = keras.layers.Dense(64, activation='relu')(juntos)
    juntos = keras.layers.Dropout(0.3)(juntos)
    salida = keras.layers.Dense(2, activation='sigmoid', name='sube_baja')(juntos)   # 2 probabilidades
    red = keras.Model(inputs=[entrada_serie, entrada_fijos], outputs=salida)
    red.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy',
                metrics=[keras.metrics.AUC(name='auc', multi_label=True)])
    return red


def _ventanas_movimiento(series, fijos, posiciones, h, umbral, ventana=config.VENTANA):
    X_s, X_f, Y = [], [], []
    for carta in series.columns:
        if carta not in fijos.index:
            continue
        log_serie = np.log(series[carta].to_numpy(dtype=float))
        f = fijos.loc[carta].to_numpy(dtype=float)
        for t in posiciones:
            if t + h >= len(log_serie):
                continue
            cambio = np.exp(log_serie[t + h] - log_serie[t]) - 1
            X_s.append(_ventana(log_serie, t, ventana))
            X_f.append(f)
            Y.append([cambio >= umbral, cambio <= -umbral])
    return (np.array(X_s, dtype='float32')[..., None], np.array(X_f, dtype='float32'),
            np.array(Y, dtype='float32'))


def entrenar_movimientos(series, fijos, umbral=None, h=None, epochs=40, batch_size=1024):
    """
    Mismo examen que el detector de movimientos de LightGBM:
      entrenamiento = días cuyo futuro (t + h) ya se conocía en el origen
      examen        = todos los días desde el origen cuyo futuro se conoce
    Devuelve (red, escalador, tabla de resultados por dirección).
    """
    from sklearn.metrics import roc_auc_score
    umbral = config.UMBRAL_MOVIMIENTO_API if umbral is None else umbral
    h = config.MOVIMIENTO_HORIZONTE if h is None else h
    n = len(series)
    origen = n - config.DIAS_TEST - 1                               # misma posición que validacion.fecha_origen
    pos_train = range(config.VENTANA - 1, origen - h + 1, PASO)
    pos_test = range(origen, n - h)

    X_s, X_f, Y = _ventanas_movimiento(series, fijos, pos_train, h, umbral)
    Xt_s, Xt_f, Yt = _ventanas_movimiento(series, fijos, pos_test, h, umbral)
    print(f'  LSTM movimientos: {len(Y):,} ventanas de entrenamiento | {len(Yt):,} de examen')

    escalador = StandardScaler()
    X_f = escalador.fit_transform(X_f).astype('float32')
    Xt_f = escalador.transform(Xt_f).astype('float32')

    red = construir_red_movimientos(n_fijos=X_f.shape[1])
    parar = keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=5, restore_best_weights=True)
    red.fit([X_s, X_f], Y, validation_split=0.15, epochs=epochs, batch_size=batch_size,
            callbacks=[parar], shuffle=True, verbose=2)

    prob = red.predict([Xt_s, Xt_f], verbose=0, batch_size=4096)
    filas = []
    for i, direccion in enumerate(['sube', 'baja']):
        y, p = Yt[:, i], prob[:, i]
        orden = np.argsort(-p)
        top1 = orden[:max(1, len(y) // 100)]
        filas.append({'umbral': f'{umbral:.0%}', 'direccion': direccion, 'modelo': 'lstm',
                      'pasa_de_verdad_%': round(float(y.mean() * 100), 2),
                      'auc': round(float(roc_auc_score(y, p)), 3) if 0 < y.mean() < 1 else np.nan,
                      'precision_top1_%': round(float(y[top1].mean() * 100), 1)})
    return red, escalador, pd.DataFrame(filas).set_index(['umbral', 'direccion', 'modelo'])


# ================================================================ LSTM v2: LAS MISMAS PISTAS QUE LIGHTGBM
# La LSTM de arriba solo ve la línea del precio. Esta ve, CADA UNO de los últimos días, todo lo que ve
# LightGBM: impulso, volatilidad, tendencia, hermanas, gemela foil/normal, set, tipo de mazo, tribu y
# mercado. Así la comparación red neuronal vs LightGBM es de igual a igual.
#
#   cada día: [precio relativo, cambio_7d, volatilidad, hermanas, gemela, set, tribu, mercado...]  (≈31 canales)
#   últimos VENTANA_CONTEXTO días ──► LSTM ──┐
#   datos fijos + nivel de precio ──► Dense ─┴──► Dense ──► 2 probabilidades (sube / baja)
#
# Ventana de 14 días (no 30): las propias pistas ya resumen el último mes (cambio_30d, pendiente_30d...).
VENTANA_CONTEXTO = 14


def construir_red_contexto(n_canales, n_fijos, ventana=VENTANA_CONTEXTO):
    entrada_serie = keras.Input(shape=(ventana, n_canales), name='dias')
    entrada_fijos = keras.Input(shape=(n_fijos,), name='fijos')
    x = keras.layers.LSTM(64, name='memoria')(entrada_serie)
    y = keras.layers.Dense(32, activation='relu', name='carta')(entrada_fijos)
    juntos = keras.layers.Concatenate()([x, y])
    juntos = keras.layers.Dense(64, activation='relu')(juntos)
    juntos = keras.layers.Dropout(0.3)(juntos)
    salida = keras.layers.Dense(2, activation='sigmoid', name='sube_baja')(juntos)
    red = keras.Model(inputs=[entrada_serie, entrada_fijos], outputs=salida)
    red.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy',
                metrics=[keras.metrics.AUC(name='auc', multi_label=True)])
    return red


def _cubo_de_pistas(series, todas, cartas):
    """Todas las pistas que cambian con el tiempo, en un cubo (días, series, canales), estandarizado."""
    from .. import features
    anchas = features.features_de_series(series)
    anchas.pop('log_precio')                                # el nivel no es comparable entre cartas: va a los fijos
    anchas.update(features.features_de_contexto(series, todas, cartas))
    nombres = list(anchas)
    cubo = np.stack([anchas[n].reindex(columns=series.columns).to_numpy(dtype='float32') for n in nombres], axis=-1)
    del anchas
    return cubo, nombres


def _etiquetas(log, t, h, umbral):
    cambio = np.exp(log[t + h] - log[t]) - 1
    return np.stack([cambio >= umbral, cambio <= -umbral], axis=1).astype('float32')


def _lote(cubo, log, fijos_np, escalador, escala_precio, t, w, h, umbral):
    """Las ventanas de todas las series que acaban en el día t: (series, w, canales + 1), fijos y etiquetas."""
    dias = cubo[t - w + 1: t + 1].transpose(1, 0, 2)
    precio = ((log[t - w + 1: t + 1] - log[t]) / escala_precio).T[..., None]
    x_s = np.concatenate([precio, dias], axis=2)
    x_f = escalador.transform(np.hstack([fijos_np, log[t][:, None]])).astype('float32')
    y = _etiquetas(log, t, h, umbral) if t + h < len(log) else None
    return x_s.astype('float32'), x_f, y


def probabilidades_contexto(red, esc, series, anchas, fijos, posiciones, h=None, umbral=None):
    """
    Con la v2 YA ENTRENADA: probabilidades (sube, baja) de todas las series en los días 'posiciones'.
    anchas: las pistas día a día (features_de_series + features_de_contexto), como al entrenar.
    Devuelve (prob, etiquetas, posicion de cada fila), en el orden de series.columns dentro de cada día.
    """
    h = config.MOVIMIENTO_HORIZONTE if h is None else h
    umbral = config.UMBRAL_MOVIMIENTO_API if umbral is None else umbral
    w = esc['ventana']
    cubo = np.stack([anchas[n].reindex(columns=series.columns).to_numpy(dtype='float32') for n in esc['canales']], axis=-1)
    cubo = np.clip(np.nan_to_num((cubo - esc['media']) / esc['desv']), -5, 5).astype('float32')
    log = np.log(series.to_numpy(dtype='float32'))
    fijos_np = fijos.loc[series.columns, esc['columnas_fijos']].to_numpy(dtype='float32')
    probs, reales, cual = [], [], []
    for t in posiciones:
        x_s, x_f, y = _lote(cubo, log, fijos_np, esc['fijos'], esc['escala_precio'], t, w, h, umbral)
        probs.append(red.predict([x_s, x_f], verbose=0, batch_size=4096)); reales.append(y)
        cual.append(np.full(series.shape[1], t))
    return np.concatenate(probs), np.concatenate(reales), np.concatenate(cual)


def entrenar_movimientos_contexto(series, todas, cartas, fijos, umbral=None, h=None, epochs=40, batch_size=1024):
    """
    El mismo examen que LightGBM (mismos días, mismas cartas, mismo umbral) con la LSTM v2.
    Devuelve (red, escaladores, tabla de resultados).
    """
    from .movimientos import evaluar
    umbral = config.UMBRAL_MOVIMIENTO_API if umbral is None else umbral
    h = config.MOVIMIENTO_HORIZONTE if h is None else h
    w = VENTANA_CONTEXTO
    series = series[[c for c in series.columns if c in fijos.index]]
    n = len(series)
    origen = n - config.DIAS_TEST - 1                     # misma posición que validacion.fecha_origen
    primero = max(30, w - 1)    # mismos días que LightGBM (empieza el día 30, cuando existe cambio_30d); lo que
                                # aún no existe en los primeros días de la ventana va a 0 (= la media)
    pos_train = list(range(primero, origen - h + 1))      # su futuro (t + h) ya se conocía en el origen
    pos_test = list(range(origen, n - h))

    print('  Preparando el cubo de pistas (días x series x canales)...')
    cubo, canales = _cubo_de_pistas(series, todas, cartas)
    log = np.log(series.to_numpy(dtype='float32'))
    # estandarizar cada canal con los días de ENTRENAMIENTO (sin mirar el examen) y recortar los extremos
    media = np.nanmean(cubo[:origen], axis=(0, 1))
    desv = np.nanstd(cubo[:origen], axis=(0, 1)) + 1e-6
    cubo = np.clip(np.nan_to_num((cubo - media) / desv), -5, 5).astype('float32')
    escala_precio = float(np.nanstd(log[w:origen] - log[:origen - w])) + 1e-6

    fijos_np = fijos.loc[series.columns].to_numpy(dtype='float32')     # mismo orden que columnas_fijos
    escalador = StandardScaler().fit(np.hstack([fijos_np, log[origen][:, None]]))

    lote = lambda t: _lote(cubo, log, fijos_np, escalador, escala_precio, t, w, h, umbral)

    # se reserva el espacio de una vez y se rellena día a día (sin listas intermedias: la mitad de memoria)
    S = series.shape[1]
    X_s = np.empty((len(pos_train) * S, w, cubo.shape[2] + 1), dtype='float32')
    X_f = np.empty((len(pos_train) * S, fijos_np.shape[1] + 1), dtype='float32')
    Y = np.empty((len(pos_train) * S, 2), dtype='float32')
    for k, t in enumerate(pos_train):
        X_s[k * S:(k + 1) * S], X_f[k * S:(k + 1) * S], Y[k * S:(k + 1) * S] = lote(t)
    print(f'  LSTM v2: {len(Y):,} ventanas de entrenamiento x {w} días x {X_s.shape[2]} canales '
          f'| examen: {len(pos_test) * series.shape[1]:,}')

    red = construir_red_contexto(n_canales=X_s.shape[2], n_fijos=X_f.shape[1])
    parar = keras.callbacks.EarlyStopping(monitor='val_auc', mode='max', patience=5, restore_best_weights=True)
    # validation_split coge el ÚLTIMO 15 %: como las ventanas van en orden de fecha, valida con los días más recientes
    historial = red.fit([X_s, X_f], Y, validation_split=0.15, epochs=epochs, batch_size=batch_size,
                        callbacks=[parar], shuffle=True, verbose=2).history
    del X_s, X_f, Y

    probs, reales = [], []
    for t in pos_test:                                    # el examen, día a día (no cabe todo de golpe en memoria)
        x_s, x_f, y = lote(t)
        probs.append(red.predict([x_s, x_f], verbose=0, batch_size=4096)); reales.append(y)
    prob, real = np.concatenate(probs), np.concatenate(reales)
    filas = [{'umbral': f'{umbral:.0%}', 'direccion': d, 'modelo': 'lstm + contexto', **evaluar(real[:, i], prob[:, i])}
             for i, d in enumerate(['sube', 'baja'])]
    escaladores = {'canales': canales, 'media': media, 'desv': desv, 'escala_precio': escala_precio,
                   'fijos': escalador, 'columnas_fijos': list(fijos.columns), 'ventana': w,
                   'historial': historial}          # la curva de entrenamiento (para las gráficas)
    return red, escaladores, pd.DataFrame(filas).set_index(['umbral', 'direccion', 'modelo'])
