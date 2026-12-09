"""
EL DIRECTOR DE ORQUESTA. Ejecuta todo en orden y saca la tabla comparativa.

    python -m algoritmo.entrenar                  (desde la carpeta ML_Andoni)
    python -m algoritmo.entrenar --arima --lstm   (añade los otros dos competidores)
    python -m algoritmo.entrenar --subidones      (entrena también el detector de subidones de cartas baratas)
    python -m algoritmo.entrenar --movimientos    (explora: ¿subirá / bajará más de un X %? en cartas de 0,50 € o más)
    python -m algoritmo.entrenar --movimientos --lstm-movimientos   (+ la red neuronal en esa misma pregunta)
    python -m algoritmo.entrenar --movimientos --lstm-contexto      (+ la red neuronal con LAS MISMAS pistas que LightGBM)
    python -m algoritmo.entrenar --sin-lightgbm --subidones --lstm-contexto   (sin repetir LightGBM: menos memoria y tiempo)
"""
import argparse
import gc
import time

import joblib
import numpy as np
import pandas as pd

from . import config, datos, features, validacion
from .modelos import lgbm


def _parte_lightgbm(series, todas, cartas, t0, con_arima, con_lstm, con_movimientos):
    print('3. Creando la tabla de features...')
    tabla = features.construir_tabla(series, cartas, todas)
    cols = features.columnas_x(tabla)
    guardar_contexto(series, todas, cartas)

    print('4. Separando por fecha...')
    train, test = validacion.separar_por_fecha(tabla)
    print(f'  Origen del examen: {test["fecha"].iloc[0]:%d-%m-%Y} | {len(test):,} cartas en el examen')
    hoy = np.exp(test['log_precio'].to_numpy())

    print('5. Ingenuo vs LightGBM, por horizonte...')
    resultados, modelos = [], {}
    for h in config.HORIZONTES:
        modelos[h] = lgbm.entrenar(train, cols, h)
        pred = lgbm.predecir(modelos[h], test, cols)
        real = test[f'objetivo_{h}'].to_numpy()
        dentro = np.mean((real >= pred[0.1]) & (real <= pred[0.9])) * 100      # % de veces que el real cae en el rango
        for nombre, p in [('ingenuo', np.zeros_like(real)), ('lightgbm', pred[0.5])]:
            resultados.append({'horizonte': h, 'modelo': nombre, **validacion.metricas(real, p, hoy),
                               'en_rango_%': dentro if nombre == 'lightgbm' else np.nan})
        print(f'  h={h:>2} listo ({time.time() - t0:,.0f} s)')

    if con_arima:
        print('6. ARIMA (muestra de 200 cartas)...')
        from .modelos import arima
        r = arima.evaluar_muestra(series, n_cartas=200)
        for h, fila in r.iterrows():
            # ARIMA va con 200 cartas: para que la comparación sea justa, el ingenuo con LAS MISMAS 200
            for prefijo, nombre in [('arima_', 'arima (200 cartas)'), ('ingenuo_', 'ingenuo (las mismas 200)')]:
                resultados.append({'horizonte': h, 'modelo': nombre,
                                   **{k.replace(prefijo, ''): v for k, v in fila.items() if k.startswith(prefijo)}})

    if con_lstm:
        print('7. LSTM...')
        from .modelos import lstm
        fijos = features.datos_fijos(cartas[cartas['scryfall_id'].isin(series.columns)], series.index.max())
        red, escalador, _ = lstm.entrenar(series, fijos)
        r = lstm.evaluar(red, escalador, series, fijos)
        for h, fila in r.iterrows():
            resultados.append({'horizonte': h, 'modelo': 'lstm',
                               **{k.replace('lstm_', ''): v for k, v in fila.items() if k.startswith('lstm_')}})
        config.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
        config.CARPETA_EXPERIMENTOS.mkdir(parents=True, exist_ok=True)
        red.save(config.CARPETA_EXPERIMENTOS / 'lstm.keras')
        joblib.dump(escalador, config.CARPETA_EXPERIMENTOS / 'lstm_escalador.joblib')

    tabla_res = pd.DataFrame(resultados).set_index(['horizonte', 'modelo']).sort_index()
    print('\n=== RESULTADOS (examen desde el origen) ===')
    print(tabla_res.round(2).to_string())

    print('\n=== QUÉ PESA MÁS (LightGBM, % de importancia) ===')
    imp = lgbm.importancias(modelos, cols)
    print(imp.head(15).to_string())

    config.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump({'modelos': modelos, 'columnas': cols, 'horizontes': config.HORIZONTES},
                config.CARPETA_MODELOS / 'lightgbm.joblib')
    tabla_res.to_csv(config.CARPETA_MODELOS / 'resultados.csv')
    imp.to_csv(config.CARPETA_MODELOS / 'importancias.csv')

    if con_movimientos:
        entrenar_movimientos(tabla, cols)

    return tabla_res, imp


def main(con_arima=False, con_lstm=False, con_subidones=False, con_movimientos=False, con_lstm_mov=False,
         con_lstm_ctx=False, con_lightgbm=True):
    t0 = time.time()
    print('1. Cargando datos...')
    cartas, precios = datos.cargar()

    print('2. Construyendo series y filtrando...')
    todas = datos.construir_series(precios)
    cartas = datos.cartas_por_serie(cartas, todas)     # una fila por serie (la foil hereda los datos de la carta)
    series = datos.filtrar(todas, cartas)

    tabla_res = imp = None
    if con_lightgbm:
        tabla_res, imp = _parte_lightgbm(series, todas, cartas, t0, con_arima, con_lstm, con_movimientos)
        gc.collect()                       # la tabla de LightGBM (millones de filas) fuera de la memoria
    else:
        print('  (LightGBM saltado: se mantienen los modelos de precio y movimientos ya guardados)')

    # Los estirones van ANTES que las redes: si una red se queda sin memoria, este modelo ya está guardado
    if con_subidones:
        entrenar_subidones(todas, cartas)
        gc.collect()

    if con_lstm_mov:
        from .modelos import lstm
        print(f'\n=== RED NEURONAL (LSTM) EN EL DETECTOR DE MOVIMIENTOS ({config.UMBRAL_MOVIMIENTO_API:.0%}, '
              f'{config.MOVIMIENTO_HORIZONTE} días) ===')
        fijos = features.datos_fijos(cartas[cartas['scryfall_id'].isin(series.columns)], series.index.max())
        red, escalador, res = lstm.entrenar_movimientos(series, fijos)
        print(res.to_string())
        print('  -> compárala con la fila del mismo umbral de LightGBM en la tabla de arriba')
        config.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
        config.CARPETA_EXPERIMENTOS.mkdir(parents=True, exist_ok=True)
        red.save(config.CARPETA_EXPERIMENTOS / 'lstm_movimientos.keras')
        joblib.dump(escalador, config.CARPETA_EXPERIMENTOS / 'lstm_movimientos_escalador.joblib')
        res.to_csv(config.CARPETA_EXPERIMENTOS / 'resultados_lstm_movimientos.csv')

    if con_lstm_ctx:
        from .modelos import lstm
        print(f'\n=== RED NEURONAL v2 (LSTM + LAS MISMAS PISTAS QUE LIGHTGBM) EN EL DETECTOR DE MOVIMIENTOS '
              f'({config.UMBRAL_MOVIMIENTO_API:.0%}, {config.MOVIMIENTO_HORIZONTE} días) ===')
        fijos = features.datos_fijos(cartas[cartas['scryfall_id'].isin(series.columns)], series.index.max())
        red, escaladores, res = lstm.entrenar_movimientos_contexto(series, todas, cartas, fijos)
        print(res.to_string())
        print('  -> compárala con la fila del mismo umbral de LightGBM en la tabla de movimientos')
        config.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
        config.CARPETA_EXPERIMENTOS.mkdir(parents=True, exist_ok=True)
        red.save(config.CARPETA_EXPERIMENTOS / 'lstm_contexto.keras')
        joblib.dump(escaladores, config.CARPETA_EXPERIMENTOS / 'lstm_contexto_escaladores.joblib')
        res.to_csv(config.CARPETA_EXPERIMENTOS / 'resultados_lstm_contexto.csv')

    print(f'\nModelos y resultados guardados en {config.CARPETA_MODELOS} ({time.time() - t0:,.0f} s en total)')
    return tabla_res, imp


def guardar_contexto(series, todas, cartas, nombre='contexto'):
    """
    Para predecir una carta suelta hace falta saber qué hacen sus hermanas, su set y el mercado. Eso se calcula
    aquí con todas las cartas y se guarda el valor del ÚLTIMO día; predecir.py lo lee de este archivo.
    También se guardan los días congelados, para quitarlos igual al predecir.
    """
    config.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    ctx = features.features_de_contexto(series, todas, cartas)
    ultimo = pd.DataFrame({n: df.iloc[-1] for n, df in ctx.items()})
    ultimo.index.name = 'scryfall_id'
    ultimo['acabado_serie'] = ultimo.index.map(todas.attrs.get('acabado', {})).fillna('normal')
    ultimo.to_parquet(config.CARPETA_MODELOS / f'{nombre}.parquet')
    pd.Series([d.strftime('%Y-%m-%d') for d in getattr(todas, 'attrs', {}).get('congelados', [])]).to_json(
        config.CARPETA_MODELOS / 'dias_congelados.json')


def entrenar_movimientos(tabla, cols):
    """¿Se moverá más de un X % en N días? Para las cartas de PRECIO_MINIMO o más, con varios umbrales."""
    from .modelos import movimientos
    print(f'\n=== DETECTOR DE MOVIMIENTOS (cartas de {config.PRECIO_MINIMO:.2f} € o más, '
          f'{config.MOVIMIENTO_HORIZONTE} días vista) ===')
    origen = validacion.fecha_origen(tabla['fecha'])
    resultados, modelos = movimientos.explorar(tabla, cols, origen)
    print(resultados.to_string())
    print('  (pasa_de_verdad = cuántas veces ocurre; AUC 0.5 = moneda al aire; precisión top 1 % / 5 % = de las'
          ' cartas que el modelo ve más probables, en cuántas pasó de verdad)')
    if modelos:
        clave = max(modelos, key=lambda k: resultados.loc[(f'{k[1]:.0%}', k[0]), 'auc'])
        print(f'  Lo que más pesa en el mejor ({clave[0]} {clave[1]:.0%}):')
        print(movimientos.importancias(modelos[clave], cols).head(12).to_string())
    config.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump({'modelos': modelos, 'columnas': cols, 'horizonte': config.MOVIMIENTO_HORIZONTE},
                config.CARPETA_MODELOS / 'movimientos.joblib')
    resultados.to_csv(config.CARPETA_MODELOS / 'resultados_movimientos.csv')


def entrenar_subidones(todas, cartas):
    """El segundo modelo: ¿va a pegar un salto esta carta barata?"""
    from .modelos import subidones
    print(f'\n=== DETECTOR DE SUBIDONES (cartas de {config.PRECIO_BULK_MINIMO:.2f} a {config.SUBIDON_PRECIO_MAX:.2f} €) ===')
    baratas = datos.filtrar(todas, cartas, muestra=config.MUESTRA_BARATAS,
                            precio_min=config.PRECIO_BULK_MINIMO, precio_max=config.SUBIDON_PRECIO_MAX)
    tabla = features.construir_tabla(baratas, cartas, todas)
    cols = features.columnas_x(tabla)
    guardar_contexto(baratas, todas, cartas, nombre='contexto_baratas')
    origen = validacion.fecha_origen(tabla['fecha'])
    X_tr, y_tr, X_te, y_te = subidones.separar(tabla, origen)
    print(f'  Entrenamiento: {len(y_tr):,} casos ({y_tr.mean() * 100:.2f} % subidones) | '
          f'examen: {len(y_te):,} casos')
    if y_tr.sum() < 20:
        print('  Muy pocos subidones para aprender algo: se salta.')
        return
    modelo = subidones.entrenar(X_tr[cols], y_tr)
    resultado = subidones.evaluar(modelo, X_te[cols], y_te)
    print('  ' + ' | '.join(f'{k}: {v}' for k, v in resultado.items()))
    print('  (AUC 0.5 = moneda al aire; precisión top 1 % = de las cartas que más le huelen a subidón,'
          ' cuántas subieron de verdad)')
    imp = subidones.importancias(modelo, cols)
    print('  Lo que más pesa:\n' + imp.head(12).to_string())
    # Calibración: que su "12 %" sea un 12 % de verdad (se comprueba con la 2.ª mitad de los días del examen)
    from . import calibrar
    prob = modelo.predict_proba(X_te[cols])[:, 1]
    tramos, sin = calibrar.comprobar(prob, y_te.to_numpy(), X_te['fecha'])
    print('  Calibración (aprendida con la 1.ª mitad de los días del examen, mirada en la 2.ª):')
    print(tramos.to_string()); print(sin.to_string(index=False))
    joblib.dump({'modelo': modelo, 'columnas': cols, 'calibrador': calibrar.ajustar(prob, y_te.to_numpy())},
                config.CARPETA_MODELOS / 'subidones.joblib')
    pd.Series(resultado).to_csv(config.CARPETA_MODELOS / 'resultados_subidones.csv')
    imp.to_csv(config.CARPETA_MODELOS / 'importancias_subidones.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--arima', action='store_true')
    p.add_argument('--lstm', action='store_true')
    p.add_argument('--subidones', action='store_true')
    p.add_argument('--movimientos', action='store_true')
    p.add_argument('--lstm-movimientos', action='store_true')
    p.add_argument('--lstm-contexto', action='store_true')
    p.add_argument('--sin-lightgbm', action='store_true',
                   help='no reentrena precio ni movimientos (ya guardados): solo estirones y/o redes, con menos memoria')
    a = p.parse_args()
    main(con_arima=a.arima, con_lstm=a.lstm, con_subidones=a.subidones, con_movimientos=a.movimientos,
         con_lstm_mov=a.lstm_movimientos, con_lstm_ctx=a.lstm_contexto,
         con_lightgbm=not a.sin_lightgbm)
