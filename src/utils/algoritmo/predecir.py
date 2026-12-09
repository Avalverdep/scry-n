"""
LO ÚNICO QUE USARÁ DJANGO (y, más adelante, la Lambda de AWS). Reparte la carta al modelo que le toca:

    from algoritmo.predecir import predecir
    predecir(serie_precios, datos_carta)

  - precio >= PRECIO_MINIMO  -> modelo de precio (LightGBM con rango):
        {'tipo': 'precio', 'hoy': 68.5,
         'predicciones': {1: {'precio': 68.9, 'bajo': 67.0, 'alto': 70.5}, 2: {...}, 7: {...}, 10: {...}, 20: {...}},
         'movimiento': {'dias': 7, 'umbral': 0.2, 'prob_subir': 0.08, 'prob_bajar': 0.03}}   <- detector de movimientos
  - entre PRECIO_BULK_MINIMO y PRECIO_MINIMO -> detector de subidones:
        {'tipo': 'subidon', 'hoy': 0.25, 'dias': 7, 'probabilidad': 0.12}
  - por debajo -> {'tipo': 'granel', 'hoy': 0.05}  (sin predicción: su precio es ruido de céntimos)

serie_precios: pd.Series de precios en €, con las fechas como índice (al menos 31 días con precio),
               del acabado que se quiera predecir: datos.series_de_una_carta(precios) da {acabado: serie}.
datos_carta:   dict con las mismas columnas que cartas.parquet (scryfall_id, rareza, cmc, tipo, edhrec_rank...)
               y 'acabado_serie' ('normal' / 'foil' / 'etched'): el acabado de esa serie.
No sabe nada de la base de datos: recibe números y devuelve números.
"""
import joblib
import numpy as np
import pandas as pd

from . import calibrar, config, datos, features
from .modelos import lgbm

_cache = {}   # cada modelo se carga una sola vez, la primera vez que se usa


def _cargar(nombre):
    if nombre not in _cache:
        _cache[nombre] = joblib.load(config.CARPETA_MODELOS / f'{nombre}.joblib')
    return _cache[nombre]


def _contexto(carta_id, acabado, nombre):
    """
    Lo que hacían sus hermanas, su gemela, su set y el mercado el último día (guardado al entrenar).
    La serie foil de una carta normal se guardó como 'id|foil'; la principal, como 'id' a secas.
    """
    clave = f'ctx_{nombre}'
    if clave not in _cache:
        ruta = config.CARPETA_MODELOS / f'{nombre}.parquet'
        _cache[clave] = pd.read_parquet(ruta) if ruta.exists() else pd.DataFrame()
    ctx = _cache[clave]
    for k in (f'{carta_id}{datos.SEPARADOR}{acabado}', carta_id):
        if k in ctx.index:
            fila = ctx.loc[k]
            if fila.get('acabado_serie', acabado) == acabado:        # que no use el contexto de la normal para la foil
                return fila.drop('acabado_serie', errors='ignore').to_dict()
    return {}


def _sin_dias_congelados(serie):
    if 'congelados' not in _cache:
        ruta = config.CARPETA_MODELOS / 'dias_congelados.json'
        _cache['congelados'] = set(pd.to_datetime(pd.read_json(ruta, typ='series'))) if ruta.exists() else set()
    return serie[~serie.index.isin(_cache['congelados'])]


def _fila_features(serie, datos_carta, columnas, contexto='contexto', contexto_manual=None):
    """Calcula para el último día las mismas features que se usaron al entrenar."""
    carta_id = str(datos_carta.get('scryfall_id', 'carta'))
    anchas = features.features_de_series(serie.to_frame(carta_id))
    fila = pd.DataFrame({n: [df.iloc[-1, 0]] for n, df in anchas.items()})
    fila['dia_semana'] = serie.index[-1].dayofweek
    fijos = features.datos_fijos(pd.DataFrame([{**datos_carta, 'scryfall_id': carta_id}]), serie.index[-1])
    for col in fijos.columns:
        fila[col] = fijos.iloc[0][col]
    acabado = datos_carta.get('acabado_serie', 'normal')
    ctx = contexto_manual if contexto_manual is not None else _contexto(carta_id, acabado, contexto)
    for col, valor in ctx.items():                              # si la carta no estaba al entrenar, se quedan
        fila[col] = valor                                       # vacías y LightGBM sabe manejar los huecos
    return fila.reindex(columns=columnas)


def predecir(serie_precios, datos_carta, contexto_manual=None):
    serie = serie_precios.sort_index().dropna().astype('float32')     # solo días con precio, igual que al entrenar
    serie.index = pd.to_datetime(serie.index)
    serie = _sin_dias_congelados(serie)
    if len(serie) < 31:
        raise ValueError('Hacen falta al menos 31 días de precios para predecir')
    hoy = float(serie.iloc[-1])
    acabado = datos_carta.get('acabado_serie', 'normal')

    if hoy < config.PRECIO_BULK_MINIMO:
        return {'tipo': 'granel', 'hoy': round(hoy, 2), 'acabado': acabado}

    if hoy < config.PRECIO_MINIMO:
        paquete = _cargar('subidones')
        fila = _fila_features(serie, datos_carta, paquete['columnas'], 'contexto_baratas', contexto_manual)
        prob = calibrar.aplicar(paquete.get('calibrador'), float(paquete['modelo'].predict_proba(fila)[0, 1]))
        return {'tipo': 'subidon', 'hoy': round(hoy, 2), 'acabado': acabado, 'dias': config.SUBIDON_HORIZONTE,
                'probabilidad': round(prob, 3)}

    paquete = _cargar('lightgbm')
    fila = _fila_features(serie, datos_carta, paquete['columnas'], 'contexto', contexto_manual)
    predicciones = {}
    for h in paquete['horizontes']:
        pred = lgbm.predecir(paquete['modelos'][h], fila, paquete['columnas'])
        predicciones[h] = {'precio': round(hoy * float(np.exp(pred[0.5][0])), 2),
                           'bajo': round(hoy * float(np.exp(pred[0.1][0])), 2),
                           'alto': round(hoy * float(np.exp(pred[0.9][0])), 2)}
    resultado = {'tipo': 'precio', 'hoy': round(hoy, 2), 'acabado': acabado, 'predicciones': predicciones}

    if (config.CARPETA_MODELOS / 'movimientos.joblib').exists():
        mov = _cargar('movimientos')
        u = config.UMBRAL_MOVIMIENTO_API
        fila_m = _fila_features(serie, datos_carta, mov['columnas'], 'contexto', contexto_manual)
        prob = {d: float(mov['modelos'][(d, u)].predict_proba(fila_m)[0, 1])
                for d in ('sube', 'baja') if (d, u) in mov['modelos']}
        if (config.CARPETA_MODELOS / 'comite.joblib').exists():      # probabilidades REALES (calibradas)
            comite = _cargar('comite')
            prob = {d: calibrar.aplicar(comite[d]['cal_lightgbm'], p) if d in comite else p for d, p in prob.items()}
        resultado['movimiento'] = {'dias': mov['horizonte'], 'umbral': u,
                                   'prob_subir': round(prob['sube'], 3) if 'sube' in prob else None,   # None, no NaN:
                                   'prob_bajar': round(prob['baja'], 3) if 'baja' in prob else None}   # NaN no es JSON válido
    if hoy < config.SUBIDON_PRECIO_MAX and (config.CARPETA_MODELOS / 'subidones.joblib').exists():
        sub = _cargar('subidones')
        fila_s = _fila_features(serie, datos_carta, sub['columnas'], 'contexto_baratas', contexto_manual)
        resultado['subidon'] = {'dias': config.SUBIDON_HORIZONTE,
                                'probabilidad': round(calibrar.aplicar(sub.get('calibrador'),
                                                                       float(sub['modelo'].predict_proba(fila_s)[0, 1])), 3)}
    return resultado
