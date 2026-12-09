"""
GRÁFICAS PARA LA PRESENTACIÓN

    python -m algoritmo.graficas

Deja en src/resources/img/ las gráficas típicas de un proyecto de ML, hechas con
los modelos YA ENTRENADOS (no reentrena nada):

  01  La escalera de modelos: AUC de cada modelo frente a "solo volatilidad"
  02  Curvas ROC (subir / bajar más de un 20 % en 7 días)
  03  Acierto en el top: de las cartas que el modelo ve más claras, cuántas acertó
  04  Calibración: lo que dice el modelo frente a lo que pasó (antes y después de calibrar)
  05  Qué pesa más en el detector de movimientos (importancia de las variables)
  06  Curva de entrenamiento de la red neuronal (el sobreajuste a partir de la época 4)
  07  Precio: LightGBM frente al ingenuo, y si el rango acierta lo que promete
  08  Precio real frente a predicho a 7 días (por qué el precio exacto es ruido)
  09  Estirones: curva ROC y calibración
  10  Qué pesa más en el detector de estirones

Las 01, 05, 06, 07 y 10 salen de los resultados guardados (todo el dataset).
Las 02, 03, 04, 08 y 09 necesitan las predicciones del examen: se calculan con una MUESTRA de series
(MUESTRA_GRAFICAS) para que tarde minutos y no horas. Con 15.000 series el dibujo es el mismo.
"""
import os

os.environ.setdefault('KERAS_BACKEND', 'torch')   # siempre ANTES de importar keras

import gc

import joblib
import matplotlib

matplotlib.use('Agg')                              # sin ventanas: solo guarda los PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from . import calibrar, config, datos, features, validacion
from .modelos import lgbm, movimientos, subidones

MUESTRA_GRAFICAS = 15000
CARPETA = config.CARPETA_GRAFICAS

# Cada modelo tiene SIEMPRE el mismo color en todas las gráficas
COLOR = {
    'LightGBM': '#257de0',
    'Red neuronal (LSTM v2)': '#f47230',
    'Combinado': '#00b894',
    'LSTM simple': '#f2a600',
    'Solo volatilidad': '#9a9a9a',
    'Ingenuo': '#9a9a9a',
}
FAMILIA_COLOR = {'Precio de la carta': '#6a4ce2', 'Contexto (hermanas, gemela, set...)': '#008a17',
                 'Datos de la carta': '#f2a600'}
TEXTO, TEXTO_SUAVE, REJILLA = '#191919', '#666666', '#e6e6e6'

# Curva de la LSTM v2 con todo el dataset (copiada del log del 8-dic). Se usa si el modelo guardado
# no trae su historial (los entrenamientos nuevos ya lo guardan).
HISTORIAL_8DIC = {
    'auc': [0.8102, 0.8453, 0.8539, 0.8615, 0.8687, 0.8763, 0.8824, 0.8874, 0.8930],
    'val_auc': [0.8473, 0.8506, 0.8540, 0.8547, 0.8514, 0.8498, 0.8481, 0.8448, 0.8469],
}


# ----------------------------------------------------------------------------- estilo
def _estilo():
    plt.rcParams.update({
        'figure.figsize': (11, 6.2), 'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
        'font.size': 12, 'axes.titlesize': 16, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.labelcolor': TEXTO_SUAVE, 'axes.edgecolor': REJILLA, 'axes.grid': True, 'grid.color': REJILLA,
        'grid.linewidth': 0.8, 'xtick.color': TEXTO_SUAVE, 'ytick.color': TEXTO_SUAVE, 'text.color': TEXTO,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'lines.linewidth': 2,
    })


def _guardar(fig, nombre, nota=None):
    if nota:
        fig.text(0.01, -0.02, nota, fontsize=9.5, color=TEXTO_SUAVE, ha='left', va='top')
    CARPETA.mkdir(parents=True, exist_ok=True)
    fig.savefig(CARPETA / f'{nombre}.png', facecolor='white')
    plt.close(fig)
    print(f'  -> resources/img/{nombre}.png')


def _leer(nombre, **kw):
    for carpeta in (config.CARPETA_MODELOS, config.CARPETA_EXPERIMENTOS):
        if (carpeta / nombre).exists():
            return pd.read_csv(carpeta / nombre, **kw)
    return None


# ----------------------------------------------------------------------------- 01 escalera
def escalera():
    mov = _leer('resultados_movimientos.csv', dtype={'umbral': str})
    if mov is None:
        return print('  (01 sin resultados_movimientos.csv: entrena con --movimientos)')
    u = f'{config.UMBRAL_MOVIMIENTO_API:.0%}'
    mov = mov[mov['umbral'] == u].set_index('direccion')
    simple = _leer('resultados_lstm_movimientos.csv', dtype={'umbral': str})
    v2 = _leer('resultados_lstm_contexto.csv', dtype={'umbral': str})
    com = _leer('resultados_comite.csv')
    filas = []
    for d, titulo in (('sube', 'Subir'), ('baja', 'Bajar')):
        if d not in mov.index:
            continue
        valores = {'Solo volatilidad': mov.loc[d, 'auc_solo_volatilidad']}
        if simple is not None and d in simple['direccion'].values:
            valores['LSTM simple'] = simple.set_index('direccion').loc[d, 'auc']
        if v2 is not None and d in v2['direccion'].values:
            valores['Red neuronal (LSTM v2)'] = v2.set_index('direccion').loc[d, 'auc']
        valores['LightGBM'] = mov.loc[d, 'auc']
        if com is not None:
            c = com[(com['direccion'] == d) & (com['modelo'].str.startswith('comit'))]
            if len(c):
                valores['Combinado'] = c['auc'].iloc[0]
        filas.append((titulo, {k: v for k, v in valores.items() if pd.notna(v)}))

    peor = min(v for _, valores in filas for v in valores.values())
    inicio = np.floor((peor - 0.03) * 20) / 20          # baja hasta el 0,05 anterior al peor
    fig, ejes = plt.subplots(1, len(filas), figsize=(12, 5.6), sharey=True)
    fig.subplots_adjust(top=0.84, wspace=0.08)
    ejes = np.atleast_1d(ejes)
    for eje, (titulo, valores) in zip(ejes, filas):
        nombres = list(valores)
        y = np.arange(len(nombres))
        eje.barh(y, [valores[n] for n in nombres], color=[COLOR[n] for n in nombres], height=0.62)
        for i, n in enumerate(nombres):
            eje.text(valores[n] + 0.003, i, f'{valores[n]:.3f}', va='center', fontsize=11)
        eje.set_yticks(y, nombres)
        eje.set_xlim(inicio, max(valores.values()) + 0.03)
        eje.set_title(f'{titulo} más de un {u} en {config.MOVIMIENTO_HORIZONTE} días', fontsize=13)
        eje.grid(axis='y', visible=False)
        eje.set_xlabel('AUC (0,5 = moneda al aire, 1 = perfecto)')
    fig.suptitle('Cada paso añade información y sube la nota', x=0.01, ha='left', fontsize=16, fontweight='bold')
    _guardar(fig, '01_escalera_de_modelos',
             f'Examen: últimas 3 semanas, nunca vistas al entrenar. El eje empieza en {inicio:.2f} para que se vean '
             'las diferencias.\nComité: medido en la 2.ª mitad del examen (la 1.ª se usa para calibrar).')


# ----------------------------------------------------------------------------- 05 / 10 importancias
def _familia(nombre):
    precio = ('cambio_', 'sobre_', 'volatilidad', 'bajo_maximo', 'dias_sin', 'dias_subiendo', 'dias_bajando',
              'pendiente', 'log_precio')
    contexto = ('hermanas', 'gemela', 'set_cambio', 'mercado', 'funcion_', 'tribu_', 'vs_')
    if nombre.startswith(contexto):
        return 'Contexto (hermanas, gemela, set...)'
    if nombre.startswith(precio):
        return 'Precio de la carta'
    return 'Datos de la carta'


def _barras_importancia(imp, titulo, nombre, nota):
    imp = imp.head(15).iloc[::-1]
    fig, eje = plt.subplots(figsize=(11, 6.6))
    colores = [FAMILIA_COLOR[_familia(n)] for n in imp.index]
    eje.barh(imp.index, imp.values, color=colores, height=0.65)
    for i, v in enumerate(imp.values):
        eje.text(v + imp.max() * 0.01, i, f'{v:.1f} %', va='center', fontsize=10)
    eje.grid(axis='y', visible=False)
    eje.set_xlabel('% de la importancia total (ganancia)')
    eje.set_title(titulo)
    from matplotlib.patches import Patch
    eje.legend(handles=[Patch(color=c, label=f) for f, c in FAMILIA_COLOR.items()], loc='lower right')
    _guardar(fig, nombre, nota)


def importancias_movimientos():
    ruta = config.CARPETA_MODELOS / 'movimientos.joblib'
    if not ruta.exists():
        return
    mov = joblib.load(ruta)
    clave = ('sube', config.UMBRAL_MOVIMIENTO_API)
    if clave not in mov['modelos']:
        return
    imp = pd.Series(mov['modelos'][clave].booster_.feature_importance('gain'), index=mov['columnas'])
    imp = (imp / imp.sum() * 100).sort_values(ascending=False)
    _barras_importancia(imp, f'Qué mira el modelo para detectar subidas de más de un '
                             f'{config.UMBRAL_MOVIMIENTO_API:.0%}',
                        '05_importancias_movimientos', 'LightGBM, detector "sube más de un 20 % en 7 días".')


def importancias_estirones():
    imp = _leer('importancias_subidones.csv', index_col=0)
    if imp is None:
        return
    imp = imp.iloc[:, 0].sort_values(ascending=False)
    nota = 'Cartas de 0,10 a 5 €; estirón = sube más de un 50 % en 7 días.'
    if imp.index[0] == 'bajo_maximo_30d':
        nota += ' Manda "cuánto ha caído desde su máximo": parte de los estirones son rebotes tras una caída.'
    _barras_importancia(imp, 'Qué mira el modelo para detectar estirones', '10_importancias_estirones', nota)


# ----------------------------------------------------------------------------- 06 curva de la red
def curva_red():
    esc = config.CARPETA_EXPERIMENTOS / 'lstm_contexto_escaladores.joblib'
    hist = joblib.load(esc).get('historial') if esc.exists() else None
    nota = 'Datos: el entrenamiento guardado.'
    if not hist or 'val_auc' not in hist:
        hist, nota = HISTORIAL_8DIC, 'Datos: log del entrenamiento con todo el dataset (8-dic).'
    epocas = np.arange(1, len(hist['auc']) + 1)
    mejor = int(np.argmax(hist['val_auc'])) + 1
    fig, eje = plt.subplots()
    eje.plot(epocas, hist['auc'], color=COLOR['Red neuronal (LSTM v2)'], marker='o', label='Entrenamiento')
    eje.plot(epocas, hist['val_auc'], color=TEXTO, marker='o', label='Validación (días que no ve)')
    eje.axvline(mejor, color=TEXTO_SUAVE, linestyle='--', linewidth=1)
    eje.annotate(f'Mejor época: {mejor}\n(early stopping se queda con esta)', (mejor, hist['val_auc'][mejor - 1]),
                 xytext=(mejor + 0.4, min(hist['val_auc']) - 0.004), fontsize=11, color=TEXTO_SUAVE,
                 arrowprops={'arrowstyle': '->', 'color': TEXTO_SUAVE})
    eje.annotate('Sigue subiendo en entrenamiento...\n...pero baja en validación: memoriza',
                 (epocas[-1], hist['auc'][-1]), xytext=(epocas[-1] - 3.2, min(hist['val_auc']) - 0.016), fontsize=11)
    eje.set_xticks(epocas)
    eje.set_xlabel('Época (pasadas completas por los datos)')
    eje.set_ylabel('AUC')
    eje.set_title('Red neuronal: el sobreajuste, en directo')
    eje.legend(loc='upper left')
    _guardar(fig, '06_curva_entrenamiento_red', nota)


# ----------------------------------------------------------------------------- 07 precio vs ingenuo
def precio_vs_ingenuo():
    res = _leer('resultados.csv')
    if res is None:
        return
    p = res.pivot(index='horizonte', columns='modelo')
    h = p.index.to_numpy()
    x = np.arange(len(h))
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(13, 5.4))
    for i, (m, nombre) in enumerate((('ingenuo', 'Ingenuo'), ('lightgbm', 'LightGBM'))):
        valores = p[('error_pct_mediano', m)].to_numpy()
        e1.bar(x + (i - 0.5) * 0.38, valores, width=0.36, color=COLOR[nombre], label=nombre)
        for xi, v in zip(x + (i - 0.5) * 0.38, valores):
            e1.text(xi, v + 0.08, f'{v:.1f}', ha='center', fontsize=8.5)
    e1.set_xticks(x, [f'{d} d' for d in h])
    e1.set_ylabel('Error mediano (%)')
    e1.set_title('Precio exacto: casi empate', fontsize=13)
    e1.legend(loc='upper left')
    e1.grid(axis='x', visible=False)
    dentro = p[('en_rango_%', 'lightgbm')].to_numpy()
    e2.plot(x, dentro, color=COLOR['LightGBM'], marker='o', label='Veces que el precio real cae en el rango')
    e2.axhline(80, color=TEXTO_SUAVE, linestyle='--', linewidth=1)
    e2.text(x[-1], 81, 'Lo que promete el rango: 80 %', ha='right', color=TEXTO_SUAVE, fontsize=10)
    for i, v in zip(x, dentro):
        e2.text(i, v - 3.2, f'{v:.0f} %', ha='center', fontsize=10)
    e2.set_ylim(50, 95)
    e2.set_xticks(x, [f'{d} d' for d in h])
    e2.set_ylabel('%')
    e2.set_title('El rango "entre X e Y": ¿cumple?', fontsize=13)
    fig.suptitle('Modelo de precio (cartas de 0,50 € o más)', x=0.01, ha='left', fontsize=16, fontweight='bold')
    _guardar(fig, '07_precio_vs_ingenuo',
             'Ingenuo = "dentro de N días valdrá lo mismo que hoy". El rango va del percentil 10 al 90.\n'
             'A 1 y 2 días el error mediano es 0 %: más de la mitad de las cartas no cambia de precio en tan poco tiempo.')


# ----------------------------------------------------------------------------- examen (muestra)
def _examen_movimientos():
    """Predicciones del examen con LightGBM, la red y el comité, en una muestra de series."""
    print(f'  Examen de movimientos con una muestra de {MUESTRA_GRAFICAS:,} series...')
    cartas, precios = datos.cargar()
    todas = datos.construir_series(precios)
    del precios
    cartas = datos.cartas_por_serie(cartas, todas)
    series = datos.filtrar(todas, cartas, muestra=MUESTRA_GRAFICAS)
    anchas = features.features_de_series(series)
    anchas.update(features.features_de_contexto(series, todas, cartas))
    h = config.MOVIMIENTO_HORIZONTE
    n = len(series)
    origen = n - config.DIAS_TEST - 1
    posiciones = list(range(origen, n - h))
    fechas = series.index[posiciones]
    sub = {k: v.loc[fechas] for k, v in anchas.items()}
    sub.update({k: v.loc[fechas] for k, v in features.objetivos(series).items()})
    tabla = features.a_largo(sub)
    tabla.index.names = ['fecha', 'scryfall_id']
    tabla = tabla.reset_index()
    tabla['dia_semana'] = tabla['fecha'].dt.day_of_week.astype('int8')
    fijos = features.datos_fijos(cartas[cartas['scryfall_id'].isin(series.columns)], series.index.max())
    tabla = tabla.merge(fijos, left_on='scryfall_id', right_index=True, how='left')

    mov = joblib.load(config.CARPETA_MODELOS / 'movimientos.joblib')
    comite = joblib.load(config.CARPETA_MODELOS / 'comite.joblib') if (config.CARPETA_MODELOS / 'comite.joblib').exists() else {}
    u = config.UMBRAL_MOVIMIENTO_API
    for d in ('sube', 'baja'):
        if (d, u) in mov['modelos']:
            tabla[f'lgbm_{d}'] = mov['modelos'][(d, u)].predict_proba(tabla[mov['columnas']])[:, 1]
        tabla[f'y_{d}'] = movimientos.etiqueta(tabla, d, u)

    ruta_red = config.CARPETA_EXPERIMENTOS / 'lstm_contexto.keras'
    if ruta_red.exists():
        import keras
        from .modelos import lstm
        red = keras.models.load_model(ruta_red)
        esc = joblib.load(config.CARPETA_EXPERIMENTOS / 'lstm_contexto_escaladores.joblib')
        prob, _, pos = lstm.probabilidades_contexto(red, esc, series, anchas, fijos, posiciones)
        red_df = pd.DataFrame({'fecha': series.index[pos], 'scryfall_id': np.tile(series.columns, len(posiciones)),
                               'red_sube': prob[:, 0], 'red_baja': prob[:, 1]})
        tabla = tabla.merge(red_df, on=['fecha', 'scryfall_id'], how='left')
    for d in ('sube', 'baja'):
        if d in comite and f'red_{d}' in tabla and f'lgbm_{d}' in tabla:
            tabla[f'comite_{d}'] = (calibrar.aplicar(comite[d]['cal_lightgbm'], tabla[f'lgbm_{d}'].to_numpy())
                                    + calibrar.aplicar(comite[d]['cal_red'], tabla[f'red_{d}'].to_numpy())) / 2
            tabla[f'lgbm_cal_{d}'] = calibrar.aplicar(comite[d]['cal_lightgbm'], tabla[f'lgbm_{d}'].to_numpy())
    del anchas, sub, todas
    gc.collect()
    return tabla, origen, series.index


def _en_porcentaje(eje):
    from matplotlib.ticker import FuncFormatter
    formato = FuncFormatter(lambda v, _: f'{v * 100:.0f} %')
    eje.xaxis.set_major_formatter(formato)
    eje.yaxis.set_major_formatter(formato)


def roc(tabla):
    for d, titulo, nombre in (('sube', 'Subir', '02a_roc_subir'), ('baja', 'Bajar', '02b_roc_bajar')):
        t = tabla.dropna(subset=[f'y_{d}'])
        y = t[f'y_{d}'].to_numpy()
        if not (0 < y.mean() < 1) or f'lgbm_{d}' not in t:
            continue
        fig, eje = plt.subplots(figsize=(7.6, 7))
        curvas = [('LightGBM', f'lgbm_{d}'), ('Red neuronal (LSTM v2)', f'red_{d}'), ('Combinado', f'comite_{d}'),
                  ('Solo volatilidad', 'volatilidad_30d')]
        for nombre_m, col in curvas:
            if col not in t:
                continue
            p = t[col].fillna(0).to_numpy()
            fpr, tpr, _ = roc_curve(y, p)
            eje.plot(fpr, tpr, color=COLOR[nombre_m], linestyle='--' if nombre_m == 'Solo volatilidad' else '-',
                     label=f'{nombre_m} (AUC {roc_auc_score(y, p):.3f})')
        eje.plot([0, 1], [0, 1], color=REJILLA, linewidth=1.5)
        eje.text(0.62, 0.55, 'Moneda al aire', color=TEXTO_SUAVE, rotation=42, fontsize=10)
        _en_porcentaje(eje)
        eje.set_xlabel('Falsas alarmas (de las que NO se movieron, % marcadas)')
        eje.set_ylabel('Aciertos (de las que SÍ se movieron, % detectadas)')
        eje.set_title(f'Curva ROC: {titulo.lower()} más de un {config.UMBRAL_MOVIMIENTO_API:.0%} en 7 días')
        eje.legend(loc='lower right')
        eje.set_aspect('equal')
        _guardar(fig, nombre, f'Examen, muestra de {MUESTRA_GRAFICAS:,} series ({len(t):,} casos).')


def acierto_top(tabla):
    fig, ejes = plt.subplots(1, 2, figsize=(13, 5.4), sharey=False)
    tops = np.array([0.5, 1, 2, 5, 10, 20])
    for eje, (d, titulo) in zip(ejes, (('sube', 'Subir'), ('baja', 'Bajar'))):
        t = tabla.dropna(subset=[f'y_{d}'])
        y = t[f'y_{d}'].to_numpy()
        if f'lgbm_{d}' not in t or not (0 < y.mean() < 1):
            eje.set_visible(False)
            continue
        for nombre_m, col in (('LightGBM', f'lgbm_{d}'), ('Combinado', f'comite_{d}'), ('Solo volatilidad', 'volatilidad_30d')):
            if col not in t:
                continue
            orden = np.argsort(-t[col].fillna(0).to_numpy())
            acierto = [y[orden[:max(1, int(len(y) * k / 100))]].mean() * 100 for k in tops]
            eje.plot(tops, acierto, color=COLOR[nombre_m], marker='o',
                     linestyle='--' if nombre_m == 'Solo volatilidad' else '-', label=nombre_m)
        eje.axhline(y.mean() * 100, color=TEXTO_SUAVE, linewidth=1, linestyle=':')
        eje.text(tops[-1], y.mean() * 100 + 0.6, f'Al azar: {y.mean() * 100:.1f} %', ha='right',
                 color=TEXTO_SUAVE, fontsize=10)
        eje.set_xscale('log')
        eje.set_xticks(tops, [f'{k:g} %' for k in tops])
        eje.minorticks_off()
        eje.set_xlabel('Las cartas que el modelo ve más claras (top %)')
        eje.set_ylabel('% que se movió de verdad')
        eje.set_title(f'{titulo} más de un {config.UMBRAL_MOVIMIENTO_API:.0%}', fontsize=13)
        eje.legend(loc='upper right')
    fig.suptitle('Acierto en las cartas más claras', x=0.01, ha='left', fontsize=16, fontweight='bold')
    _guardar(fig, '03_acierto_en_el_top', f'Examen, muestra de {MUESTRA_GRAFICAS:,} series.')


def _curva_calibracion(eje, y, p, color, etiqueta, estilo='-'):
    tramos = np.array([0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.5, 1.0])
    grupo = np.digitize(p, tramos[1:-1])
    xs, ys = [], []
    for g in np.unique(grupo):
        m = grupo == g
        if m.sum() >= 30:
            xs.append(p[m].mean() * 100); ys.append(y[m].mean() * 100)
    eje.plot(xs, ys, color=color, marker='o', linestyle=estilo, label=etiqueta)


def calibracion(tabla):
    d = 'sube'
    t = tabla.dropna(subset=[f'y_{d}'])
    if f'lgbm_cal_{d}' not in t:
        return
    y = t[f'y_{d}'].to_numpy()
    fig, eje = plt.subplots(figsize=(7.6, 7))
    _curva_calibracion(eje, y, t[f'lgbm_{d}'].to_numpy(), TEXTO_SUAVE, 'Sin calibrar', '--')
    _curva_calibracion(eje, y, t[f'lgbm_cal_{d}'].to_numpy(), COLOR['LightGBM'], 'Calibrado')
    lim = 70
    eje.plot([0, lim], [0, lim], color=REJILLA, linewidth=1.5)
    eje.text(lim * 0.62, lim * 0.68, 'Calibración perfecta', color=TEXTO_SUAVE, rotation=42, fontsize=10)
    eje.set_xlim(0, lim); eje.set_ylim(0, lim)
    eje.set_aspect('equal')
    eje.set_xlabel('Lo que dice el modelo (%)')
    eje.set_ylabel('Lo que pasó de verdad (%)')
    eje.set_title('¿Un "30 %" es un 30 %?')
    eje.legend(loc='upper left')
    _guardar(fig, '04_calibracion',
             f'LightGBM, "sube más de un 20 % en 7 días". Sin calibrar decía de media un '
             f'{t[f"lgbm_{d}"].mean() * 100:.0f} % cuando pasaba un {y.mean() * 100:.1f} %.\n'
             'Nota: la calibración se aprendió con el examen completo, así que aquí se ve "en casa"; '
             'la comprobación limpia (1.ª mitad / 2.ª mitad) está en la salida de comite.py.')


def real_vs_predicho(tabla, fechas_series, origen):
    ruta = config.CARPETA_MODELOS / 'lightgbm.joblib'
    if not ruta.exists():
        return
    paquete = joblib.load(ruta)
    h = 7
    if h not in paquete['modelos']:
        return
    t = tabla[tabla['fecha'] == fechas_series[origen]].dropna(subset=[f'objetivo_{h}'])
    pred = lgbm.predecir(paquete['modelos'][h], t, paquete['columnas'])
    real = (np.exp(t[f'objetivo_{h}'].to_numpy()) - 1) * 100
    pr = (np.exp(pred[0.5]) - 1) * 100
    fig, eje = plt.subplots(figsize=(8.5, 7))
    eje.scatter(pr, real, s=8, alpha=0.25, color=COLOR['LightGBM'], edgecolors='none')
    lim = np.nanpercentile(np.abs(real), 98)
    eje.plot([-lim, lim], [-lim, lim], color=TEXTO_SUAVE, linewidth=1, linestyle='--')
    eje.text(lim * 0.55, lim * 0.68, 'Predicción perfecta', color=TEXTO_SUAVE, rotation=42, fontsize=10)
    eje.set_xlim(-lim, lim); eje.set_ylim(-lim, lim)
    eje.set_xlabel('Cambio que predice el modelo (%)')
    eje.set_ylabel('Cambio que pasó de verdad (%)')
    eje.set_title('Precio a 7 días: el modelo es prudente\n(el precio exacto es casi ruido)')
    _guardar(fig, '08_real_vs_predicho_7_dias',
             f'Cada punto es una carta el primer día del examen ({len(t):,} cartas de la muestra). '
             'El modelo predice cambios pequeños porque, de media, el precio apenas se mueve;\n'
             'la señal está en los movimientos fuertes, y para eso están los detectores.')


def estirones():
    ruta = config.CARPETA_MODELOS / 'subidones.joblib'
    if not ruta.exists():
        return
    print(f'  Examen de estirones con una muestra de {MUESTRA_GRAFICAS:,} series...')
    paquete = joblib.load(ruta)
    cartas, precios = datos.cargar()
    todas = datos.construir_series(precios)
    del precios
    cartas = datos.cartas_por_serie(cartas, todas)
    baratas = datos.filtrar(todas, cartas, muestra=MUESTRA_GRAFICAS, precio_min=config.PRECIO_BULK_MINIMO,
                            precio_max=config.SUBIDON_PRECIO_MAX)
    tabla = features.construir_tabla(baratas, cartas, todas)
    origen = validacion.fecha_origen(tabla['fecha'])          # el mismo examen que al entrenar
    _, _, test, y = subidones.separar(tabla, origen)
    y = y.to_numpy()
    p = paquete['modelo'].predict_proba(test[paquete['columnas']])[:, 1]
    p_cal = calibrar.aplicar(paquete.get('calibrador'), p)
    fig, (e1, e2) = plt.subplots(1, 2, figsize=(13, 6))
    for nombre_m, prob, estilo in (('LightGBM', p, '-'), ('Solo volatilidad', test['volatilidad_30d'].fillna(0).to_numpy(), '--')):
        fpr, tpr, _ = roc_curve(y, prob)
        e1.plot(fpr, tpr, color=COLOR[nombre_m], linestyle=estilo, label=f'{nombre_m} (AUC {roc_auc_score(y, prob):.3f})')
    e1.plot([0, 1], [0, 1], color=REJILLA, linewidth=1.5)
    _en_porcentaje(e1)
    e1.set_aspect('equal')
    e1.set_xlabel('Falsas alarmas (%)'); e1.set_ylabel('Estirones detectados (%)')
    e1.set_title('Curva ROC', fontsize=13)
    e1.legend(loc='lower right')
    _curva_calibracion(e2, y, p, TEXTO_SUAVE, 'Sin calibrar', '--')
    _curva_calibracion(e2, y, p_cal, COLOR['LightGBM'], 'Calibrado')
    lim = 60
    e2.plot([0, lim], [0, lim], color=REJILLA, linewidth=1.5)
    e2.set_xlim(0, lim); e2.set_ylim(0, lim); e2.set_aspect('equal')
    e2.set_xlabel('Lo que dice el modelo (%)'); e2.set_ylabel('Lo que pasó de verdad (%)')
    e2.set_title('Calibración', fontsize=13)
    e2.legend(loc='upper left')
    fig.suptitle('Detector de estirones (cartas de 0,10 a 5 €, +50 % en 7 días)', x=0.01, ha='left',
                 fontsize=16, fontweight='bold')
    _guardar(fig, '09_estirones_roc_y_calibracion',
             f'Examen, muestra de {MUESTRA_GRAFICAS:,} series ({len(y):,} casos, {y.mean() * 100:.2f} % estirones). '
             f'Sin calibrar decía de media un {p.mean() * 100:.0f} %.')


def main():
    _estilo()
    print('1. Gráficas de los resultados guardados...')
    escalera()
    importancias_movimientos()
    importancias_estirones()
    curva_red()
    precio_vs_ingenuo()
    print('2. Gráficas del examen (muestra)...')
    if (config.CARPETA_MODELOS / 'movimientos.joblib').exists():
        tabla, origen, fechas = _examen_movimientos()
        roc(tabla)
        acierto_top(tabla)
        calibracion(tabla)
        real_vs_predicho(tabla, fechas, origen)
        del tabla
        gc.collect()
    estirones()
    print(f'\nListo: {CARPETA}')


if __name__ == '__main__':
    main()
