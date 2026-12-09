"""
PASO 2. Convertir las series en una TABLA que un modelo pueda leer.

Para cada carta y cada día 't' se crea una fila con
  - lo que se sabía ese día (precios pasados, impulso, datos fijos de la carta)
  - y lo que pasó después (el objetivo): cuánto cambió el precio a 1, 2, 7, 10 y 20 días.

El objetivo NO es el precio en euros sino el CAMBIO RELATIVO en logaritmo:
    objetivo_h = log(precio[t + h] / precio[t])
Así una carta de 1 € y otra de 100 € juegan en la misma escala (subir un 10 % es igual en las dos).
"""
import numpy as np
import pandas as pd

from . import config

RAREZAS = {'common': 0, 'uncommon': 1, 'rare': 2, 'mythic': 3, 'special': 3, 'bonus': 3}
TIPOS = {'es_criatura': 'Creature', 'es_tierra': 'Land', 'es_legendaria': 'Legendary',
         'es_instantaneo': 'Instant|Sorcery', 'es_artefacto': 'Artifact',
         'es_encantamiento': 'Enchantment', 'es_planeswalker': 'Planeswalker'}


def features_de_series(series):
    """
    A partir de las series en ancho (fechas x cartas), calcula las features que cambian con el tiempo.
    Todo en log: 'cambio_7d' = log(precio hoy / precio hace 7 días) -> +0.10 es una subida del 10 % aprox.
    Devuelve un diccionario {nombre: DataFrame ancho}.
    """
    log = np.log(series)
    dif = log.diff()
    f = {'log_precio': log}
    for k in (1, 3, 7, 14, 30):
        f[f'cambio_{k}d'] = log - log.shift(k)                       # el "impulso"
    for k in (7, 30):
        f[f'sobre_media_{k}d'] = log - log.rolling(k).mean()         # ¿por encima o debajo de su media?
        f[f'volatilidad_{k}d'] = dif.rolling(k).std()                # ¿lo nervioso que está?
    f['bajo_maximo_30d'] = log.rolling(30).max() - log               # cuánto ha caído desde el máximo
    f['sobre_minimo_30d'] = log - log.rolling(30).min()              # cuánto ha subido desde el mínimo
    f['dias_sin_cambio'] = (dif.abs() < 1e-6).astype('float32').rolling(7).sum()   # precio "congelado"
    # Tendencia constante (tu infrecuente que sube poco a poco durante semanas):
    f['dias_subiendo_14d'] = (dif > 1e-6).astype('float32').rolling(14).sum()      # cuántos de 14 días subió
    f['dias_bajando_14d'] = (dif < -1e-6).astype('float32').rolling(14).sum()
    for w in (14, 30):
        f[f'pendiente_{w}d'] = _pendiente(log, w)                                 # % diario de su tendencia
    return f


def _pendiente(log, w):
    """
    Pendiente de la recta que mejor se ajusta a los últimos w días (en log = % diario aproximado).
    Se calcula para todas las cartas a la vez con sumas acumuladas, sin bucles.
    """
    t = np.arange(len(log), dtype='float64')[:, None]
    y = log.to_numpy(dtype='float64')
    suma_y = pd.DataFrame(y).rolling(w).sum().to_numpy()
    suma_ty = pd.DataFrame(t * y).rolling(w).sum().to_numpy()
    inicio = t - (w - 1)
    suma_xy = suma_ty - inicio * suma_y                 # x = posición dentro de la ventana (0..w-1)
    media_x = (w - 1) / 2
    sxx = w * (w * w - 1) / 12
    pendiente = (suma_xy - media_x * suma_y) / sxx
    return pd.DataFrame(pendiente, index=log.index, columns=log.columns)


def subtipos_de_carta(c, maximo=300):
    """
    Tabla 0/1 (cartas x subtipo) a partir de la línea de tipo: 'Creature — Faerie Rogue' -> Faerie, Rogue.
    Cuando sale un comandante nuevo de hadas, todas las hadas antiguas se disparan (pasa de verdad).
    Se quedan los 'maximo' subtipos más comunes, y solo si tienen al menos 3 cartas.
    """
    if 'tipo' not in c.columns:
        return pd.DataFrame(index=c.index)
    sub = c['tipo'].fillna('').str.split('—').str[1].fillna('').str.strip()
    dummies = sub.str.get_dummies(sep=' ')
    dummies = dummies.loc[:, dummies.sum() >= 3]
    dummies = dummies[dummies.sum().sort_values(ascending=False).index[:maximo]]
    return dummies.astype('int8').add_prefix('subtipo_')


def momento_de_funciones(series, c7, c30, info):
    """Momento de su tipo de mazo (funciones) y de su tribu (subtipos)."""
    salida = {}
    salida.update(_momento_por_grupos(series, c7, c30, funciones_de_carta(info), 'funcion'))
    salida.update(_momento_por_grupos(series, c7, c30, subtipos_de_carta(info), 'tribu'))
    return salida


def _momento_por_grupos(series, c7, c30, grupos, prefijo):
    """
    ¿Se está calentando el tipo de mazo al que sirve esta carta? Para cada función (tutor, cementerio...),
    la media de lo que se han movido las OTRAS cartas que hacen lo mismo; y para cada carta, la media de
    sus funciones. Si sale un comandante nuevo de cementerio, todas las cartas de cementerio se mueven a la
    vez: este número lo ve venir aunque la carta concreta aún no se haya movido.
    """
    funciones = grupos
    if funciones.empty:
        return {}
    objetivo = [c for c in series.columns if c in funciones.index]
    salida = {}
    for nombre, cambio in ((f'{prefijo}_cambio_7d', c7), (f'{prefijo}_cambio_30d', c30)):
        x = cambio.astype('float32')
        valido = x.notna().astype('float32')
        x0 = x.fillna(0)
        acum = pd.DataFrame(0.0, index=x.index, columns=objetivo, dtype='float32')
        cuantas = pd.DataFrame(0.0, index=x.index, columns=objetivo, dtype='float32')
        for col in funciones.columns:
            miembros = funciones.index[funciones[col] == 1]
            if len(miembros) < 3:
                continue
            suma = x0[miembros].sum(axis=1)
            n = valido[miembros].sum(axis=1)
            mios = [c for c in objetivo if funciones.at[c, col] == 1] if len(objetivo) < 2000 else \
                list(funciones.index[(funciones[col] == 1).to_numpy()].intersection(objetivo))
            if not mios:
                continue
            media_sin_mi = (suma.to_numpy()[:, None] - x0[mios].to_numpy()) / \
                           np.maximum(n.to_numpy()[:, None] - valido[mios].to_numpy(), 1)
            acum[mios] += media_sin_mi
            cuantas[mios] += 1
        salida[nombre] = (acum / cuantas.where(cuantas > 0)).reindex(columns=series.columns)
    return salida


def features_de_contexto(series, todas, cartas):
    """
    Lo que pasa ALREDEDOR de cada carta, calculado con TODAS las cartas (no solo las del filtro):
      - hermanas: las otras impresiones de la misma carta (mismo oracle_id) en el mismo acabado. Si la versión
        de otra colección sube, esta suele ir detrás. También si esta está barata comparada con sus hermanas.
      - gemela: esta misma impresión en el otro acabado (foil <-> normal). Si la normal pega un estirón,
        ¿le sigue la foil? Y la prima foil: cuántas veces más cara es una que otra.
      - su colección: cómo se mueve el resto del set (hype de un set, salida de producto...).
      - el mercado: cómo se mueve todo Magic esa semana.
    Solo usa el pasado (cambios hasta el día t), así que no hay fuga de información.
    """
    info = cartas.drop_duplicates('scryfall_id').set_index('scryfall_id')
    cols = [c for c in todas.columns if c in info.index]
    log = np.log(todas[cols].astype('float64'))
    c7 = log - log.shift(7)
    c30 = log - log.shift(30)

    def media_sin_mi(ancho, grupos):
        """Media del grupo SIN contar la propia carta (si no, se estaría viendo a sí misma)."""
        g = grupos.reindex(ancho.columns)
        suma = ancho.T.groupby(g).transform('sum').T
        n = ancho.notna().T.groupby(g).transform('sum').T
        return (suma - ancho.fillna(0)) / (n - ancho.notna()).where(lambda x: x > 0)

    acabado = info['acabado_serie'] if 'acabado_serie' in info.columns else pd.Series('normal', index=info.index)
    oracle = info['oracle_id'].astype(str) + '|' + acabado.astype(str)   # hermanas = otras impresiones, MISMO acabado
    gemela = info['carta_id'] if 'carta_id' in info.columns else pd.Series(info.index, index=info.index)
    set_cod = info['set_codigo']
    f = {
        'hermanas_cambio_7d': media_sin_mi(c7, oracle),
        'hermanas_cambio_30d': media_sin_mi(c30, oracle),
        'vs_hermanas_log_precio': log - media_sin_mi(log, oracle),
        # gemela: la MISMA impresión en el otro acabado (la normal de una foil y al revés)
        'gemela_cambio_7d': media_sin_mi(c7, gemela),
        'gemela_cambio_30d': media_sin_mi(c30, gemela),
        'vs_gemela_log_precio': log - media_sin_mi(log, gemela),     # la "prima foil" (o su inversa)
        'set_cambio_7d': media_sin_mi(c7, set_cod),
        'set_cambio_30d': media_sin_mi(c30, set_cod),
    }
    f.update(momento_de_funciones(series, c7, c30, info.loc[cols]))
    mercado7 = c7.median(axis=1)
    f['mercado_cambio_7d'] = pd.DataFrame(np.repeat(mercado7.to_numpy()[:, None], len(cols), axis=1),
                                          index=log.index, columns=cols)
    return {n: df.reindex(columns=series.columns).astype('float32') for n, df in f.items()}


def objetivos(series, horizontes=config.HORIZONTES):
    log = np.log(series)
    return {f'objetivo_{h}': log.shift(-h) - log for h in horizontes}


def datos_fijos(cartas, fecha_referencia):
    """
    Las features que NO cambian con el tiempo: tu idea de rareza, formatos y comunidad.
    Devuelve un DataFrame numérico con índice = scryfall_id.
    """
    c = cartas.set_index('scryfall_id')
    tipo = c['tipo'].fillna('')
    fijos = pd.DataFrame(index=c.index)
    fijos['rareza'] = c['rareza'].map(RAREZAS).fillna(1)
    fijos['cmc'] = c['cmc'].fillna(0)
    for nombre, patron in TIPOS.items():
        fijos[nombre] = tipo.str.contains(patron).astype('int8')
    fijos['sin_edhrec'] = c['edhrec_rank'].isna().astype('int8')                 # nadie la juega en Commander
    fijos['edhrec_log'] = np.log1p(c['edhrec_rank'].fillna(c['edhrec_rank'].max() or 50000))
    for col in ['reservada', 'reimpresion', 'game_changer', 'promo', 'n_formatos_legales']:
        fijos[col] = c[col]
    for col in [x for x in c.columns if x.startswith('legal_')]:
        fijos[col] = c[col]
    fijos['impresiones_log'] = np.log1p(c['n_impresiones'])                     # oferta
    acabado = c['acabado_serie'] if 'acabado_serie' in c.columns else pd.Series('normal', index=c.index)
    fijos['serie_foil'] = (acabado == 'foil').astype('int8')        # premium solo foil (raised foil, etc.)
    fijos['serie_etched'] = (acabado == 'etched').astype('int8')    # premium solo etched
    fijos = fijos.join(ediciones_especiales(c))
    funciones = funciones_de_carta(c)
    if not funciones.empty:
        fijos = fijos.join(funciones)
        fijos['n_funciones'] = funciones.sum(axis=1)
    fijos['antiguedad_dias'] = (pd.Timestamp(fecha_referencia) - pd.to_datetime(c['fecha_salida'])).dt.days.fillna(0)
    return fijos.astype('float32')


SET_TIPOS = ['expansion', 'core', 'masters', 'commander', 'draft_innovation', 'funny', 'box', 'promo']

# Lo que HACE la carta, leído de su texto. Cada función es un "tipo de mazo" al que sirve.
FUNCIONES = {
    'tutor': r'search your library for',
    'cementerio': r'graveyard',
    'molienda': r'\bmills?\b|into your graveyard',
    'robo': r'draws? (?:a|an|one|two|three|four|x|\w+) cards?',
    'fichas': r'creates? .{0,40}tokens?',
    'ramp': r'add \{|search your library for .{0,30}land',
    'contrahechizo': r'counter target',
    'eliminar': r'destroy target|exile target',
    'sacrificio': r'sacrific',
    'contadores': r'\+1/\+1 counter',
    'copiar': r'\bcop(?:y|ies)\b',
    'turno_extra': r'extra turn',
    'tierras': r'landfall|lands? (?:you control )?enters?',
    'artefactos': r'\bartifacts?\b',
    'encantamientos': r'\benchantments?\b',
    'vida': r'gains? \d+ life|lifelink',
    'gratis': r'without paying its mana cost',
    'evasion': r'flying|trample|menace|can\'t be blocked',
    # piezas de combo y motores (lo que más se dispara cuando sale un comandante nuevo)
    'enderezar': r'\buntap',
    'ganar_perder': r'wins? the game|loses? the game',
    'cada_oponente': r'each opponent',
    'doblar': r'\bdouble|twice that many',
    'reanimar': r'from (?:your|a) graveyard (?:on)?to the battlefield',
    'parpadeo': r'exile .{0,60}return .{0,40}to the battlefield',
    'descarte': r'\bdiscard',
    'equipo_aura': r'\bequip|enchant creature|attach',
    'tipal': r'choose a creature type|creature type of your choice',
    'cascada_tormenta': r'\bcascade|\bstorm\b|proliferate',
}


def funciones_de_carta(c):
    """Tabla 0/1 (cartas x funciones) a partir del texto. Vacía si el Parquet no trae 'texto'."""
    if 'texto' not in c.columns:
        return pd.DataFrame(index=c.index)
    texto = c['texto'].fillna('').str.lower()
    return pd.DataFrame({f'hace_{n}': texto.str.contains(patron, regex=True).astype('int8')
                         for n, patron in FUNCIONES.items()}, index=c.index)


def ediciones_especiales(c):
    """
    Qué tiene de especial ESTA impresión (no la carta): versiones showcase, sin borde, arte extendido,
    serializadas, Universes Beyond (sello triangular), solo foil... y de qué tipo de colección viene.
    Si el Parquet es de una exportación antigua sin estas columnas, se devuelven vacías y no pasa nada.
    """
    out = pd.DataFrame(index=c.index)
    if 'efectos_marco' not in c.columns:
        return out
    marco = c['efectos_marco'].fillna('')
    promo = c['tipos_promo'].fillna('')
    acabados = c['acabados'].fillna('')
    out['es_showcase'] = marco.str.contains('showcase').astype('int8')
    out['es_arte_extendido'] = marco.str.contains('extendedart').astype('int8')
    out['es_sin_borde'] = (c['borde'] == 'borderless').astype('int8')
    out['es_arte_completo'] = c['arte_completo'].fillna(0).astype('int8')
    out['es_serializada'] = promo.str.contains('serialized').astype('int8')
    out['es_foil_especial'] = promo.str.contains('foil').astype('int8')      # galaxyfoil, surgefoil...
    out['solo_foil'] = (acabados == 'foil').astype('int8')
    out['es_universes_beyond'] = (c['sello'] == 'triangle').astype('int8')
    out['es_secret_lair'] = (c['set_codigo'] == 'sld').astype('int8')
    for t in SET_TIPOS:
        out[f'set_{t}'] = (c['set_tipo'] == t).astype('int8')
    out['n_rasgos_especiales'] = out[['es_showcase', 'es_arte_extendido', 'es_sin_borde', 'es_arte_completo',
                                      'es_serializada', 'es_foil_especial', 'es_universes_beyond']].sum(axis=1)
    return out


def a_largo(anchos):
    """Diccionario de DataFrames anchos -> una tabla larga con una fila por (fecha, carta)."""
    return pd.concat({n: df.stack(future_stack=True) for n, df in anchos.items()}, axis=1)


def construir_tabla(series, cartas, todas=None):
    """Junta todo: una fila por (fecha, carta) con features + objetivos (+ contexto si se pasa 'todas')."""
    variables = features_de_series(series)
    if todas is not None:
        variables.update(features_de_contexto(series, todas, cartas))
    tabla = a_largo({**variables, **objetivos(series)})
    tabla.index.names = ['fecha', 'scryfall_id']
    tabla = tabla.dropna(subset=['cambio_30d']).reset_index()                    # los primeros 30 días no tienen pasado suficiente
    tabla['dia_semana'] = tabla['fecha'].dt.dayofweek.astype('int8')

    fijos = datos_fijos(cartas[cartas['scryfall_id'].isin(series.columns)], series.index.max())
    tabla = tabla.merge(fijos, left_on='scryfall_id', right_index=True, how='left')
    print(f'  Tabla: {len(tabla):,} filas x {tabla.shape[1]} columnas')
    return tabla


def columnas_x(tabla):
    """Las columnas que el modelo puede ver (todo menos identificadores y objetivos)."""
    return [c for c in tabla.columns if c not in ('fecha', 'scryfall_id') and not c.startswith('objetivo_')]
