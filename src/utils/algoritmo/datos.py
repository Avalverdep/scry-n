"""PASO 1. Cargar los Parquet y convertir los precios en series temporales."""
import numpy as np
import pandas as pd

from . import config


ACABADOS = {'eur': 'normal', 'eur_foil': 'foil', 'eur_etched': 'etched'}
SEPARADOR = '|'      # las series extra se llaman 'scryfall_id|foil' o 'scryfall_id|etched'


def cargar(carpeta=config.CARPETA_DATOS):
    """Lee cartas.parquet y precios.parquet. Devuelve (cartas, precios)."""
    cartas = pd.read_parquet(carpeta / 'cartas.parquet')
    precios = pd.read_parquet(carpeta / 'precios.parquet')
    precios = precios[[c for c in ['scryfall_id', 'fecha', 'fuente', *ACABADOS] if c in precios.columns]]
    precios['fecha'] = pd.to_datetime(precios['fecha'])
    return cartas, precios


def elegir_acabado(precios):
    """
    Qué precio sigue cada carta. Casi todas: el NORMAL. Pero las versiones premium que solo existen en foil
    o en etched (raised foil, serializadas, Secret Lair foil...) no tienen precio normal: para esas se sigue
    su precio foil o etched. Regla: el normal, salvo que tenga menos de la mitad de días que el que más tenga.
    Devuelve una Serie: scryfall_id -> 'eur' / 'eur_foil' / 'eur_etched'.
    """
    columnas = [c for c in ACABADOS if c in precios.columns]
    dias = precios.groupby('scryfall_id')[columnas].count()
    mejor = dias.idxmax(axis=1)
    if 'eur' in columnas:
        mejor = mejor.where(dias['eur'] < 0.5 * dias.max(axis=1), 'eur')
    return mejor


def precio_elegido(precios, eleccion=None):
    """Añade a los precios la columna 'precio' con el acabado que toca a cada carta."""
    eleccion = elegir_acabado(precios) if eleccion is None else eleccion
    col = precios['scryfall_id'].map(eleccion).fillna('eur')
    p = precios.copy()
    p['precio'] = np.nan
    for c in [c for c in ACABADOS if c in p.columns]:
        m = col == c
        p.loc[m, 'precio'] = p.loc[m, c]
    return p, eleccion


def _pivotar(p, columna):
    """Formato largo -> ancho para una columna de precio. Si un día hay dos fuentes, manda 'mtgjson'."""
    p = p[p[columna] > 0]
    p = (p.assign(orden=(p['fuente'] != 'mtgjson').astype(int))      # 0 = mtgjson, 1 = scryfall
           .sort_values('orden')
           .drop_duplicates(['scryfall_id', 'fecha'], keep='first'))
    return p.pivot(index='fecha', columns='scryfall_id', values=columna)


def construir_series(precios, con_extras=config.INCLUIR_FOILS):
    """
    De formato largo (una fila por carta y día) a formato ANCHO:
        filas = fechas (todas, día a día), columnas = SERIES, valores = precio en €.
    - Serie PRINCIPAL de cada carta (columna = su scryfall_id): su precio NORMAL, salvo las premium solo foil /
      etched, que siguen ese (elegir_acabado).
    - Series EXTRA (si con_extras): la versión foil / etched de las cartas que también existen en normal.
      En el mercado son OTRO producto (otro precio, otro comprador), así que son otra serie, con su propio
      nombre: 'scryfall_id|foil'. Nunca entra la misma serie dos veces: cada (carta, acabado) es única, y las
      premium solo foil no tienen extra (su foil ya es la principal).
    - Si un día hay precio de las dos fuentes, manda 'mtgjson' (es la del histórico) y si no, 'scryfall'.
    - Los huecos cortos (hasta HUECO_MAXIMO días) se rellenan con el último precio conocido.
    - Se QUITAN los días "congelados": días en los que la fuente no se actualizó y prácticamente ninguna carta
      cambió de precio. No son días de mercado real; dejarlos enseña al modelo un fallo de los datos.
      Es como en bolsa con los fines de semana: las series cuentan solo los días en los que hubo mercado.
    """
    p, eleccion = precio_elegido(precios)
    principal = _pivotar(p.dropna(subset=['precio']), 'precio')
    acabado = eleccion.map(ACABADOS).to_dict()
    partes = [principal]
    if con_extras:
        for col, nombre in ACABADOS.items():
            if col not in p.columns:
                continue
            q = p.loc[p[col].notna() & (p['scryfall_id'].map(eleccion) != col), ['scryfall_id', 'fecha', 'fuente', col]]
            dias = q.groupby('scryfall_id')['fecha'].nunique()
            q = q[q['scryfall_id'].isin(dias.index[dias >= config.MIN_DIAS_HISTORIAL])]   # sin historial: ni se mira
            if q.empty:
                continue
            extra = _pivotar(q, col)
            extra.columns = extra.columns + SEPARADOR + nombre
            acabado.update(dict.fromkeys(extra.columns, nombre))
            partes.append(extra)
    del p
    series = pd.concat(partes, axis=1).sort_index()
    series = series.ffill(limit=config.HUECO_MAXIMO).astype('float32')

    base = series[principal.columns]           # los días congelados se miden con las series principales
    sin_cambio = (base.diff().abs() < 1e-6).sum(axis=1) / base.notna().sum(axis=1).clip(lower=1)
    congelados = sin_cambio.index[sin_cambio >= config.UMBRAL_CONGELADO]
    if len(congelados):
        print(f'  Quitando {len(congelados)} días congelados (la fuente no se actualizó): '
              + ', '.join(f'{d:%d-%m}' for d in congelados))
    series = series.drop(index=congelados)
    series.attrs['congelados'] = list(congelados)     # se guardan para quitarlos igual al predecir
    series.attrs['acabado'] = acabado                 # qué precio sigue cada serie: normal / foil / etched
    n_premium = int((eleccion != 'eur').sum())
    if n_premium:
        print(f'  {n_premium:,} cartas premium (solo foil / etched) siguen su precio foil o etched')
    n_extra = series.shape[1] - principal.shape[1]
    if n_extra:
        print(f'  {n_extra:,} series extra: la versión foil / etched de cartas que también existen en normal')
    return series


def es_principal(columnas):
    """True para las series principales (scryfall_id a secas), False para las extra ('id|foil')."""
    return ~pd.Index(columnas).astype(str).str.contains(SEPARADOR, regex=False)


def cartas_por_serie(cartas, series):
    """
    Una fila por SERIE (no por carta): la versión foil de una carta hereda todos sus datos (rareza, texto,
    set...), cambia solo 'acabado_serie'. Así todo lo demás funciona igual con las series extra.
      scryfall_id   -> el nombre de la serie ('abc' o 'abc|foil')
      carta_id      -> el scryfall_id de verdad ('abc' en los dos casos): sirve para encontrar a la gemela
    """
    claves = pd.Series(series.columns, index=series.columns)
    carta_id = claves.str.split(SEPARADOR, regex=False).str[0]
    info = cartas.drop_duplicates('scryfall_id').set_index('scryfall_id')
    carta_id = carta_id[carta_id.isin(info.index)]
    salida = info.loc[carta_id.to_numpy()].reset_index(drop=True)
    salida.insert(0, 'scryfall_id', carta_id.index.to_numpy())
    salida.insert(1, 'carta_id', carta_id.to_numpy())
    acabado = series.attrs.get('acabado', {})
    salida['acabado_serie'] = salida['scryfall_id'].map(acabado).fillna('normal')
    return salida


def series_de_una_carta(precios):
    """
    Para predecir UNA carta (Django, ver_carta): sus precios en largo -> {acabado: serie de precios}.
    Solo los acabados con precio. El primero es el principal (el que sigue la carta por defecto).
    """
    _, eleccion = precio_elegido(precios)
    principal = eleccion.iloc[0] if len(eleccion) else 'eur'
    salida = {}
    for col in sorted([c for c in ACABADOS if c in precios.columns], key=lambda c: c != principal):
        q = precios.dropna(subset=[col])
        if q.empty:
            continue
        serie = _pivotar(q, col).iloc[:, 0].sort_index()
        salida[ACABADOS[col]] = serie
    return salida


def filtrar(series, cartas, muestra=config.MUESTRA_CARTAS, semilla=config.SEMILLA,
            precio_min=config.PRECIO_MINIMO, precio_max=None):
    """
    PROTOCOLO DE LIMPIEZA. Cada regla imprime cuántas cartas quita, para poder contarlo en la defensa.
      0. (ya hecho en construir_series) días congelados de la fuente fuera; huecos de hasta 3 días rellenados
         con el último precio conocido (solo mira al pasado, no hay fuga de información)
      1. quitar los primeros días en los que todavía casi ninguna carta tiene precio
      2. quitar cartas digitales (MTGO / Arena): no tienen precio en Cardmarket
      3. quitar cartas con poco historial (menos de MIN_DIAS_HISTORIAL días con precio)
      4. quedarse con las cartas cuyo precio medio esté en el rango [precio_min, precio_max), calculado SOLO
         con los días de entrenamiento (si se usara el periodo de examen, elegiríamos mirando el futuro).
         Por defecto: las de PRECIO_MINIMO para arriba. Para el detector de subidones: las baratas.
      5. quitar cartas con algún hueco largo sin precio (la serie tiene que estar completa)
      6. si hay muestra, coger ese número de cartas al azar
    """
    def informe(paso, antes, despues):
        print(f'  {paso:<45} {antes:>7,} -> {despues:>7,}  (fuera {antes - despues:,})')

    con_dato = series.loc[:, es_principal(series.columns)].notna().mean(axis=1)
    series = series.loc[con_dato[con_dato >= 0.5].index.min():]                          # 1

    n = series.shape[1]
    digitales = set(cartas.loc[cartas['digital'] == 1, 'scryfall_id'])
    series = series[[c for c in series.columns if c not in digitales]]
    informe('2. digitales', n, series.shape[1])                                            # 2

    n = series.shape[1]
    series = series.loc[:, series.notna().sum() >= config.MIN_DIAS_HISTORIAL]
    informe(f'3. menos de {config.MIN_DIAS_HISTORIAL} días de historial', n, series.shape[1])   # 3

    n = series.shape[1]
    media_entreno = series.iloc[:-config.DIAS_TEST].mean()
    dentro = media_entreno >= precio_min
    if precio_max is not None:
        dentro &= media_entreno < precio_max
    series = series.loc[:, dentro]
    rango = f'{precio_min:.2f} €' + (f' - {precio_max:.2f} €' if precio_max else ' o más')
    informe(f'4. fuera del rango de precio ({rango})', n, series.shape[1])                 # 4

    n = series.shape[1]
    series = series.dropna(axis=1)
    informe('5. con huecos largos', n, series.shape[1])                                    # 5

    if muestra and series.shape[1] > muestra:                                              # 6
        elegidas = series.columns.to_series().sample(muestra, random_state=semilla)
        series = series[elegidas]
        print(f'  6. muestra al azar: {muestra:,} cartas')
    print(f'  => {series.shape[1]:,} cartas x {series.shape[0]} días '
          f'({series.index.min():%d-%m} a {series.index.max():%d-%m})')
    return series
