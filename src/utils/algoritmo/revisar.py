"""
REVISOR DE ESTIRONES: ¿el modelo los habría visto venir?

Para cada carta de la lista busca su MAYOR estirón en 7 días y pregunta al modelo qué opinaba
el día antes de que empezara (y 3 días antes). Así se comprueba con casos reales que conoces.

    python -m algoritmo.revisar                         (las cartas de la lista de abajo)
    python -m algoritmo.revisar "Lively Dirge" "The Rack"

OJO al leerlo: si el estirón cae en el periodo de ENTRENAMIENTO, el modelo ya lo vio al aprender
(es como preguntar un examen que ya estudiaste). Solo es una prueba limpia si cae en el periodo de EXAMEN.

El contexto (hermanas, set, tribu, tipo de mazo, mercado) se recalcula EN ESA FECHA con todas las cartas:
usar el de hoy sería hacer trampa, porque incluiría el propio estirón de sus hermanas.
"""
import argparse

import numpy as np
import pandas as pd

from . import config, datos, features
from .predecir import predecir, _sin_dias_congelados

CARTAS_A_REVISAR = [
    'Lively Dirge',
    'The Destined White Mage',
    'Zoraline, Cosmos Caller',
    'The Rack',
    'Infernal Gasp',
    'Nihil Spellbomb',
]
H = 7


def _probabilidades(serie, carta, ctx):
    """Lo que dice el modelo con la serie hasta ese día: prob. de estirón y de subir > 20 %."""
    hasta, clave = serie.index[-1], carta['scryfall_id']
    contexto = {n: float(df.at[hasta, clave]) for n, df in ctx.items() if clave in df.columns}
    r = predecir(serie, carta, contexto_manual=contexto)
    if r['tipo'] == 'subidon':
        return r['probabilidad'], None
    if r['tipo'] == 'precio':
        return r.get('subidon', {}).get('probabilidad'), r.get('movimiento', {}).get('prob_subir')
    return None, None


def _origen_examen():
    fechas = pd.read_parquet(config.CARPETA_DATOS / 'precios.parquet', columns=['fecha'])['fecha']
    fechas = pd.Series(1, index=pd.DatetimeIndex(sorted(pd.to_datetime(fechas.unique()))))
    fechas = _sin_dias_congelados(fechas)
    return fechas.index[-config.DIAS_TEST - 1]


def main(nombres):
    print('Cargando todas las series (hace falta para el contexto, tarda un poco)...')
    cartas, todos_precios = datos.cargar()
    todas = datos.construir_series(todos_precios)
    del todos_precios
    cartas_series = datos.cartas_por_serie(cartas, todas)
    por_serie = cartas_series.set_index('scryfall_id')
    ruta_base = config.CARPETA_MODELOS / 'resultados_subidones.csv'
    base = (float(pd.read_csv(ruta_base, index_col=0).iloc[:, 0].get('subidones_reales_%', np.nan)) / 100
            if ruta_base.exists() else np.nan)
    origen = _origen_examen()
    print(f'Inicio del periodo de examen: {origen:%d-%m-%Y}. Estirón normal (cualquier carta): {base:.1%}')

    # 1) qué series hay que revisar (cada impresión, en cada acabado que tenga)
    grupos = []
    for nombre in nombres:
        cand = cartas[cartas['nombre'].str.lower() == nombre.lower()]
        if cand.empty:
            cand = cartas[cartas['nombre'].str.contains(nombre, case=False, regex=False)]
        filas = []
        for _, fila in cand.iterrows():
            cid = fila['scryfall_id']
            claves = [k for k in (cid, *(f'{cid}{datos.SEPARADOR}{a}' for a in ('foil', 'etched'))) if k in todas.columns]
            filas.append((fila, claves))
        grupos.append((nombre, filas))

    # 2) el contexto (hermanas, gemela, set, tribu, mercado) de TODAS esas series, de una vez y día a día.
    #    Cada día solo usa lo que se sabía hasta ese día, así que leer la fila del día X es lo mismo que
    #    calcularlo con los datos cortados en X (pero una vez en lugar de dos por impresión).
    claves = [k for _, filas in grupos for _, ks in filas for k in ks]
    print(f'Calculando el contexto de {len(claves)} series...')
    ctx = features.features_de_contexto(todas[claves], todas, cartas_series) if claves else {}

    for nombre, filas in grupos:
        if not filas:
            print(f'\n### {nombre}: no la encuentro')
            continue
        print(f'\n### {nombre} ({len(filas)} impresiones)')
        for fila, ks in filas:
            if not ks:
                print(f"  {fila['set_codigo'].upper():<6} {fila['rareza']:<9} sin precio suficiente")
            for clave in ks:
                _revisar_serie(clave, por_serie.loc[clave], todas, ctx, origen, base)


def _revisar_serie(clave, carta, todas, ctx, origen, base):
    acabado = carta['acabado_serie']
    etiqueta = f"  {carta['set_codigo'].upper():<6} {carta['rareza']:<9} {acabado:<7}"
    serie = todas[clave].dropna()
    if len(serie) < 10:
        print(f'{etiqueta} sin precio suficiente')
        return
    carta = carta.copy()
    carta['scryfall_id'] = clave
    log = np.log(serie)
    cambio = (log.shift(-H) - log).iloc[30:].dropna()     # el modelo necesita 30 días de pasado para opinar
    if cambio.empty:
        print(f'{etiqueta} historial demasiado corto para preguntar al modelo')
        return
    dia = cambio.idxmax()
    pos = serie.index.get_loc(dia)
    salto = np.exp(cambio.max()) - 1
    periodo = 'EXAMEN (prueba limpia)' if dia >= origen else 'entrenamiento (ya lo vio)'
    linea = (f'{etiqueta} {serie.iloc[pos]:.2f} € -> {serie.iloc[min(pos + H, len(serie) - 1)]:.2f} € '
             f'({salto:+.0%}) desde el {dia:%d-%m} | {periodo}')
    ahora_e, ahora_s = _probabilidades(serie.iloc[:pos + 1], carta.to_dict(), ctx)
    antes_e, _ = (_probabilidades(serie.iloc[:pos - 2], carta.to_dict(), ctx)
                  if pos >= 33 else (None, None))
    veces = f' (x{ahora_e / base:.1f} lo normal)' if ahora_e is not None and base == base and base > 0 else ''
    print(linea)
    print(f'           el día antes -> prob. estirón: {ahora_e}{veces} | prob. subir >20 %: {ahora_s}'
          f' | 3 días antes: {antes_e}')


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('nombres', nargs='*', default=CARTAS_A_REVISAR)
    main(a.parse_args().nombres)
