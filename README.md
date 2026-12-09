<p align="center">
  <img src="src/resources/img/logo.png" alt="Scry N" width="360">
</p>

# Scry N

**Predicción del precio de las cartas de Magic: The Gathering a N días vista.**

Escribes el nombre de una carta, eliges la edición y Scry N te dice cuánto debería valer dentro de 1, 2, 7, 10 o 20 días, con un rango, y qué probabilidad tiene de **moverse más de un 20 % en la próxima semana**. El nombre viene de *scry*, la mecánica de Magic para mirar las cartas de arriba de la biblioteca antes de robarlas. Aquí se mira el precio, N días hacia delante.

Es el proyecto de Machine Learning del bootcamp de Data Science de The Bridge (Bilbao, 2026). La memoria completa está en [`src/memoria.ipynb`](src/memoria.ipynb).

---

## El problema

En Magic hay unas 100.000 impresiones distintas, cada una con su precio, y cambian a diario. Ese precio depende de muchas cosas: la rareza, la edición, si es foil, si se juega en torneos, si acaba de salir una carta que combina con ella. Quien compra, vende o tiene una colección quiere saber si una carta va a subir o a bajar.

El planteamiento inicial era predecir el precio exacto. No funcionó, y eso fue lo que dio forma al proyecto: **a corto plazo, el precio exacto de una carta es casi ruido**. Ningún modelo ganó al "mañana valdrá lo mismo que hoy". Así que cambió la pregunta:

> ¿Se moverá esta carta más de un 20 % en los próximos 7 días?

Esa pregunta sí se puede responder bastante mejor que por azar.

## Resultados

Examen temporal: los últimos 20 días de mercado, que los modelos nunca ven al entrenar. El dataset completo son 61.139 series de precio (101.170 en el detector de estirones).

| Detector | AUC | Solo volatilidad (referencia) | Acierto en el 1 % más señalado | Lo normal |
|---|---|---|---|---|
| Sube más de un 20 % en 7 días | **0,834** | 0,773 | **41,5 %** | 4,4 % |
| Baja más de un 20 % en 7 días | **0,871** | 0,831 | **30,9 %** | 2,3 % |
| Estirón de carta barata (+50 %, de 0,10 a 5 €) | **0,831** | 0,731 | **18,0 %** | 1,26 % |

- Entre el 1 % de cartas que el modelo marca como más probables de subir, sube de verdad el 41,5 %: **unas 9 veces más que una carta al azar**.
- Las probabilidades están **calibradas** (regresión isotónica). Si la web dice 5 %, pasa alrededor de un 5 % de las veces. Comprobado con 300 cartas al azar en la web en vivo: de media dice 4,7 % para subir y 2,7 % para bajar, y lo real es 4,4–4,9 % y 2,3–2,4 %.
- El precio con rango (LightGBM de cuantiles) empata con el modelo ingenuo. Aun así se muestra, porque el rango está bien calibrado: el precio real cae dentro el 84 % de las veces a 1 día y el 74 % a 20 días.
- Una red neuronal LSTM con las mismas pistas que LightGBM llega a resultados muy parecidos (sube 0,823, baja 0,863). Lo que manda es la información, no el tipo de modelo. Combinar LightGBM con la red mejora un poco más (0,836 y 0,872) y queda como siguiente paso.

<p align="center">
  <img src="src/resources/img/01_escalera_de_modelos.png" alt="Comparación de modelos" width="720">
</p>

## Cómo funciona

<p align="center">
  <img src="src/resources/img/arquitectura.png" alt="Arquitectura de Scry N" width="760">
</p>

1. **Datos.** Django descarga a diario las cartas de [Scryfall](https://scryfall.com/docs/api) (precio de hoy, rareza, edición, legalidades) y carga el histórico de unos 90 días de precios de Cardmarket desde [MTGJSON](https://mtgjson.com/). Todo se guarda en PostgreSQL.
2. **Exportación.** `exportar_dataset` vuelca la base de datos a dos Parquet: cartas y precios.
3. **Algoritmo.** El paquete `algoritmo/` es Python puro, sin Django. Limpia las series, construye la tabla de variables (más de 100 columnas por carta y día) y entrena los modelos.
4. **Nube.** El algoritmo y los modelos de producción van en una imagen Docker en **AWS Lambda** (eu-north-1, capa gratuita), detrás de una URL protegida con clave.
5. **Web.** El front de Django busca la carta y le pide la predicción a la Lambda. Si la nube no responde, predice en local con el mismo código.

### Los tres carriles

| Precio de la carta | Qué se predice |
|---|---|
| Desde 0,50 € | Precio con rango a 1, 2, 7, 10 y 20 días + probabilidad de moverse ±20 % en 7 días |
| De 0,10 a 5 € | Probabilidad de **estirón**: subir más de un 50 % (y al menos 0,10 €) en 7 días |
| Menos de 0,10 € | Granel: sin predicción. A ese precio un céntimo ya es un 10 % |

### Limpieza

- **Días congelados**: los días en que más del 80 % de las cartas repite exactamente el precio anterior no son mercado, sino que la fuente no se actualizó. Se eliminaron 15.
- **Sin fuga de información**: los filtros solo usan días de entrenamiento, los horizontes se cuentan en días de mercado y las variables de contexto se recalculan en cada fecha.
- **Foil y etched**: las 12.004 cartas que solo existen en foil o etched siguen ese precio. Las versiones foil de las cartas normales entran como 48.444 series aparte, con variables de su "gemela" no foil.

## Estructura del repositorio

```
scry-n/
├── README.md
├── requirements.txt              dependencias del proyecto (pip freeze)
├── .dockerignore                 qué entra en la imagen de la Lambda
└── src/
    ├── memoria.ipynb             memoria del proyecto
    ├── manage.py                 Django (se lanza desde src/)
    ├── .env.example              plantilla de variables de entorno
    ├── config/                   proyecto Django: ajustes y rutas
    ├── cartas/                   app Django: modelos, descargas, exportación, API y front
    ├── utils/
    │   ├── algoritmo/            datos, variables, modelos, validación, calibración y gráficas
    │   └── nube/                 Dockerfile y handler de AWS Lambda
    ├── data/
    │   ├── train.csv, test.csv   muestra de la tabla de entrenamiento (mismas columnas y corte)
    │   ├── exportados/           Parquet completos (no se suben: se regeneran)
    │   └── descargas/            descargas de Scryfall y MTGJSON (no se suben)
    ├── notebooks/
    │   ├── 01_datos_y_limpieza.ipynb
    │   └── 02_modelos_y_resultados.ipynb
    ├── model/
    │   ├── production/           modelos que usa la web y la Lambda (LightGBM + calibración)
    │   └── ...                   experimentos: redes LSTM y sus resultados
    └── resources/img/            gráficas, logo y diagrama
```

`train.csv` y `test.csv` son una **muestra**: la tabla completa son 2,9 millones de filas y no cabe en GitHub. Tienen exactamente las mismas columnas y el mismo corte por fecha que el entrenamiento real.

## Cómo ponerlo en marcha

Requisitos: Python 3.14, PostgreSQL y, para la nube, Docker y la AWS CLI.

```bash
python -m venv venv
venv\Scripts\activate                 # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt

cd src
copy .env.example .env                # y rellenar los valores
python manage.py migrate
```

### Datos

```bash
python manage.py cargar_historico     # histórico de precios de MTGJSON (una vez)
python manage.py actualizar_diario    # cartas y precio de hoy desde Scryfall (cada día)
python manage.py exportar_dataset     # -> src/data/exportados/*.parquet
```

### Entrenamiento

Desde `src/utils/`:

```bash
python -m algoritmo.entrenar --arima --movimientos --subidones           # LightGBM, ARIMA y detectores
python -m algoritmo.entrenar --sin-lightgbm --lstm-movimientos --lstm-contexto   # redes neuronales
python -m algoritmo.comite             # combinado LightGBM + LSTM y calibración
python -m algoritmo.graficas           # gráficas en src/resources/img/
python -m algoritmo.exportar_muestra   # train.csv y test.csv en src/data/
python -m algoritmo.ver_carta "Sheoldred"   # predicción de una carta en la terminal
```

Las redes neuronales usan Keras sobre PyTorch (`KERAS_BACKEND=torch`).

### Web

```bash
cd src
python manage.py runserver
```

Abre http://127.0.0.1:8000. Con `USAR_NUBE=1` en el `.env`, las predicciones se calculan en AWS Lambda; con `USAR_NUBE=0`, en local.

### Nube (AWS Lambda)

Desde la raíz del repositorio:

```bash
docker build --platform linux/amd64 --provenance=false -f src/utils/nube/Dockerfile -t magic-predictor .
docker tag magic-predictor:latest <cuenta>.dkr.ecr.eu-north-1.amazonaws.com/magic-predictor:latest
docker push <cuenta>.dkr.ecr.eu-north-1.amazonaws.com/magic-predictor:latest
```

La Lambda (2048 MB, 1 minuto) lee la clave de la variable `CLAVE` y solo responde a peticiones con la cabecera `x-clave` correcta.

## Tecnologías

Python · Django · PostgreSQL · pandas · LightGBM · scikit-learn · statsmodels (ARIMA) · Keras sobre PyTorch (LSTM) · Docker · AWS Lambda y ECR · Scryfall API · MTGJSON

## Limitaciones y siguientes pasos

- **Poca historia**: unos 90 días de precios. Con más historia ganarían sobre todo la LSTM y el detector de estirones.
- **Bans**: hoy no se usan porque la base de datos solo guarda la legalidad actual, y usarla sería fuga de información. Plan: guardar el historial de cambios de legalidad, tratar el ban como un evento (días desde el ban, formato) y, más adelante, estimar el riesgo de ban con el metajuego y las noticias.
- **Combinado en la web**: LightGBM + LSTM gana en el examen, pero meter la red en la Lambda exige PyTorch en la imagen.
- **Afinar los objetivos**: precio suavizado (mediana de varios días) y "estirón" como superar el máximo reciente, no rebotar tras una caída.
- **Optuna** para ajustar hiperparámetros y la web completa desplegada en la nube.

## Autor

**Andoni Valverde** · Bootcamp de Data Science, The Bridge (Bilbao), 2026

Datos de cartas e imágenes: Scryfall. Histórico de precios: MTGJSON / Cardmarket. Magic: The Gathering es una marca de Wizards of the Coast. Este proyecto no está afiliado a ellos.
