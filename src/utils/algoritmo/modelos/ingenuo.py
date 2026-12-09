"""El modelo tonto: dentro de h días, el precio será el de hoy. En log-cambio, eso es predecir siempre 0."""
import numpy as np


def entrenar(train):
    return None                                   # no aprende nada


def predecir(modelo, tabla, horizonte):
    return np.zeros(len(tabla))                   # cambio 0 = mismo precio que hoy
