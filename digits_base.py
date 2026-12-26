"""
Digits - MODELOS BASE. Convertido el 22/11/2026 desde digits.ipynb (celdas 1 y 2).
Mismos modelos y partición que el notebook; la medición es la común del TFG
(ver clasificacion_comun.py). Requiere en la misma carpeta: medidores.py y
clasificacion_comun.py
"""
from sklearn.datasets import load_digits
import clasificacion_comun as C

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    C.ejecutar_base(__file__, "Digits", X, y)
