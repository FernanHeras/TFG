"""
Breast Cancer - MODELOS BASE. Convertido el 22/11/2026 desde breast_canc.ipynb (celdas 0 y 1).
Mismos modelos y partición que el notebook; la medición es la común del TFG
(ver clasificacion_comun.py). Requiere en la misma carpeta: medidores.py y
clasificacion_comun.py
"""
from sklearn.datasets import load_breast_cancer
import clasificacion_comun as C

if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    C.ejecutar_base(__file__, "Breast Cancer", X, y)
