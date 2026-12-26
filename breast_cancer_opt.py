"""
Breast Cancer - MODELOS OPTIMIZADOS CON OPTUNA. Convertido el 22/11/2026 desde breast_canc.ipynb (celdas 0 y 1).
Mismos objetivos de Optuna (10 pruebas, validación cruzada de 3 particiones) y
partición que el notebook; solo se mide la búsqueda. Requiere en la misma
carpeta: medidores.py y clasificacion_comun.py
"""
from sklearn.datasets import load_breast_cancer
import clasificacion_comun as C

if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    C.ejecutar_optuna(__file__, "Breast Cancer", X, y)
