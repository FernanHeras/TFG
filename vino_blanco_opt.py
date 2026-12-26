"""
Vino Blanco - MODELOS OPTIMIZADOS CON OPTUNA. Convertido el 22/11/2026 desde vinos.ipynb (celdas 1 y 2).
Los objetivos de Optuna del notebook son idénticos a los de Digits y Breast Cancer
(los de clasificacion_comun.py). Solo se mide la búsqueda.
Requiere en la misma carpeta: medidores.py, clasificacion_comun.py y vinos_datos.py
"""
import clasificacion_comun as C
from vinos_datos import load_wine_dataset

if __name__ == "__main__":
    X, y = load_wine_dataset("Vino Blanco")
    C.ejecutar_optuna(__file__, "Vino Blanco", X, y)
