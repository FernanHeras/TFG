"""
Vino Blanco - MODELOS BASE. Convertido el 22/11/2026 desde vinos.ipynb (celdas 1 y 2).
Mismos modelos, carga (calidad >= 7) y partición que el notebook; la medición es
la común del TFG (ver clasificacion_comun.py). En el notebook los modelos se
llamaban «Decision Tree» y «Random Forest»; aquí DT y RF, como en el Excel.
Requiere en la misma carpeta: medidores.py, clasificacion_comun.py y vinos_datos.py
"""
import clasificacion_comun as C
from vinos_datos import load_wine_dataset

if __name__ == "__main__":
    X, y = load_wine_dataset("Vino Blanco")
    C.ejecutar_base(__file__, "Vino Blanco", X, y)
