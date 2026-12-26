"""
vinos_datos.py - Carga de Wine Quality (vino blanco y tinto), igual que vinos.ipynb:
CSV de UCI con separador ';' y clase binaria «calidad >= 7».
Los ficheros winequality-white.csv y winequality-red.csv tienen que estar en RUTA_DATOS.
"""
import pandas as pd
import medidores as M

FICHEROS = {"Vino Blanco": "winequality-white.csv", "Vino Tinto": "winequality-red.csv"}


def load_wine_dataset(dataset):
    ruta = M.buscar_fichero(M.RUTA_DATOS, [FICHEROS[dataset]], f"el dataset de {dataset}")
    print(f"Cargando dataset de {dataset} desde: {ruta}...")
    df = pd.read_csv(ruta, sep=";")
    y = (df["quality"] >= 7).astype(int).values
    X = df.drop(columns=["quality"]).values
    return X, y
