"""
Adults (Census Income) - MODELOS BASE. Convertido el 22/11/2026 desde adults.ipynb
(celda 0). Mismos modelos, partición y preprocesado que el notebook; la medición es
la común del TFG (ver clasificacion_comun.py).

Novedad: el conjunto se descarga de UCI la primera vez y se guarda en RUTA_DATOS
(adult.data y adult.test), de modo que las ejecuciones siguientes no dependen de
internet. Requiere en la misma carpeta: medidores.py y clasificacion_comun.py
"""
import os
import urllib.request
import pandas as pd
from sklearn.preprocessing import LabelEncoder

import medidores as M
import clasificacion_comun as C

URLS = {"adult.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
        "adult.test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"}


def _fichero(nombre):
    local = os.path.join(M.RUTA_DATOS, nombre)
    if not os.path.exists(local):
        print(f"Descargando {nombre} desde UCI (solo la primera vez)...")
        urllib.request.urlretrieve(URLS[nombre], local)
    return local


def load_adult_dataset():
    """Carga y prepara el conjunto de datos Adults (igual que en adults.ipynb)"""
    columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num',
               'marital-status', 'occupation', 'relationship', 'race', 'sex',
               'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
    train_data = pd.read_csv(_fichero("adult.data"), names=columns, skipinitialspace=True, na_values='?')
    test_data = pd.read_csv(_fichero("adult.test"), names=columns, skipinitialspace=True, skiprows=1, na_values='?')
    data = pd.concat([train_data, test_data], ignore_index=True)
    data = data.dropna()

    X = data.drop('income', axis=1)
    y = data['income'].apply(lambda x: 1 if '>50K' in str(x) else 0).values

    le = LabelEncoder()
    for column in X.select_dtypes(include=['object']).columns:
        X[column] = le.fit_transform(X[column])

    print(f"Dataset cargado correctamente: {X.shape[0]} observaciones, {X.shape[1]} características.")
    return X.values, y


if __name__ == "__main__":
    X, y = load_adult_dataset()
    C.ejecutar_base(__file__, "Adults", X, y)
