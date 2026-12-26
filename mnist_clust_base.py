"""
Clusterización de imágenes MNIST - MODELOS BASE.

Nuevo (06/12/2026). Mismo diseño que imagen_clust_base.py (Fashion-MNIST): mismos
cuatro algoritmos, misma submuestra por run, mismas métricas (NMI, ARI y ACC,
como en la tabla 1 de DeepDPM, Ronen et al., CVPR 2022).

Datos: 70.000 dígitos manuscritos de 28×28 píxeles, 10 clases.
De dónde los saca, por orden:
  1) mnist_train.csv en RUTA_DATOS, con el formato de Kaggle (columna 'label' y
     784 píxeles), el mismo que el CSV de Fashion-MNIST.
  2) Si no existe, los descarga de OpenML ('mnist_784', versión 1) la primera vez y
     los guarda en RUTA_DATOS\\openml_cache. Las siguientes veces no necesita
     internet. Para el servidor, copia esa carpeta junto a los scripts.

Requiere en la misma carpeta: medidores.py y clusterizacion_comun.py

Por defecto usa los embeddings N2D de embeddings_n2d.py (ejecutarlo antes);
con TFG_ENTRADA=pixeles, los píxeles.
"""
import os
import numpy as np
import pandas as pd

import medidores as M
import clusterizacion_comun as C

# --- CONFIGURACIÓN (la misma que Fashion-MNIST) ---
N_MUESTRAS = 2500            # imágenes por run (acota el coste O(N^2) de Agglomerative)
N_POOL = 2 * N_MUESTRAS      # imágenes cargadas; cada run toma una submuestra distinta
K_BASE = 10                  # 10 dígitos
K_RANGO = (5, 15)            # rango que explora Optuna en el script optimizado
CACHE_OPENML = os.path.join(M.RUTA_DATOS, "openml_cache")


def cargar_mnist(n_filas, semilla=42):
    """Devuelve (X, y) con píxeles en [0, 1] y etiquetas 0-9."""
    print("\n" + "=" * 80)
    print(" CARGA: MNIST")
    print("=" * 80)
    try:
        path = M.buscar_fichero(M.RUTA_DATOS, ["mnist_train.csv"], "mnist_train.csv")
    except FileNotFoundError:
        path = None
    if path:
        print(f"[PASO 1] Leyendo {path}")
        df = pd.read_csv(path)
        if "label" in df.columns:
            y = df["label"].to_numpy()
            X = df.drop(columns="label").to_numpy()
        else:
            y = df.iloc[:, 0].to_numpy()
            X = df.iloc[:, 1:].to_numpy()
    else:
        from sklearn.datasets import fetch_openml
        print(f"[PASO 1] No hay mnist_train.csv: se usa OpenML 'mnist_784' (caché en {CACHE_OPENML})")
        d = fetch_openml("mnist_784", version=1, data_home=CACHE_OPENML, as_frame=False)
        X, y = np.asarray(d.data), np.asarray(d.target).astype(int)
    print(f"  • Original: {X.shape[0]:,} imágenes × {X.shape[1]} píxeles")
    if X.shape[1] != 784:
        print(f"  [AVISO] Se esperaban 784 píxeles y hay {X.shape[1]} columnas: revisa el fichero.")
    if len(X) > n_filas:
        idx = np.random.default_rng(semilla).choice(len(X), size=n_filas, replace=False)
        X, y = X[idx], y[idx]
    X = X.astype(np.float32) / 255.0
    y = y.astype(int)
    print(f"  • Muestra: {X.shape[0]:,} imágenes × {X.shape[1]} píxeles | clases: {np.bincount(y)}")
    return X, y


if __name__ == "__main__":
    X_pool, y_pool = C.datos_imagen("MNIST", cargar_mnist, N_POOL)
    C.ejecutar(__file__, "MNIST", X_pool, N_MUESTRAS, optimizado=False,
               k_base=K_BASE, k_rango=K_RANGO, prefijo="MNIST_Cluster", y_pool=y_pool)
