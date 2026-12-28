"""
Clusterización de imágenes Fashion-MNIST - MODELOS BASE.

Revisión 21/11/2026:
  - Medidores nuevos (CodeCarbon + Eco2AI + fórmula) desde medidores.py.
  - N_RUNS = 15 (N = 15), común a todo el TFG y definido en medidores.py.
  - Ruta bajo RUTA_DATOS (antes C:\\Users\\Admin\\Desktop\\Fashion-MINST, con errata).
  - Si no encuentra el CSV, se PARA. Antes generaba imágenes aleatorias y seguía.
  - DBSCAN base con eps por la heurística del codo, sin búsqueda escondida.
  - Cada run usa una submuestra distinta (antes 2500 de 2500: solo cambiaba el orden).

Revisión 06/12/2026:
  - Se pasan las etiquetas reales a clusterizacion_comun para calcular NMI, ARI y
    ACC, las métricas de DeepDPM (Ronen et al., CVPR 2022).
  - Por defecto usa los embeddings N2D de embeddings_n2d.py (ejecutarlo antes).
    Con TFG_ENTRADA=pixeles vuelve a los píxeles.

Requiere en la misma carpeta: medidores.py y clusterizacion_comun.py
"""
import os
import numpy as np
import pandas as pd

import medidores as M
import clusterizacion_comun as C

# --- CONFIGURACIÓN ---
N_MUESTRAS = 2500            # imágenes por run (acota el coste O(N^2) de Agglomerative)
N_POOL = 2 * N_MUESTRAS      # imágenes cargadas; cada run toma una submuestra distinta
K_BASE = 10                  # 10 clases de prenda
K_RANGO = (5, 15)            # rango que explora Optuna en el script optimizado


def cargar_fashion(n_filas, semilla=42, incluir_test=False):
    """Devuelve (X, y) con píxeles en [0, 1]. Compartida con los scripts de
    clasificación de imágenes. Con incluir_test=True añade fashion-mnist_test.csv si
    existe (70.000 imágenes, como N2D); lo usa embeddings_n2d.py."""
    print("\n" + "=" * 80)
    print(" CARGA: FASHION-MNIST")
    print("=" * 80)
    path = M.buscar_fichero(M.RUTA_DATOS, ["fashion-mnist_train.csv", "fashion-mnist_train"],
                            "fashion-mnist_train.csv")
    print(f"[PASO 1] Leyendo {path}")
    df = pd.read_csv(path)
    if incluir_test:
        p_test = os.path.join(M.RUTA_DATOS, "fashion-mnist_test.csv")
        if os.path.exists(p_test):
            print(f"[PASO 1b] Añadiendo {p_test}")
            df = pd.concat([df, pd.read_csv(p_test)], ignore_index=True)
        else:
            print("  [AVISO] No está fashion-mnist_test.csv: se usan solo las 60.000 imágenes de train.")
    print(f"  • Original: {df.shape[0]:,} filas × {df.shape[1]} columnas")
    if "label" in df.columns:
        y = df["label"].to_numpy()
        X = df.drop(columns="label").to_numpy()
    else:
        y = df.iloc[:, 0].to_numpy()
        X = df.iloc[:, 1:].to_numpy()
    if X.shape[1] != 784:
        print(f"  [AVISO] Se esperaban 784 píxeles y hay {X.shape[1]} columnas: revisa el fichero.")
    if len(X) > n_filas:
        idx = np.random.default_rng(semilla).choice(len(X), size=n_filas, replace=False)
        X, y = X[idx], y[idx]
    X = X.astype(np.float32) / 255.0
    print(f"  • Muestra: {X.shape[0]:,} imágenes × {X.shape[1]} píxeles | clases: {np.bincount(y)}")
    return X, y


if __name__ == "__main__":
    X_pool, y_pool = C.datos_imagen("Fashion-MNIST", cargar_fashion, N_POOL)
    C.ejecutar(__file__, "Fashion-MNIST", X_pool, N_MUESTRAS, optimizado=False,
               k_base=K_BASE, k_rango=K_RANGO, prefijo="Fashion_Cluster", y_pool=y_pool)
