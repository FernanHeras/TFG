"""
Clusterización de imágenes USPS - MODELOS BASE.

Nuevo (06/12/2026). Mismo diseño que imagen_clust_base.py (Fashion-MNIST): mismos
cuatro algoritmos, misma submuestra por run, mismas métricas (NMI, ARI y ACC,
como en la tabla 1 de DeepDPM, Ronen et al., CVPR 2022).

Datos: 9.298 dígitos manuscritos de 16×16 píxeles (256 variables), 10 clases.
Referencia del conjunto: Hull, J. J. (1994). A database for handwritten text
recognition research. IEEE TPAMI 16(5), 550-554.

De dónde los saca, por orden:
  1) Ficheros de LIBSVM en RUTA_DATOS o en una subcarpeta 'usps': 'usps' (o
     'usps.bz2') y 'usps.t' (o 'usps.t.bz2'). Se descargan de la página de conjuntos de LIBSVM
     (apartado multiclass, 'usps'). Etiquetas 1-10 y píxeles en [-1, 1].
  2) Si no están, intenta OpenML ('usps') y lo guarda en RUTA_DATOS\\openml_cache.
     Si tampoco funciona, se PARA y lo dice.

Los píxeles se reescalan a [0, 1] para que la entrada tenga la misma forma que
Fashion-MNIST y MNIST (después el StandardScaler común los estandariza igual).

Requiere en la misma carpeta: medidores.py y clusterizacion_comun.py

Por defecto usa los embeddings N2D de embeddings_n2d.py (ejecutarlo antes);
con TFG_ENTRADA=pixeles, los píxeles.
"""
import os
import numpy as np

import medidores as M
import clusterizacion_comun as C

# --- CONFIGURACIÓN (la misma que Fashion-MNIST) ---
N_MUESTRAS = 2500            # imágenes por run (acota el coste O(N^2) de Agglomerative)
N_POOL = 2 * N_MUESTRAS      # imágenes cargadas; cada run toma una submuestra distinta
K_BASE = 10                  # 10 dígitos
K_RANGO = (5, 15)            # rango que explora Optuna en el script optimizado
CACHE_OPENML = os.path.join(M.RUTA_DATOS, "openml_cache")


# Carpetas donde se buscan los ficheros de LIBSVM: la del proyecto y, por comodidad,
# una subcarpeta 'usps' o 'USPS' dentro de ella.
# (También 'usps.t', porque al descomprimir 'usps.t.bz2' Windows crea una carpeta con ese nombre.)
CARPETAS_USPS = [M.RUTA_DATOS, os.path.join(M.RUTA_DATOS, "usps"), os.path.join(M.RUTA_DATOS, "USPS"),
                 os.path.join(M.RUTA_DATOS, "usps.t")]


def _primero_que_exista(nombres):
    """Primer FICHERO que exista (una carpeta llamada 'usps' no cuenta)."""
    for carpeta in CARPETAS_USPS:
        for n in nombres:
            p = os.path.join(carpeta, n)
            if os.path.isfile(p):
                return p
    return None


def _leer_libsvm():
    """Une train y test de LIBSVM. Devuelve (X, y) o None si no están."""
    from sklearn.datasets import load_svmlight_file
    tr = _primero_que_exista(["usps", "usps.bz2"])
    te = _primero_que_exista(["usps.t", "usps.t.bz2"])
    if tr is None:
        return None
    partes = [tr] + ([te] if te else [])
    Xs, ys = [], []
    for p in partes:
        print(f"[PASO 1] Leyendo {p}")
        Xp, yp = load_svmlight_file(p, n_features=256)   # .bz2 se descomprime solo
        Xs.append(Xp.toarray())
        ys.append(yp)
    if te is None:
        print("  [AVISO] No está 'usps.t': solo se usa la parte de entrenamiento (7.291 imágenes).")
    return np.vstack(Xs), np.concatenate(ys)


def _leer_openml():
    from sklearn.datasets import fetch_openml
    print(f"[PASO 1] No están los ficheros de LIBSVM: se intenta OpenML 'usps' (caché en {CACHE_OPENML})")
    d = fetch_openml("usps", data_home=CACHE_OPENML, as_frame=False)
    return np.asarray(d.data, dtype=float), np.asarray(d.target)


def cargar_usps(n_filas, semilla=42):
    """Devuelve (X, y) con píxeles en [0, 1] y etiquetas 0-9."""
    print("\n" + "=" * 80)
    print(" CARGA: USPS")
    print("=" * 80)
    datos = _leer_libsvm()
    if datos is None:
        try:
            datos = _leer_openml()
        except Exception as e:
            raise FileNotFoundError(
                f"No se encuentra USPS ({type(e).__name__}: {e}).\n"
                f"Descarga 'usps.bz2' y 'usps.t.bz2' de la página de conjuntos de LIBSVM "
                f"(multiclass) y déjalos en {M.RUTA_DATOS} o en {CARPETAS_USPS[1]}") from e
    X, y = datos
    y = np.asarray(y).astype(float).astype(int)
    if y.min() == 1:            # LIBSVM numera las clases de 1 a 10
        y = y - 1
    print(f"  • Original: {X.shape[0]:,} imágenes × {X.shape[1]} píxeles")
    if X.shape[1] != 256:
        print(f"  [AVISO] Se esperaban 256 píxeles (16×16) y hay {X.shape[1]} columnas: revisa el fichero.")
    if len(X) > n_filas:
        idx = np.random.default_rng(semilla).choice(len(X), size=n_filas, replace=False)
        X, y = X[idx], y[idx]
    lo, hi = float(X.min()), float(X.max())
    X = ((X - lo) / (hi - lo if hi > lo else 1.0)).astype(np.float32)   # a [0, 1]
    print(f"  • Muestra: {X.shape[0]:,} imágenes × {X.shape[1]} píxeles | clases: {np.bincount(y)}")
    return X, y


if __name__ == "__main__":
    X_pool, y_pool = C.datos_imagen("USPS", cargar_usps, N_POOL)
    C.ejecutar(__file__, "USPS", X_pool, N_MUESTRAS, optimizado=False,
               k_base=K_BASE, k_rango=K_RANGO, prefijo="USPS_Cluster", y_pool=y_pool)
