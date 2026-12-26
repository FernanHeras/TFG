"""
clusterizacion_comun.py - Lógica compartida por los scripts de clusterización
de imágenes (Fashion-MNIST, MNIST y USPS; base y optimizado).

Los scripts repetían el mismo bucle casi línea a línea; aquí se escribe una sola
vez, de modo que una corrección se aplica a todos. Cada script solo aporta su
cargador de datos y sus rangos de hiperparámetros.

Revisión 06/12/2026 - métricas de calidad
-----------------------------------------
Se informan las métricas de DeepDPM (Ronen, Finder y Freifeld, CVPR 2022,
tabla 1), el paper de referencia para los tres conjuntos de imágenes:
  - NMI (Normalized Mutual Information)
  - ARI (Adjusted Rand Index)
  - ACC (clustering accuracy, con emparejamiento húngaro clusters-clases)
Las tres comparan los clusters con las etiquetas reales, así que se calculan
FUERA de la ventana medida y nunca intervienen en la búsqueda.

La búsqueda de Optuna sigue maximizando la silueta: es la métrica no supervisada
habitual para seleccionar modelos, mientras que NMI/ACC/ARI son supervisadas y no
sirven para eso (DeepDPM, pág. 8). Usar las etiquetas para elegir hiperparámetros
sería hacer trampa en un método no supervisado. La mejor silueta de la búsqueda
queda en la columna Notas.

Revisión 06/12/2026 - entrada N2D (autoencoder + UMAP)
------------------------------------------------------
Por defecto los modelos ya no trabajan sobre los píxeles sino sobre los embeddings
de N2D que calcula embeddings_n2d.py (10 dimensiones por imagen), como en DeepDPM:
"All the methods used the same (and fixed) data embeddings as input" (pág. 6).
Los embeddings no se estandarizan (N2D aplica el GMM directamente sobre la salida
de UMAP). Para volver a los píxeles: variable de entorno TFG_ENTRADA=pixeles.
Los resultados con embeddings van a CSV propios (resultados_<script>_n2d.csv) y
el dataset aparece como "<nombre> (N2D)".

Debe estar en la misma carpeta que medidores.py y los scripts.
"""
import gc
import os
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, normalized_mutual_info_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
from scipy.optimize import linear_sum_assignment

import medidores as M

MODELOS = ["K-Means", "DBSCAN", "Agglomerative", "GMM"]
DBSCAN_MIN_SAMPLES_BASE = 5
NAN = float("nan")

# Restricciones de la búsqueda optimizada (22/11/2026). Sin ellas, maximizar la
# silueta daba soluciones degeneradas: un cluster gigante más unos pocos puntos
# aislados (Agglomerative) o casi todo declarado ruido (DBSCAN, hasta el 87 %).
MIN_FRAC_CLUSTER = 0.02   # ningún cluster puede tener menos del 2 % de los puntos
MAX_FRAC_RUIDO = 0.20     # DBSCAN no puede declarar ruido más del 20 % de los puntos


# =====================================================================
# ENTRADA: EMBEDDINGS N2D O PÍXELES
# =====================================================================
ENTRADA = os.environ.get("TFG_ENTRADA", "n2d").strip().lower()      # "n2d" o "pixeles"
if ENTRADA not in ("n2d", "pixeles"):
    raise ValueError(f"TFG_ENTRADA={ENTRADA!r}: usa 'n2d' o 'pixeles'")
CLAVES_N2D = {"Fashion-MNIST": "fashion", "MNIST": "mnist", "USPS": "usps"}
# En la prueba de ejecutar_noche.py (TFG_SUFIJO_CSV=_PRUEBA) se usan embeddings de prueba
SUFIJO_N2D = "_PRUEBA" if os.environ.get("TFG_SUFIJO_CSV", "").endswith("_PRUEBA") else ""


def ruta_n2d(clave):
    return os.path.join(M.RUTA_DATOS, "embeddings_n2d", f"{clave}_n2d{SUFIJO_N2D}.npz")


def datos_imagen(dataset, cargar_pixeles, n_pool, semilla=42):
    """Devuelve (X_pool, y_pool) con n_pool filas, según TFG_ENTRADA:
    - n2d (por defecto): embeddings de embeddings_n2d.py, calculados sobre el dataset
      completo; aquí solo se toma la submuestra del pool.
    - pixeles: cargar_pixeles(n_pool), como hasta ahora."""
    if ENTRADA == "pixeles":
        return cargar_pixeles(n_pool)
    import json
    path = ruta_n2d(CLAVES_N2D[dataset])
    print("\n" + "=" * 80)
    print(f" CARGA: {dataset.upper()} - EMBEDDINGS N2D (autoencoder + UMAP)")
    print("=" * 80)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No están los embeddings de {dataset}: {path}\n"
            f"Ejecuta antes:  python embeddings_n2d.py --datasets {CLAVES_N2D[dataset]}\n"
            "(o usa los píxeles con la variable de entorno TFG_ENTRADA=pixeles)")
    d = np.load(path, allow_pickle=False)
    U, y = d["U"], d["y"]
    meta = json.loads(str(d["meta"]))
    print(f"[PASO 1] {path}")
    print(f"  • {U.shape[0]:,} imágenes × {U.shape[1]} dimensiones | autoencoder de {meta.get('epocas')} épocas "
          f"| calculado el {meta.get('fecha')}")
    if len(U) > n_pool:
        idx = np.random.default_rng(semilla).choice(len(U), size=n_pool, replace=False)
        U, y = U[idx], y[idx]
    print(f"  • Pool: {U.shape[0]:,} imágenes | clases: {np.bincount(y)}")
    return U.astype(np.float64), y.astype(int)


# =====================================================================
# MODELOS
# =====================================================================
def eps_por_codo(X, k=DBSCAN_MIN_SAMPLES_BASE):
    """Heurística clásica de Ester et al. (1996) para DBSCAN: eps en el 'codo'
    de la curva ordenada de distancias al k-ésimo vecino."""
    d = np.sort(NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1])
    if d[-1] <= d[0]:
        return float(d[-1]) or 0.5
    x = np.linspace(0.0, 1.0, len(d))
    y = (d - d[0]) / (d[-1] - d[0])
    return float(d[int(np.argmax(x - y))])


def construir(nombre, params, seed):
    if nombre == "K-Means":
        return KMeans(random_state=seed, **params)
    if nombre == "DBSCAN":
        return DBSCAN(**params)
    if nombre == "Agglomerative":
        return AgglomerativeClustering(**params)
    if nombre == "GMM":
        return GaussianMixture(random_state=seed, **params)
    raise ValueError(nombre)


def params_base(nombre, k_base, X=None):
    if nombre == "K-Means":
        return {"n_clusters": k_base, "n_init": 3}
    if nombre == "Agglomerative":
        return {"n_clusters": k_base}
    if nombre == "GMM":
        return {"n_components": k_base}
    if nombre == "DBSCAN":
        return {"eps": round(eps_por_codo(X), 4), "min_samples": DBSCAN_MIN_SAMPLES_BASE}


def n_clusters(labels):
    return len(set(labels)) - (1 if -1 in labels else 0)


# =====================================================================
# MÉTRICAS (las de DeepDPM)
# =====================================================================
def acc_hungaro(y_true, labels):
    """Clustering accuracy: se empareja cada cluster con una clase (algoritmo
    húngaro, máximo número de aciertos) y se cuenta la fracción de puntos
    bien asignados. Si hay más clusters que clases, los puntos de los clusters
    que quedan sin pareja cuentan como errores."""
    cm = contingency_matrix(y_true, labels)          # filas: clases, columnas: clusters
    filas, cols = linear_sum_assignment(-cm)
    return float(cm[filas, cols].sum()) / float(len(y_true))


def metricas(y_true, labels):
    """NMI, ARI y ACC frente a las etiquetas reales.

    Los puntos de ruido de DBSCAN (-1) se tratan como un grupo más: así se
    evalúan todos los puntos y un DBSCAN que declara mucho ruido sale penalizado
    (en la silueta, en cambio, había que excluirlos). La fracción de ruido queda
    en Notas. Sin etiquetas, o con menos de 2 clusters, devuelve NaN."""
    if y_true is None or labels is None:
        return NAN, NAN, NAN
    labels = np.asarray(labels)
    if n_clusters(labels) < 2:
        return NAN, NAN, NAN
    out = []
    for f in (lambda: normalized_mutual_info_score(y_true, labels),
              lambda: adjusted_rand_score(y_true, labels),
              lambda: acc_hungaro(y_true, labels)):
        try:
            out.append(float(f()))
        except Exception:
            out.append(NAN)
    return tuple(out)


def tamanos(labels):
    """Tamaño de cada cluster (sin el ruido), de mayor a menor."""
    labels = np.asarray(labels)
    _, cnt = np.unique(labels[labels != -1], return_counts=True)
    return sorted(cnt.tolist(), reverse=True)


def incumple(labels):
    """Devuelve el motivo por el que una solución no es aceptable, o None."""
    labels = np.asarray(labels)
    n = len(labels)
    ruido = float(np.mean(labels == -1))
    t = tamanos(labels)
    if len(t) < 2:
        return "menos de 2 clusters"
    if ruido > MAX_FRAC_RUIDO:
        return f"ruido {ruido:.0%} > {MAX_FRAC_RUIDO:.0%}"
    if t[-1] < MIN_FRAC_CLUSTER * n:
        return f"cluster de {t[-1]} puntos < {MIN_FRAC_CLUSTER:.0%}"
    return None


# =====================================================================
# OPTUNA
# =====================================================================
def _sugerir(trial, nombre, k_rango, eps_rango):
    kmin, kmax = k_rango
    if nombre == "K-Means":
        return {"n_clusters": trial.suggest_int("n_clusters", kmin, kmax),
                "n_init": trial.suggest_categorical("n_init", [3, 5])}
    if nombre == "DBSCAN":
        return {"eps": trial.suggest_float("eps", eps_rango[0], eps_rango[1]),
                "min_samples": trial.suggest_int("min_samples", 3, 10)}
    if nombre == "Agglomerative":
        return {"n_clusters": trial.suggest_int("n_clusters", kmin, kmax),
                "linkage": trial.suggest_categorical("linkage", ["ward", "complete", "average"])}
    if nombre == "GMM":
        return {"n_components": trial.suggest_int("n_components", kmin, kmax),
                "covariance_type": trial.suggest_categorical("covariance_type", ["full", "tied", "diag"])}


def buscar_optuna(nombre, X, seed, k_rango, n_trials):
    """Búsqueda que maximiza la silueta (no usa las etiquetas). Es lo que se mide
    en la modalidad optimizada, igual que en los scripts de Optuna del resto del TFG."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    eps_rango = None
    if nombre == "DBSCAN":
        # el rango de eps depende de la escala de los datos: se saca de la propia
        # distribución de distancias (forma parte del coste de buscar)
        d = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1]
        lo, hi = np.quantile(d, [0.10, 0.99])
        eps_rango = (float(lo), float(max(hi, lo * 1.01)))

    def objetivo(trial):
        p = _sugerir(trial, nombre, k_rango, eps_rango)
        try:
            labels = construir(nombre, p, seed).fit_predict(X)
        except Exception:
            return -1.0
        if incumple(labels):        # solución degenerada: se descarta
            return -1.0
        mask = labels != -1
        try:
            return float(silhouette_score(X[mask], labels[mask],
                                          sample_size=min(1000, int(mask.sum())), random_state=seed))
        except Exception:
            return -1.0

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objetivo, n_trials=n_trials)
    return study.best_params, study.best_value


# =====================================================================
# BUCLE EXPERIMENTAL
# =====================================================================
def ejecutar(script, dataset, X_pool, n_muestras, optimizado, k_base, k_rango, prefijo, y_pool=None):
    """Ejecuta los cuatro algoritmos N_RUNS veces.

    En cada run se toma una submuestra distinta de n_muestras filas del conjunto
    disponible (X_pool tiene más filas de las necesarias, para que la submuestra
    cambie de verdad entre runs). y_pool son las etiquetas reales, alineadas con
    X_pool: solo se usan para las métricas, después de la medición.

    - Base: la ventana medida cubre el ajuste del modelo con parámetros por defecto.
    - Optimizado: la ventana medida cubre la búsqueda de Optuna (N_TRIALS pruebas).
      El reajuste con los mejores parámetros queda fuera, como en el resto del TFG.
    - En la modalidad base, si un ajuste dura menos de medidores.MIN_VENTANA_BASE_S
      (1 s; 30 s en el servidor), se repite dentro de la ventana hasta cubrirlo y tiempo y
      emisiones se dividen entre el número de ajustes. En el servidor (26/12/2026) también se
      repite la búsqueda de Optuna si dura menos de medidores.MIN_VENTANA_OPT_S (30 s).
    """
    tipo = "Optimizado" if optimizado else "Base"
    n2d = ENTRADA == "n2d"
    if n2d:     # resultados separados de los de píxeles
        script = os.path.splitext(script)[0] + "_n2d.py"
        dataset = f"{dataset} (N2D)"
        prefijo = f"{prefijo}_N2D"

    def preparar(Xs):
        """Quita columnas constantes y, con píxeles, estandariza. Los embeddings N2D
        se usan tal cual (N2D aplica el GMM directamente sobre la salida de UMAP)."""
        Xs = VarianceThreshold(0.0).fit_transform(Xs)
        if not n2d:
            Xs = StandardScaler().fit_transform(Xs)
        # float64: con float32 el GMM de covarianza completa falla en alta dimensión
        return Xs.astype(np.float64)

    reg = M.RegistroResultados(script, dataset, "Clusterización", tipo, clusterizacion=True)
    emis_dir = os.path.join(M.RUTA_DATOS, f"emissions_logs_{prefijo}")
    n = min(n_muestras, len(X_pool))
    if y_pool is not None:
        y_pool = np.asarray(y_pool)
        if len(y_pool) != len(X_pool):
            raise ValueError(f"X_pool tiene {len(X_pool)} filas y y_pool {len(y_pool)}")

    print("\n" + "=" * 80)
    print(f" CLUSTERIZACIÓN {dataset.upper()} - {tipo.upper()} (N={M.N_RUNS} EJECUCIONES)")
    print("=" * 80)
    M.resumen_configuracion()
    print(f"Submuestra por run: {n} de {len(X_pool)} filas × {X_pool.shape[1]} variables")
    if len(X_pool) <= n:
        print(f"  [AVISO] Solo hay {len(X_pool)} filas: todas las ejecuciones usarán los mismos datos.")
    if y_pool is None:
        print("  [AVISO] Sin etiquetas reales: NMI, ARI y ACC quedarán vacías.")
    print("Entrada: " + ("embeddings N2D (autoencoder + UMAP), sin estandarizar" if n2d
                         else "píxeles estandarizados (TFG_ENTRADA=pixeles)"))
    print("Métricas: NMI, ARI y ACC (DeepDPM, CVPR 2022), calculadas fuera de la ventana medida")
    if optimizado:
        print(f"Búsqueda: máxima silueta | restricciones: clusters >= {MIN_FRAC_CLUSTER:.0%} de los puntos, ruido <= {MAX_FRAC_RUIDO:.0%}")
    else:
        print(f"Ajustes de menos de {M.MIN_VENTANA_BASE_S:g} s se repiten dentro de la ventana hasta cubrirlo; se divide entre el nº de ajustes.")
    if optimizado and M.MIN_VENTANA_OPT_S > 0:
        print(f"Búsquedas de menos de {M.MIN_VENTANA_OPT_S:g} s se repiten dentro de la ventana; se divide entre el nº de búsquedas.")

    # Calentamiento: un ajuste real del primer modelo, con los medidores, que se descarta
    def _calent():
        Xc = preparar(X_pool[:n])
        nombre0 = M.filtrar_modelos(MODELOS)[0]
        construir(nombre0, params_base(nombre0, k_base, Xc), 0).fit_predict(Xc)
    M.calentar(_calent)

    for nombre in M.filtrar_modelos(MODELOS):
        id_exp = f"{prefijo}_{nombre}"
        hist = {k: [] for k in ("nmi", "ari", "acc", "t", "cc", "e2", "fo")}
        print("\n" + "=" * 80)
        print(f" {'OPTIMIZANDO ' + nombre + f' CON OPTUNA ({M.N_TRIALS} TRIALS POR RUN)' if optimizado else 'MODELO BASE: ' + nombre} - {dataset}")
        print("=" * 80)

        for r in range(M.N_RUNS):
            seed = 42 + r
            idx = np.random.default_rng(seed).choice(len(X_pool), size=n, replace=False)
            y = y_pool[idx] if y_pool is not None else None
            # Columnas constantes en la submuestra (p. ej. píxeles del borde, siempre 0):
            # no aportan nada a ninguna distancia y vuelven singular la covarianza del GMM.
            X = preparar(X_pool[idx])
            run_dir = os.path.join(emis_dir, f"{id_exp}_run_{r}")

            med = M.Medidores(id_exp, run_dir, r).iniciar()
            error, labels, params, mejor_sil, n_aj = None, None, None, None, 1
            try:
                if optimizado:
                    # servidor (26/12/2026): búsquedas de menos de MIN_VENTANA_OPT_S se repiten y se dividen
                    n_aj, (params, mejor_sil) = M.repetir_hasta_ventana(
                        lambda: buscar_optuna(nombre, X, seed, k_rango, M.N_TRIALS), M.MIN_VENTANA_OPT_S)
                else:
                    def _ajuste():
                        p = params_base(nombre, k_base, X)
                        return p, construir(nombre, p, seed).fit_predict(X)
                    n_aj, (params, labels) = M.repetir_hasta_ventana(_ajuste)
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
            res = med.detener()
            if error is None:
                M.dividir(res, n_aj)

            if optimizado and error is None:
                try:   # reajuste con los mejores parámetros, FUERA de la ventana medida
                    labels = construir(nombre, params, seed).fit_predict(X)
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"

            notas = []
            if labels is not None:
                nmi, ari, acc = metricas(y, labels)
                k = n_clusters(labels)
                ruido = float(np.mean(np.asarray(labels) == -1))
                motivo = incumple(labels)
                if optimizado and motivo and k is not None and k >= 2:
                    # ninguna de las pruebas cumplió las restricciones: no se informa
                    # una calidad que corresponde a una solución degenerada
                    nmi = ari = acc = NAN
                    notas.append(f"ninguna configuración cumplió las restricciones ({motivo}): métricas no válidas")
            else:
                nmi = ari = acc = NAN; k = None; ruido = 0.0

            if error: notas.append(f"fallo: {error}")
            if k is not None and k < 2: notas.append("menos de 2 clusters: métricas no definidas")
            if ruido > 0: notas.append(f"ruido DBSCAN {ruido:.1%} (cuenta como un grupo más en NMI/ARI/ACC)")
            if optimizado and mejor_sil is not None:
                notas.append(f"mejor silueta de la búsqueda {mejor_sil:.4f}")
            if labels is not None and k:
                t = tamanos(labels)
                notas.append("tamaños " + "/".join(map(str, t[:12])) + ("/..." if len(t) > 12 else ""))
            if error is None and n_aj > 1:
                notas.append(f"medido sobre {n_aj} {'búsquedas' if optimizado else 'ajustes'} y dividido")

            for key, v in (("nmi", nmi), ("ari", ari), ("acc", acc), ("t", res["tiempo"]),
                           ("cc", res["g_cc"]), ("e2", res["g_e2"]), ("fo", res["g_fo"])):
                hist[key].append(v)

            print(f"  [RUN {r+1}/{M.N_RUNS}] -> Tiempo: {res['tiempo']:.4f}s | NMI: {nmi:.4f} | "
                  f"ARI: {ari:.4f} | ACC: {acc:.4f} | Clusters: {k}")
            print(M.linea_carbono(res))
            if optimizado:
                print(f"             Mejores Parámetros: {params}")
            if notas:
                print(f"             Nota: {'; '.join(notas)}")

            reg.anotar(nombre, r + 1, res, hiperparametros=params, notas="; ".join(notas),
                       cluster={"NMI": nmi, "ARI": ari, "ACC": acc, "N clusters": k})
            gc.collect()

        print(f"\n>>>> PROMEDIOS FINALES {tipo.upper()} {nombre} (N={M.N_RUNS}) - {dataset} <<<<")
        for etiqueta, key, fmt in (("NMI", "nmi", ".4f"), ("ARI", "ari", ".4f"), ("ACC", "acc", ".4f"),
                                   ("Tiempo (s)", "t", ".4f"), ("CO2 CodeCarbon (g)", "cc", ".8f"),
                                   ("CO2 Eco2AI (g)", "e2", ".8f"), ("CO2 Fórmula (g)", "fo", ".8f")):
            m, sd = M.media_sd(hist[key])
            print(f"  • {etiqueta:<20} {m:{fmt}} +/- {sd:{fmt}}")
    print(f"\nFilas guardadas en: {reg.path}")
