import os
import gc
import re
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# --- IMPORTACIÓN SEGURA DE LOS 3 AUDITORES ENERGÉTICOS ---
try:
    from codecarbon import EmissionsTracker
    CC_AVAILABLE = True
except Exception: CC_AVAILABLE = False

try:
    from carbontracker.tracker import CarbonTracker
    CT_AVAILABLE = True
except Exception: CT_AVAILABLE = False

try:
    from experiment_impact_tracker.compute_tracker import ImpactTracker
    from experiment_impact_tracker.data_interface import DataInterface
    IT_AVAILABLE = True
except Exception: IT_AVAILABLE = False

# --- CONFIGURACIÓN DE RUTAS Y RENDIMIENTO ---
DATA_DIR = r"C:\Users\Admin\Desktop\Fashion-MINST"
N_RUNS = 15          # 15 ejecuciones independientes
MAX_PATIENTS = 2500  # Submuestreo óptimo
EMISSIONS_DIR = "./emissions_logs_fashion_cluster_opt"
os.makedirs(EMISSIONS_DIR, exist_ok=True)

def free_mem():
    gc.collect()

def extraer_co2_carbontracker(log_dir):
    log_file = os.path.join(log_dir, "carbontracker_output.txt")
    if not os.path.exists(log_file): return 0.0
    try:
        with open(log_file, "r") as f: content = f.read()
        matches = re.findall(r"([\d\.]+)\s*g", content)
        if matches: return float(matches[-1])
    except Exception: pass
    return 0.0

def load_and_preprocess_fashion_clustering():
    print("\n" + "="*80)
    print(" PIPELINE OPTIMIZADO: CLUSTERIZACIÓN FASHION-MNIST (CON OPTIMIZACIÓN)")
    print("="*80)

    train_path = os.path.join(DATA_DIR, "fashion-mnist_train.csv")
    if not os.path.exists(train_path):
        train_path = os.path.join(DATA_DIR, "fashion-mnist_train")

    if not os.path.exists(train_path):
        print(f"⚠️ No se encontró {train_path}. Generando dataset sintético de prueba...")
        np.random.seed(42)
        X = np.random.uniform(0, 1, (MAX_PATIENTS, 784))
        return X

    print(f"[PASO 1] Leyendo dataset desde: {train_path}")
    df = pd.read_csv(train_path)

    np.random.seed(42)
    sample_df = df.sample(n=MAX_PATIENTS, random_state=42).reset_index(drop=True)
    X_raw = sample_df.iloc[:, 1:].values / 255.0

    imputer = SimpleImputer(strategy='median')
    X_cleaned = imputer.fit_transform(X_raw)

    print("\n" + "-"*70)
    print(f" MATRIZ FINAL DE CLUSTERIZACIÓN LIMPIA (X): {X_cleaned.shape[0]} muestras × {X_cleaned.shape[1]} píxeles")
    print("-" * 70)

    return X_cleaned

# =====================================================================
# BÚSQUEDA DE HIPERPARÁMETROS ROBUSTA ANTE COLAPSOS DE MUESTRA
# =====================================================================
def optimizar_hiperparametros_clustering(nombre, X):
    best_score = -1.0
    best_params = {}

    if nombre == 'K-Means':
        for k in [5, 8, 10, 12]:
            for n_init in [3, 5]:
                m = KMeans(n_clusters=k, n_init=n_init, random_state=42)
                labels = m.fit_predict(X)
                if len(set(labels)) > 1:
                    try:
                        score = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=42)
                        if score > best_score:
                            best_score = score
                            best_params = {'n_clusters': k, 'n_init': n_init}
                    except Exception: pass

    elif nombre == 'DBSCAN':
        # Rangos adaptados al espacio de 784 dimensiones estandarizadas
        for eps in [10.0, 14.0, 18.0, 22.0]:
            for min_s in [3, 5, 10]:
                m = DBSCAN(eps=eps, min_samples=min_s)
                labels = m.fit_predict(X)
                n_c = len(set(labels)) - (1 if -1 in labels else 0)
                if n_c > 1:
                    try:
                        score = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=42)
                        if score > best_score:
                            best_score = score
                            best_params = {'eps': eps, 'min_samples': min_s}
                    except Exception: pass
        if not best_params:
            best_params = {'eps': 18.0, 'min_samples': 5}

    elif nombre == 'Agglomerative':
        for k in [5, 8, 10, 12]:
            for linkage in ['ward', 'complete', 'average']:
                m = AgglomerativeClustering(n_clusters=k, linkage=linkage)
                labels = m.fit_predict(X)
                if len(set(labels)) > 1:
                    try:
                        score = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=42)
                        if score > best_score:
                            best_score = score
                            best_params = {'n_clusters': k, 'linkage': linkage}
                    except Exception: pass

    elif nombre == 'GMM':
        for k in [5, 8, 10, 12]:
            for cov in ['full', 'tied', 'diag']:
                m = GaussianMixture(n_components=k, covariance_type=cov, random_state=42)
                labels = m.fit_predict(X)
                if len(set(labels)) > 1:
                    try:
                        score = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=42)
                        if score > best_score:
                            best_score = score
                            best_params = {'n_components': k, 'covariance_type': cov}
                    except Exception: pass

    if not best_params:
        if nombre == 'K-Means': best_params = {'n_clusters': 10, 'n_init': 3}
        elif nombre == 'Agglomerative': best_params = {'n_clusters': 10, 'linkage': 'ward'}
        elif nombre == 'GMM': best_params = {'n_components': 10, 'covariance_type': 'full'}

    return best_params

# =====================================================================
# EJECUCIÓN EXPERIMENTAL CON EVALUACIÓN BLINDADA (N=15 RUNS)
# =====================================================================
def ejecutar_clusterizacion_optimizada():
    X_raw = load_and_preprocess_fashion_clustering()

    print("\n" + "="*80)
    print(f" INICIANDO CLUSTERIZACIÓN FASHION-MNIST OPTIMIZADA (N={N_RUNS})")
    print("="*80)

    scaler_pre = StandardScaler()
    X_pre = scaler_pre.fit_transform(X_raw)

    modelos_nombres = ['K-Means', 'DBSCAN', 'Agglomerative', 'GMM']

    for nombre in modelos_nombres:
        id_exp = f"Fashion_Cluster_Opt_{nombre}"
        historico = {
            "sil": [], "db": [], "ch": [], "time": [], "energy_kwh": [],
            "co2_cc": [], "co2_ct": [], "co2_it": []
        }

        print(f"\n---> [FASE 1] Buscando hiperparámetros óptimos (máxima silueta) para: {nombre}")
        mejores_params = optimizar_hiperparametros_clustering(nombre, X_pre)
        print(f"  ✓ Hiperparámetros óptimos para {nombre}: {mejores_params}")

        print(f"\n---> [FASE 2] Evaluando algoritmo optimizado en {N_RUNS} ejecuciones dinámicas...")

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            seed_actual = 42 + r
            np.random.seed(seed_actual)
            idx_sample = np.random.choice(len(X_raw), size=min(MAX_PATIENTS, len(X_raw)), replace=False)
            X_sample = X_raw[idx_sample]

            scaler = StandardScaler()
            X = scaler.fit_transform(X_sample)

            if nombre == 'K-Means':
                model = KMeans(random_state=seed_actual, **mejores_params)
            elif nombre == 'DBSCAN':
                model = DBSCAN(**mejores_params)
            elif nombre == 'Agglomerative':
                model = AgglomerativeClustering(**mejores_params)
            elif nombre == 'GMM':
                model = GaussianMixture(random_state=seed_actual, **mejores_params)

            tracker_cc = EmissionsTracker(project_name=id_exp, output_dir=run_dir, log_level='error') if CC_AVAILABLE else None
            if tracker_cc: tracker_cc.start()

            tracker_ct = CarbonTracker(epochs=1, log_dir=run_dir, verbose=False) if CT_AVAILABLE else None
            if tracker_ct:
                try: tracker_ct.start(); tracker_ct.epoch_start()
                except Exception: tracker_ct = None

            tracker_it = ImpactTracker(run_dir) if IT_AVAILABLE else None
            if tracker_it:
                try: tracker_it.start()
                except Exception: tracker_it = None

            start = time.perf_counter()
            labels = model.fit_predict(X)
            exec_time = time.perf_counter() - start

            cc_raw, energy_kwh = 0.0, 0.0
            if tracker_cc:
                try:
                    cc_raw = tracker_cc.stop()
                    energy_kwh = getattr(tracker_cc, 'final_energy_consumed', 0.0)
                except Exception: pass

            if tracker_ct:
                try: tracker_ct.epoch_end(); tracker_ct.stop()
                except Exception: pass

            if tracker_it:
                try: tracker_it.stop()
                except Exception: pass

            g_cc = (cc_raw * 1000.0) if cc_raw else 0.0
            g_ct = extraer_co2_carbontracker(run_dir)
            g_it = 0.0
            if IT_AVAILABLE:
                try: g_it = DataInterface([run_dir]).get_total_carbon_wasted()
                except Exception: pass

            # Verificación de clústeres disjuntos y cálculo blindado contra ValueError
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            if n_clusters > 1:
                try:
                    sil = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=seed_actual)
                except Exception:
                    sil = 0.0
                try:
                    db = davies_bouldin_score(X, labels)
                except Exception:
                    db = 0.0
                try:
                    ch = calinski_harabasz_score(X, labels)
                except Exception:
                    ch = 0.0
            else:
                sil, db, ch = 0.0, 0.0, 0.0

            historico["sil"].append(sil); historico["db"].append(db); historico["ch"].append(ch)
            historico["time"].append(exec_time); historico["energy_kwh"].append(energy_kwh)
            historico["co2_cc"].append(g_cc); historico["co2_ct"].append(g_ct); historico["co2_it"].append(g_it)

            print(f"  [{nombre} RUN {r+1:02d}/{N_RUNS}] Tiempo: {exec_time:.4f}s | Silueta: {sil:.4f} | DB Index: {db:.4f} | CH Index: {ch:.1f}")
            free_mem()

        print(f"\n>>>> PROMEDIOS FINALES ALGORITMO OPTIMIZADO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Configuración Óptima:         {mejores_params}")
        print(f"  • Coeficiente Silueta Medio:   {np.mean(historico['sil']):.4f} +/- {np.std(historico['sil']):.4f}")
        print(f"  • Índice Davies-Bouldin Medio: {np.mean(historico['db']):.4f} +/- {np.std(historico['db']):.4f}")
        print(f"  • Índice Calinski-Harabasz:    {np.mean(historico['ch']):.2f} +/- {np.std(historico['ch']):.2f}")
        print(f"  • Tiempo Medio:                {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida:           {np.mean(historico['energy_kwh']):.8f} kWh")
        print(f"  • CO2 CodeCarbon Medio:        {np.mean(historico['co2_cc']):.6f} g")

if __name__ == "__main__":
    ejecutar_clusterizacion_optimizada()
