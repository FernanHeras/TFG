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
N_RUNS = 2          # 15 ejecuciones independientes
MAX_PATIENTS = 2500  # Submuestreo óptimo para evitar explosión O(N^2)
EMISSIONS_DIR = "./emissions_logs_fashion_cluster"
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

# =====================================================================
# CARGA Y PREPROCESAMIENTO PARA CLUSTERIZACIÓN (784 PÍXELES)
# =====================================================================
def load_and_preprocess_fashion_clustering():
    print("\n" + "="*80)
    print(" PIPELINE OPTIMIZADO: CLUSTERIZACIÓN FASHION-MNIST")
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
    print(f"  • [DIMENSIÓN CRUDO ORIGINAL]: {df.shape[0]:,} filas × {df.shape[1]} columnas")

    np.random.seed(42)
    sample_df = df.sample(n=MAX_PATIENTS, random_state=42).reset_index(drop=True)
    X_raw = sample_df.iloc[:, 1:].values / 255.0

    print(f"  • [DIMENSIÓN MATRIZ ACOTADA]: {X_raw.shape[0]} muestras × {X_raw.shape[1]} píxeles (previene OOM y colapso O(N^2))")

    imputer = SimpleImputer(strategy='median')
    X_cleaned = imputer.fit_transform(X_raw)

    print("\n" + "-"*70)
    print(f" MATRIZ FINAL DE CLUSTERIZACIÓN LIMPIA (X): {X_cleaned.shape[0]} muestras × {X_cleaned.shape[1]} características")
    print("-" * 70)

    return X_cleaned

# =====================================================================
# EJECUCIÓN EXPERIMENTAL (K-MEANS, DBSCAN ADAPTATIVO, AGGLOMERATIVE, GMM)
# =====================================================================
def ejecutar_clusterizacion_fashion():
    X_raw = load_and_preprocess_fashion_clustering()

    print("\n" + "="*80)
    print(f" INICIANDO CLUSTERIZACIÓN FASHION-MNIST (N={N_RUNS} EJECUCIONES DINÁMICAS)")
    print("="*80)

    modelos_nombres = ['K-Means', 'DBSCAN', 'Agglomerative', 'GMM']

    for nombre in modelos_nombres:
        id_exp = f"Fashion_Cluster_{nombre}"
        historico = {
            "sil": [], "db": [], "ch": [], "time": [], "energy_kwh": [],
            "co2_cc": [], "co2_ct": [], "co2_it": []
        }

        print(f"\n---> Evaluando Algoritmo: {nombre}")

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
                model = KMeans(n_clusters=10, random_state=seed_actual, n_init=3)
            elif nombre == 'Agglomerative':
                model = AgglomerativeClustering(n_clusters=10)
            elif nombre == 'GMM':
                model = GaussianMixture(n_components=10, random_state=seed_actual)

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

            # Ajuste adaptativo para DBSCAN en alta dimensión (784 píxeles)
            if nombre == 'DBSCAN':
                candidate_eps = [12.0, 15.0, 18.0, 10.0, 8.0]
                labels = None
                for eps_val in candidate_eps:
                    test_db = DBSCAN(eps=eps_val, min_samples=5)
                    test_labels = test_db.fit_predict(X)
                    n_c = len(set(test_labels)) - (1 if -1 in test_labels else 0)
                    if n_c >= 2:
                        labels = test_labels
                        break
                if labels is None:
                    labels = DBSCAN(eps=15.0, min_samples=3).fit_predict(X)
            else:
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

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            if n_clusters > 1:
                sil = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=seed_actual)
                db = davies_bouldin_score(X, labels)
                ch = calinski_harabasz_score(X, labels)
            else:
                sil, db, ch = 0.0, 0.0, 0.0

            historico["sil"].append(sil); historico["db"].append(db); historico["ch"].append(ch)
            historico["time"].append(exec_time); historico["energy_kwh"].append(energy_kwh)
            historico["co2_cc"].append(g_cc); historico["co2_ct"].append(g_ct); historico["co2_it"].append(g_it)

            print(f"  [{nombre} RUN {r+1:02d}/{N_RUNS}] Tiempo: {exec_time:.4f}s | Silueta: {sil:.4f} | DB Index: {db:.4f} | CH Index: {ch:.1f}")
            print(f"             CO2 -> CodeCarbon: {g_cc:.6f}g | CarbonTracker: {g_ct:.6f}g | ImpactTracker: {g_it:.6f}g")
            free_mem()

        print(f"\n>>>> PROMEDIOS FINALES ALGORITMO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Coeficiente Silueta Medio: {np.mean(historico['sil']):.4f} +/- {np.std(historico['sil']):.4f}")
        print(f"  • Índice Davies-Bouldin Medio: {np.mean(historico['db']):.4f} +/- {np.std(historico['db']):.4f}")
        print(f"  • Índice Calinski-Harabasz:  {np.mean(historico['ch']):.2f} +/- {np.std(historico['ch']):.2f}")
        print(f"  • Tiempo Medio:              {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida:         {np.mean(historico['energy_kwh']):.8f} kWh")
        print(f"  • CO2 CodeCarbon Medio:      {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio:   {np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio:   {np.mean(historico['co2_it']):.6f} g")

if __name__ == "__main__":
    ejecutar_clusterizacion_fashion()
