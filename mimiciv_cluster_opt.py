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

# --- IMPORTACIÓN SEGURA DE AUDITORES ENERGÉTICOS ---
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
MIMIC_DIR = r"C:\Users\Admin\Desktop\TFG\MIMIC-IV\mimiciv\physionet.org\files\mimiciv\2.2"
HOSP_DIR = os.path.join(MIMIC_DIR, "hosp")

N_RUNS = 15          # 15 ejecuciones independientes
CHUNK_SIZE = 200000  # Lectura por lotes
MAX_PATIENTS = 2500  # Submuestreo óptimo
EMISSIONS_DIR = "./emissions_logs_clusterizacion_opt"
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
# PIPELINE DE EXTRACCIÓN OPTIMIZADO PARA CLUSTERIZACIÓN 2D (AKI)
# =====================================================================
def extract_and_clean_clustering_mimic_fast():
    print("\n" + "="*80)
    print(" PIPELINE OPTIMIZADO: CLUSTERIZACIÓN AKI 2D (MIMIC-IV v2.2)")
    print("="*80)

    lab_file = os.path.join(HOSP_DIR, "labevents.csv")
    if not os.path.exists(lab_file):
        print(f"⚠️ No se encontró {lab_file}. Generando dataset sintético de prueba...")
        np.random.seed(42)
        X = np.random.uniform(0.5, 10.0, (MAX_PATIENTS, 6))
        return X

    aki_itemids = [50912, 51006, 50971, 50983]  # Creatinina, BUN, Potasio, Sodio
    print(f"\n[PASO 1] Escaneando labevents.csv por lotes con límite de capturas...")

    lab_records = []
    total_lab_rows = 0
    unique_patients = set()

    for chunk in pd.read_csv(lab_file, chunksize=CHUNK_SIZE, usecols=['subject_id', 'itemid', 'valuenum']):
        total_lab_rows += len(chunk)
        chunk_filtered = chunk[(chunk['itemid'].isin(aki_itemids))].dropna()
        if not chunk_filtered.empty:
            lab_records.append(chunk_filtered)
            unique_patients.update(chunk_filtered['subject_id'].unique())

        if len(unique_patients) >= MAX_PATIENTS * 2:
            print(f"  • Límite óptimo alcanzado en lectura ({len(unique_patients):,} pacientes).")
            break

    print(f"  • Filas analizadas en labevents.csv: {total_lab_rows:,} filas")
    df_labs = pd.concat(lab_records, ignore_index=True) if lab_records else pd.DataFrame()

    item_map = {50912: 'creatinine', 51006: 'bun', 50971: 'potassium', 50983: 'sodium'}
    df_labs['biomarker'] = df_labs['itemid'].map(item_map)

    df_agg = df_labs.groupby(['subject_id', 'biomarker'])['valuenum'].agg(['mean', 'max']).unstack()
    df_agg.columns = [f"{col[1]}_{col[0]}" for col in df_agg.columns]
    df_agg = df_agg.reset_index()

    if len(df_agg) > MAX_PATIENTS:
        df_agg = df_agg.sample(n=MAX_PATIENTS, random_state=42).reset_index(drop=True)
        print(f"  • Cohorte acotada para clustering: {df_agg.shape[0]} pacientes (previene colapso O(N^2)).")

    feature_cols = [c for c in df_agg.columns if c != 'subject_id']
    X_raw = df_agg[feature_cols].values

    imputer = SimpleImputer(strategy='median')
    X_cleaned = imputer.fit_transform(X_raw)

    print("\n" + "-"*70)
    print(f" MATRIZ FINAL DE CLUSTERIZACIÓN LIMPIA (X): {X_cleaned.shape[0]} muestras × {X_cleaned.shape[1]} características")
    print("-" * 70)

    return X_cleaned

# =====================================================================
# BÚSQUEDA DE HIPERPARÁMETROS ROBUSTA (MAXIMIZACIÓN DE SILUETA)
# =====================================================================
def optimizar_hiperparametros_clustering(nombre, X):
    best_score = -1.0
    best_params = {}

    if nombre == 'K-Means':
        for k in [2, 3, 4, 5]:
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
        for eps in [1.8, 2.2, 2.5, 3.0]:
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
            best_params = {'eps': 2.8, 'min_samples': 5}

    elif nombre == 'Agglomerative':
        for k in [2, 3, 4, 5]:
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
        for k in [2, 3, 4, 5]:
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
        if nombre == 'K-Means': best_params = {'n_clusters': 3, 'n_init': 3}
        elif nombre == 'Agglomerative': best_params = {'n_clusters': 3, 'linkage': 'ward'}
        elif nombre == 'GMM': best_params = {'n_components': 3, 'covariance_type': 'full'}

    return best_params

# =====================================================================
# EJECUCIÓN EXPERIMENTAL (N=15 RUNS CON EVALUACIÓN BLINDADA)
# =====================================================================
def ejecutar_clusterizacion_optimizada():
    X_raw = extract_and_clean_clustering_mimic_fast()

    print("\n" + "="*80)
    print(f" INICIANDO CLUSTERIZACIÓN MIMIC-IV OPTIMIZADA (N={N_RUNS})")
    print("="*80)

    scaler_pre = StandardScaler()
    X_pre = scaler_pre.fit_transform(X_raw)

    modelos_nombres = ['K-Means', 'DBSCAN', 'Agglomerative', 'GMM']

    for nombre in modelos_nombres:
        id_exp = f"MIMIC_Cluster_Opt_{nombre}"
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

            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            if n_clusters > 1:
                try: sil = silhouette_score(X, labels, sample_size=min(1000, len(X)), random_state=seed_actual)
                except Exception: sil = 0.0
                try: db = davies_bouldin_score(X, labels)
                except Exception: db = 0.0
                try: ch = calinski_harabasz_score(X, labels)
                except Exception: ch = 0.0
            else:
                sil, db, ch = 0.0, 0.0, 0.0

            historico["sil"].append(sil); historico["db"].append(db); historico["ch"].append(ch)
            historico["time"].append(exec_time); historico["energy_kwh"].append(energy_kwh)
            historico["co2_cc"].append(g_cc); historico["co2_ct"].append(g_ct); historico["co2_it"].append(g_it)

            print(f"  [{nombre} RUN {r+1:02d}/{N_RUNS}] Tiempo: {exec_time:.4f}s | Silueta: {sil:.4f} | DB Index: {db:.4f} | CH Index: {ch:.1f}")
            print(f"             CO2 -> CodeCarbon: {g_cc:.6f}g | CarbonTracker: {g_ct:.6f}g | ImpactTracker: {g_it:.6f}g")
            free_mem()

        print(f"\n>>>> PROMEDIOS FINALES ALGORITMO OPTIMIZADO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Configuración Óptima:         {mejores_params}")
        print(f"  • Coeficiente Silueta Medio:   {np.mean(historico['sil']):.4f} +/- {np.std(historico['sil']):.4f}")
        print(f"  • Índice Davies-Bouldin Medio: {np.mean(historico['db']):.4f} +/- {np.std(historico['db']):.4f}")
        print(f"  • Índice Calinski-Harabasz:    {np.mean(historico['ch']):.2f} +/- {np.std(historico['ch']):.2f}")
        print(f"  • Tiempo Medio:                {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida:           {np.mean(historico['energy_kwh']):.8f} kWh")
        print(f"  • CO2 CodeCarbon Medio:        {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio:     {np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio:     {np.mean(historico['co2_it']):.6f} g")

if __name__ == "__main__":
    ejecutar_clusterizacion_optimizada()
