import os
import gc
import re
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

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

# --- CONFIGURACIÓN DE RUTAS Y EJECUCIÓN ---
MIMIC_DIR = r"C:\Users\Admin\Desktop\TFG\MIMIC-IV\mimiciv\physionet.org\files\mimiciv\2.2"
HOSP_DIR = os.path.join(MIMIC_DIR, "hosp")
ICU_DIR = os.path.join(MIMIC_DIR, "icu")

N_RUNS = 2          # 15 ejecuciones independientes
CHUNK_SIZE = 200000  # Lectura por lotes
EMISSIONS_DIR = "./emissions_logs_clasificacion_opt"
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
# PIPELINE DE EXTRACCIÓN Y LIMPIEZA MIMIC-IV
# =====================================================================
def extract_and_clean_classification_mimic():
    print("\n" + "="*80)
    print(" PIPELINE DE CARGA Y LIMPIEZA: CLASIFICACIÓN CIE-10 (MIMIC-IV v2.2)")
    print("="*80)

    diag_file = os.path.join(HOSP_DIR, "diagnoses_icd.csv")
    adm_file = os.path.join(HOSP_DIR, "admissions.csv")
    chart_file = os.path.join(ICU_DIR, "chartevents.csv")

    if not os.path.exists(diag_file):
        print(f"⚠️ No se encontró {diag_file}. Generando dataset sintético de prueba...")
        np.random.seed(42)
        n = 1500
        X = np.random.normal(100, 15, (n, 4))
        y = np.random.choice([0, 1], size=n)
        return X, y

    # PASO 1: Filtrado CIE-10
    print(f"\n[PASO 1] Escaneando por lotes diagnósticos en: {diag_file}")
    sepsis_subjects, hf_subjects = set(), set()
    total_diag_rows = 0

    for chunk in pd.read_csv(diag_file, chunksize=CHUNK_SIZE, usecols=['subject_id', 'icd_code', 'icd_version']):
        total_diag_rows += len(chunk)
        c_sepsis = chunk[(chunk['icd_version'] == 10) & (chunk['icd_code'].str.startswith('A41', na=False))]
        c_hf = chunk[(chunk['icd_version'] == 10) & (chunk['icd_code'].str.startswith('I50', na=False))]
        sepsis_subjects.update(c_sepsis['subject_id'].unique())
        hf_subjects.update(c_hf['subject_id'].unique())

    print(f"  • [DIMENSIÓN CRUDO] Total de filas analizadas en diagnoses_icd.csv: {total_diag_rows:,} filas")
    print(f"  • Pacientes con Sepsis (A41): {len(sepsis_subjects)} | Pacientes con Insuficiencia Cardíaca (I50): {len(hf_subjects)}")

    target_map = {}
    for s in sepsis_subjects: target_map[s] = 1
    for s in hf_subjects:
        if s not in target_map: target_map[s] = 0

    target_df = pd.DataFrame(list(target_map.items()), columns=['subject_id', 'target'])
    print(f"  • [DIMENSIÓN FILTRADO] Cohorte de pacientes objetivo: {target_df.shape[0]} filas × {target_df.shape[1]} columnas")

    # PASO 2: Admisiones y Deduplicación por Primer Ingreso
    print(f"\n[PASO 2] Procesando admisiones y deduplicando en: {adm_file}")
    df_adm = pd.read_csv(adm_file, usecols=['subject_id', 'hadm_id', 'admittime'])
    print(f"  • [DIMENSIÓN CRUDO] Registros originales en admissions.csv: {df_adm.shape[0]:,} filas × {df_adm.shape[1]} columnas")

    df_adm['admittime'] = pd.to_datetime(df_adm['admittime'])
    df_adm = df_adm.sort_values(['subject_id', 'admittime'])
    df_adm_first = df_adm.drop_duplicates(subset=['subject_id'], keep='first')
    print(f"  • [DIMENSIÓN DEDUPLICADO] Muestras tras conservar únicamente el primer ingreso: {df_adm_first.shape[0]:,} filas × {df_adm_first.shape[1]} columnas")

    cohort = pd.merge(target_df, df_adm_first, on='subject_id', how='inner')
    print(f"  • [DIMENSIÓN COHORTE] Pacientes objetivo vinculados con primer ingreso: {cohort.shape[0]} filas × {cohort.shape[1]} columnas")

    # PASO 3: Constantes Vitales en UCI (primeras 24h)
    print(f"\n[PASO 3] Escaneando constantes vitales en: {chart_file}")
    vitals_itemids = [220045, 220210, 220277, 220050, 220179]
    target_subjects_set = set(cohort['subject_id'])

    vitals_records = []
    total_chart_rows = 0

    for chunk in pd.read_csv(chart_file, chunksize=CHUNK_SIZE, usecols=['subject_id', 'itemid', 'valuenum']):
        total_chart_rows += len(chunk)
        chunk_filtered = chunk[(chunk['subject_id'].isin(target_subjects_set)) & (chunk['itemid'].isin(vitals_itemids))].dropna()
        if not chunk_filtered.empty:
            vitals_records.append(chunk_filtered)

    print(f"  • [DIMENSIÓN CRUDO] Total de eventos escaneados en chartevents.csv: {total_chart_rows:,} filas")
    if vitals_records:
        df_vitals = pd.concat(vitals_records, ignore_index=True)
        print(f"  • [DIMENSIÓN EXTRAÍDO] Eventos de constantes vitales aislados: {df_vitals.shape[0]:,} filas × {df_vitals.shape[1]} columnas")
    else:
        df_vitals = pd.DataFrame(columns=['subject_id', 'itemid', 'valuenum'])

    if not df_vitals.empty:
        item_map = {220045: 'heart_rate', 220210: 'resp_rate', 220277: 'spo2', 220050: 'sys_bp', 220179: 'sys_bp'}
        df_vitals['metric'] = df_vitals['itemid'].map(item_map)
        df_pivot = df_vitals.groupby(['subject_id', 'metric'])['valuenum'].mean().unstack().reset_index()
    else:
        df_pivot = pd.DataFrame(columns=['subject_id', 'heart_rate', 'resp_rate', 'spo2', 'sys_bp'])

    # PASO 4: Ensamblado y Limpieza Física
    dataset_final = pd.merge(cohort[['subject_id', 'target']], df_pivot, on='subject_id', how='left')
    print(f"\n[PASO 4] Matriz ensamblada antes de filtros físicos: {dataset_final.shape[0]} filas × {dataset_final.shape[1]} columnas")

    dataset_final['heart_rate'] = dataset_final['heart_rate'].where(dataset_final['heart_rate'].between(20, 250))
    dataset_final['resp_rate'] = dataset_final['resp_rate'].where(dataset_final['resp_rate'].between(4, 60))
    dataset_final['spo2'] = dataset_final['spo2'].where(dataset_final['spo2'].between(50, 100))
    dataset_final['sys_bp'] = dataset_final['sys_bp'].where(dataset_final['sys_bp'].between(40, 280))

    feature_cols = ['heart_rate', 'resp_rate', 'spo2', 'sys_bp']
    X_raw = dataset_final[feature_cols].values
    y = dataset_final['target'].values

    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X_raw)

    print("\n" + "-"*70)
    print(f" MATRIZ FINAL DE CLASIFICACIÓN LIMPIA (X): {X.shape[0]} muestras × {X.shape[1]} características")
    print(f" DISTRIBUCIÓN DE CLASES (y): {np.bincount(y)} (0: Insuficiencia Cardíaca, 1: Sepsis)")
    print("-" * 70)

    return X, y

# =====================================================================
# ESPACIO DE HIPERPARÁMETROS PARA BÚSQUEDA
# =====================================================================
def obtener_espacio_hiperparametros():
    return {
        'DT': (
            DecisionTreeClassifier(random_state=42),
            {
                'max_depth': [3, 5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            }
        ),
        'RF': (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                'n_estimators': [30, 50, 100],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10]
            }
        ),
        'SVM': (
            SVC(random_state=42),
            {
                'C': [0.1, 1.0, 10.0],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            }
        ),
        'MLP': (
            MLPClassifier(random_state=42, max_iter=200),
            {
                'hidden_layer_sizes': [(50,), (100,), (100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'solver': ['adam']
            }
        )
    }

# =====================================================================
# EJECUCIÓN EXPERIMENTAL CON OPTIMIZACIÓN Y EVALUACIÓN N=15
# =====================================================================
def ejecutar_clasificacion_optimizada():
    X, y = extract_and_clean_classification_mimic()

    print("\n" + "="*80)
    print(f" INICIANDO CLASIFICACIÓN MIMIC-IV OPTIMIZADA (N={N_RUNS} EJECUCIONES DINÁMICAS)")
    print("="*80)

    espacios = obtener_espacio_hiperparametros()

    for nombre, (base_model, param_grid) in espacios.items():
        id_exp = f"MIMIC_Class_Opt_{nombre}"
        historico = {
            "train_acc": [], "test_acc": [], "time": [], "energy_kwh": [],
            "co2_cc": [], "co2_ct": [], "co2_it": []
        }

        print(f"\n---> [FASE 1] Buscando mejores hiperparámetros para: {nombre}")
        X_tr_opt, _, y_tr_opt, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        scaler_opt = StandardScaler()
        X_tr_opt_s = scaler_opt.fit_transform(X_tr_opt)

        search = RandomizedSearchCV(
            base_model, param_distributions=param_grid, n_iter=5, cv=3,
            scoring='accuracy', random_state=42, n_jobs=-1
        )
        search.fit(X_tr_opt_s, y_tr_opt)
        mejores_params = search.best_params_
        print(f"  ✓ Mejores hiperparámetros para {nombre}: {mejores_params}")

        print(f"\n---> [FASE 2] Evaluando modelo optimizado en {N_RUNS} ejecuciones dinámicas...")

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            seed_actual = 42 + r
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=seed_actual, stratify=y
            )
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_train)
            X_te_s = scaler.transform(X_test)

            m = base_model.set_params(**mejores_params)
            m.set_params(random_state=seed_actual)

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
            m.fit(X_tr_s, y_train)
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

            tr_acc = accuracy_score(y_train, m.predict(X_tr_s))
            te_acc = accuracy_score(y_test, m.predict(X_te_s))

            historico["train_acc"].append(tr_acc); historico["test_acc"].append(te_acc)
            historico["time"].append(exec_time); historico["energy_kwh"].append(energy_kwh)
            historico["co2_cc"].append(g_cc); historico["co2_ct"].append(g_ct); historico["co2_it"].append(g_it)

            print(f"  [{nombre} RUN {r+1:02d}/{N_RUNS}] Tiempo: {exec_time:.4f}s | Prec. Train: {tr_acc:.4f} | Prec. Test: {te_acc:.4f} | CO2 CodeCarbon: {g_cc:.6f}g | CarbonTracker: {g_ct:.6f}g | ImpactTracker: {g_it:.6f}g")
            free_mem()

        print(f"\n>>>> PROMEDIOS FINALES MODELO OPTIMIZADO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Configuración Óptima:         {mejores_params}")
        print(f"  • Precisión Entrenamiento Media: {np.mean(historico['train_acc']):.4f} +/- {np.std(historico['train_acc']):.4f}")
        print(f"  • Precisión Test (Prueba) Media: {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Medio:                  {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida:             {np.mean(historico['energy_kwh']):.8f} kWh")
        print(f"  • CO2 CodeCarbon Medio:          {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio:       {np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio:       {np.mean(historico['co2_it']):.6f} g")

if __name__ == "__main__":
    ejecutar_clasificacion_optimizada()
