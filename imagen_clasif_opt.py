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
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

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
MAX_SAMPLES = 5000   # Submuestreo óptimo para ejecución ágil
EMISSIONS_DIR = "./emissions_logs_fashion_class_opt"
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
# CARGA Y PREPROCESAMIENTO DE DATOS
# =====================================================================
def load_and_preprocess_fashion():
    print("\n" + "="*80)
    print(" PIPELINE DE CARGA Y LIMPIEZA: FASHION-MNIST (CON OPTIMIZACIÓN)")
    print("="*80)

    train_path = os.path.join(DATA_DIR, "fashion-mnist_train.csv")
    if not os.path.exists(train_path):
        train_path = os.path.join(DATA_DIR, "fashion-mnist_train")

    if not os.path.exists(train_path):
        print(f"⚠️ No se encontró {train_path}. Generando dataset sintético de prueba...")
        np.random.seed(42)
        X = np.random.uniform(0, 1, (MAX_SAMPLES, 784))
        y = np.random.randint(0, 10, size=MAX_SAMPLES)
        return X, y

    print(f"[PASO 1] Leyendo dataset desde: {train_path}")
    df_train = pd.read_csv(train_path)
    print(f"  • [DIMENSIÓN CRUDO ORIGINAL]: {df_train.shape[0]:,} filas × {df_train.shape[1]} columnas")

    if len(df_train) > MAX_SAMPLES:
        df_train = df_train.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
        print(f"  • [DIMENSIÓN ACOTADA]: {df_train.shape[0]:,} muestras de imágenes (784 píxeles)")

    y = df_train.iloc[:, 0].values
    X_raw = df_train.iloc[:, 1:].values / 255.0

    print("\n" + "-"*70)
    print(f" MATRIZ FINAL LIMPIA (X): {X_raw.shape[0]} muestras × {X_raw.shape[1]} píxeles")
    print("-" * 70)

    return X_raw, y

# =====================================================================
# REJILLAS DE HIPERPARÁMETROS PARA BÚSQUEDA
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
                'min_samples_split': [2, 5]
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
                'hidden_layer_sizes': [(100,), (200,), (100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'solver': ['adam']
            }
        )
    }

# =====================================================================
# EJECUCIÓN EXPERIMENTAL CON OPTIMIZACIÓN Y N=15 RUNS
# =====================================================================
def ejecutar_clasificacion_optimizada():
    X, y = load_and_preprocess_fashion()

    print("\n" + "="*80)
    print(f" INICIANDO CLASIFICACIÓN CON OPTIMIZACIÓN DE HIPERPARÁMETROS (N={N_RUNS})")
    print("="*80)

    espacios = obtener_espacio_hiperparametros()

    for nombre, (base_model, param_grid) in espacios.items():
        id_exp = f"Fashion_Class_Opt_{nombre}"
        historico = {
            "train_acc": [], "test_acc": [], "time": [], "energy_kwh": [],
            "co2_cc": [], "co2_ct": [], "co2_it": []
        }

        print(f"\n---> [FASE 1] Buscando mejores hiperparámetros para: {nombre}")
        
        # Búsqueda preliminar de hiperparámetros sobre el 80% de datos
        X_tr_opt, _, y_tr_opt, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        scaler_opt = StandardScaler()
        X_tr_opt_s = scaler_opt.fit_transform(X_tr_opt)

        search = RandomizedSearchCV(
            base_model, param_distributions=param_grid, n_iter=5, cv=3,
            scoring='accuracy', random_state=42, n_jobs=-1
        )
        search.fit(X_tr_opt_s, y_tr_opt)
        mejores_params = search.best_params_
        print(f"  ✓ Mejores hiperparámetros encontrados para {nombre}: {mejores_params}")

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

            # Instanciación con mejores hiperparámetros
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

            print(f"  [{nombre} RUN {r+1:02d}/{N_RUNS}] Tiempo: {exec_time:.4f}s | Prec. Train: {tr_acc:.4f} | Prec. Test: {te_acc:.4f} | CO2 CodeCarbon: {g_cc:.6f}g")
            free_mem()

        print(f"\n>>>> PROMEDIOS FINALES MODELO OPTIMIZADO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Hiperparámetros Óptimos:      {mejores_params}")
        print(f"  • Precisión Entrenamiento Media: {np.mean(historico['train_acc']):.4f} +/- {np.std(historico['train_acc']):.4f}")
        print(f"  • Precisión Test (Prueba) Media: {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Medio:                  {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida:             {np.mean(historico['energy_kwh']):.8f} kWh")
        print(f"  • CO2 CodeCarbon Medio:          {np.mean(historico['co2_cc']):.6f} g")

if __name__ == "__main__":
    ejecutar_clasificacion_optimizada()
