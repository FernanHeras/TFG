import time
import pandas as pd
import numpy as np
import os
import gc
import re
import warnings
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')

# --- IMPORTACIÓN SEGURA DE AUDITORES ENERGÉTICOS ---
try:
    from codecarbon import EmissionsTracker
    CC_AVAILABLE = True
except Exception:
    CC_AVAILABLE = False

try:
    from carbontracker.tracker import CarbonTracker
    CT_AVAILABLE = True
except Exception:
    CT_AVAILABLE = False

try:
    from experiment_impact_tracker.compute_tracker import ImpactTracker
    from experiment_impact_tracker.data_interface import DataInterface
    IT_AVAILABLE = True
except Exception:
    IT_AVAILABLE = False

# --- CONFIGURACIÓN GENERAL ---
N_RUNS = 5  # Número de ejecuciones configurables por modelo
EMISSIONS_DIR = "./emissions_logs"
os.makedirs(EMISSIONS_DIR, exist_ok=True)

# --- FUNCIONES AUXILIARES ---
def extraer_co2_carbontracker(log_dir):
    """Extrae las emisiones en gramos desde el fichero de log de CarbonTracker"""
    log_file = os.path.join(log_dir, "carbontracker_output.txt")
    if not os.path.exists(log_file):
        return 0.0
    try:
        with open(log_file, "r") as f:
            content = f.read()
        matches = re.findall(r"([\d\.]+)\s*g", content)
        if matches:
            return float(matches[-1])
    except Exception:
        pass
    return 0.0

def load_adult_dataset():
    """Carga y prepara el conjunto de datos Adults desde UCI Repository"""
    print("Descargando dataset Adults desde UCI...")
    train_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
    test_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"
    columns = ['age', 'workclass', 'fnlwgt', 'education', 'education-num',
               'marital-status', 'occupation', 'relationship', 'race', 'sex',
               'capital-gain', 'capital-loss', 'hours-per-week', 'native-country', 'income']
    
    train_data = pd.read_csv(train_url, names=columns, skipinitialspace=True, na_values='?')
    test_data = pd.read_csv(test_url, names=columns, skipinitialspace=True, skiprows=1, na_values='?')
    data = pd.concat([train_data, test_data], ignore_index=True)
    data = data.dropna()
    
    X = data.drop('income', axis=1)
    y = data['income'].apply(lambda x: 1 if '>50K' in str(x) else 0).values
    
    le = LabelEncoder()
    for column in X.select_dtypes(include=['object']).columns:
        X[column] = le.fit_transform(X[column])
        
    return X.values, y

def obtener_modelos():
    """Retorna los 4 modelos requeridos con sus hiperparámetros base originales"""
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, criterion='entropy', min_samples_split=10, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42),
        "SVM": SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(200,), solver='adam', max_iter=300, random_state=42, early_stopping=True, validation_fraction=0.1)
    }

# --- MOTOR DE EXPERIMENTACIÓN ---
def ejecutar_experimento_adults():
    print("\n" + "="*80)
    print(" EVALUACIÓN DE MODELOS BASE EN DATASET ADULTS (CENSUS INCOME)")
    print("="*80)
    
    # Carga y preprocesamiento de datos
    X, y = load_adult_dataset()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    print(f"Dataset cargado correctamente: {X.shape[0]} observaciones, {X.shape[1]} características.")
    print(f"Muestras Entrenamiento: {X_train_s.shape[0]} | Muestras Test: {X_test_s.shape[0]}")
    
    dict_modelos = obtener_modelos()
    
    for nombre_modelo, modelo_base in dict_modelos.items():
        id_exp = f"Adults_{nombre_modelo.replace(' ', '_')}"
        print("\n" + "-"*80)
        print(f" MODELO ({list(dict_modelos.keys()).index(nombre_modelo)+1}/4): {nombre_modelo} - Dataset Adults")
        print("-" * 80)
        
        historico = {
            "train_acc": [], "test_acc": [], "time": [], "energy_kwh": [],
            "co2_cc": [], "co2_ct": [], "co2_it": []
        }
        
        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)
            modelo = clone(modelo_base)  # Reiniciar el modelo para cada ejecución N
            
            # 1. Arrancar Trackers con aislamiento de fallos
            tracker_cc = None
            if CC_AVAILABLE:
                try:
                    tracker_cc = EmissionsTracker(project_name=id_exp, output_dir=run_dir, log_level='error')
                    tracker_cc.start()
                except Exception:
                    tracker_cc = None

            tracker_ct = None
            if CT_AVAILABLE:
                try:
                    tracker_ct = CarbonTracker(epochs=1, log_dir=run_dir, verbose=False)
                    tracker_ct.start()
                    tracker_ct.epoch_start()
                except Exception:
                    tracker_ct = None

            tracker_it = None
            if IT_AVAILABLE:
                try:
                    tracker_it = ImpactTracker(run_dir)
                    tracker_it.start()
                except Exception:
                    tracker_it = None

            # 2. Entrenamiento y Medición de Tiempo
            start_time = time.perf_counter()
            modelo.fit(X_train_s, y_train)
            end_time = time.perf_counter()
            tiempo_ejecucion = end_time - start_time
            
            # 3. Detener Trackers
            cc_raw = 0.0
            energy_kwh = 0.0
            if tracker_cc:
                try:
                    cc_raw = tracker_cc.stop()
                    energy_kwh = getattr(tracker_cc, 'final_energy_consumed', 0.0)
                except Exception:
                    pass

            if tracker_ct:
                try:
                    tracker_ct.epoch_end()
                    tracker_ct.stop()
                except Exception:
                    pass

            if tracker_it:
                try:
                    tracker_it.stop()
                except Exception:
                    pass

            # 4. Extracción de Métricas de CO2 (g)
            g_codecarbon = (cc_raw * 1000.0) if cc_raw else 0.0
            g_carbontracker = extraer_co2_carbontracker(run_dir)
            
            g_impacttracker = 0.0
            if IT_AVAILABLE:
                try:
                    g_impacttracker = DataInterface([run_dir]).get_total_carbon_wasted()
                except Exception:
                    pass

            # 5. Evaluación de rendimiento
            train_acc = accuracy_score(y_train, modelo.predict(X_train_s))
            test_acc = accuracy_score(y_test, modelo.predict(X_test_s))
            
            historico["train_acc"].append(train_acc)
            historico["test_acc"].append(test_acc)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_kwh"].append(energy_kwh if energy_kwh else 0.0)
            historico["co2_cc"].append(g_codecarbon)
            historico["co2_ct"].append(g_carbontracker)
            historico["co2_it"].append(g_impacttracker)
            
            # Traza detallada por ejecucion N
            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo: {tiempo_ejecucion:.4f}s | Prec. Train: {train_acc:.4f} | Prec. Test: {test_acc:.4f}")
            print(f"             Energía: {energy_kwh:.6f} kWh | CO2 -> CodeCarbon: {g_codecarbon:.6f}g | CarbonTracker: {g_carbontracker:.6f}g | ImpactTracker: {g_impacttracker:.6f}g")
            
            gc.collect()

        # --- RESUMEN PROMEDIO DEL MODELO ---
        print(f"\n>>>> PROMEDIOS FINALES MODELO BASE: {nombre_modelo} (Dataset Adults) <<<<")
        print(f"  • Precisión Entrenamiento: {np.mean(historico['train_acc']):.4f}")
        print(f"  • Precisión Test:          {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Ejecución Medio:  {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida Media: {np.mean(historico['energy_kwh']):.6f} kWh")
        print(f"  • CO2 CodeCarbon Medio:    {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio: {np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio: {np.mean(historico['co2_it']):.6f} g")

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    ejecutar_experimento_adults()
