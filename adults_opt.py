import time
import pandas as pd
import numpy as np
import os
import gc
import warnings
import optuna
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore')
import logging
logging.getLogger("apscheduler").setLevel(logging.CRITICAL)  # ruido de Eco2AI
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --- IMPORTACIÓN SEGURA DE AUDITORES ENERGÉTICOS ---
# Herramientas compatibles con Windows sin GPU NVIDIA:
#   1) CodeCarbon    pip install codecarbon
#   2) Eco2AI        pip install eco2ai
#   3) Fórmula       (Green Algorithms adaptada, usa psutil, que ya instala CodeCarbon)
try:
    from codecarbon import EmissionsTracker
    CC_AVAILABLE = True
except Exception as e:
    CC_AVAILABLE = False
    print(f"[AVISO] CodeCarbon no disponible: {type(e).__name__}: {e}")

USAR_ECO2AI = True   # ponlo en False si Eco2AI da problemas en tu entorno

try:
    if not USAR_ECO2AI:
        raise RuntimeError("desactivado manualmente (USAR_ECO2AI = False)")
    import eco2ai
    E2_AVAILABLE = True
except Exception as e:
    E2_AVAILABLE = False
    print(f"[AVISO] Eco2AI no disponible: {type(e).__name__}: {e}")

try:
    import psutil
    FO_AVAILABLE = True
except Exception as e:
    FO_AVAILABLE = False
    print(f"[AVISO] Estimación por fórmula no disponible (falta psutil): {type(e).__name__}: {e}")

# --- CONFIGURACIÓN GENERAL ---
N_RUNS = 5      # 5 ejecuciones independientes por cada modelo
N_TRIALS = 10   # Pruebas por estudio de Optuna
EMISSIONS_DIR = "./emissions_logs"
os.makedirs(EMISSIONS_DIR, exist_ok=True)

# --- PARÁMETROS DE LA ESTIMACIÓN POR FÓRMULA ---
# potencia (W) = TDP_CPU_W * uso_medio_CPU + RAM_usada_GB * W_POR_GB_RAM
# energía (kWh) = potencia * tiempo * PUE / 1000 / 3600
TDP_CPU_W = 15.0           # Intel Core i5-8350U (TDP 15 W); cámbialo si usas otra CPU
W_POR_GB_RAM = 0.3725      # valor de referencia de Green Algorithms
PUE = 1.0                  # 1.0 para un PC personal; ~1.5-1.7 si fuera un centro de datos
FACTOR_CO2_G_KWH = 150.0   # g CO2 / kWh, ajústalo al mix eléctrico y año de referencia


# --- FUNCIONES AUXILIARES ---
def _aviso(tracker, fase, e):
    """Muestra el error real en vez de tragárselo en silencio"""
    print(f"  [AVISO] {tracker} falló en {fase}: {type(e).__name__}: {e}")


# CodeCarbon
def energia_codecarbon_kwh(tracker):
    datos = getattr(tracker, "final_emissions_data", None)
    if datos is not None and hasattr(datos, "energy_consumed"):
        return float(datos.energy_consumed)
    return float(getattr(tracker, "final_energy_consumed", 0.0) or 0.0)


# Eco2AI
def extraer_co2_eco2ai(csv_path):
    """Devuelve (gramos CO2, kWh) de la última fila del CSV de Eco2AI"""
    if not os.path.exists(csv_path):
        print(f"  [AVISO] Eco2AI: no se generó {csv_path}")
        return 0.0, 0.0
    try:
        d = pd.read_csv(csv_path)
        ultima = d.iloc[-1]
        co2_g = float(ultima["CO2_emissions(kg)"]) * 1000.0
        kwh = float(ultima["power_consumption(kWh)"])
        return co2_g, kwh
    except Exception as e:
        _aviso("Eco2AI", "lectura del CSV", e)
        return 0.0, 0.0


# Estimación por fórmula
class EstimadorFormula:
    """Estima energía y CO2 con TDP x uso real de CPU + RAM, sin hardware especial"""
    def __init__(self):
        self.proc = psutil.Process()
        self.n_logicos = psutil.cpu_count(logical=True) or 1

    def _cpu_segundos(self):
        t = self.proc.cpu_times()
        return (t.user + t.system
                + getattr(t, "children_user", 0.0) + getattr(t, "children_system", 0.0))

    def start(self):
        self.t0 = time.perf_counter()
        self.c0 = self._cpu_segundos()

    def stop(self):
        dt = max(time.perf_counter() - self.t0, 1e-9)
        uso = (self._cpu_segundos() - self.c0) / (dt * self.n_logicos)
        uso = min(max(uso, 0.0), 1.0)   # fracción media de la CPU usada por este proceso
        ram_gb = self.proc.memory_info().rss / 1e9
        potencia_w = TDP_CPU_W * uso + ram_gb * W_POR_GB_RAM
        kwh = potencia_w * dt * PUE / 1000.0 / 3600.0
        return kwh, kwh * FACTOR_CO2_G_KWH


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

# --- OBJETIVOS DE OPTUNA ---
def objective_dt(trial, X_tr, y_tr):
    max_depth = trial.suggest_int('max_depth', 2, 30)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    criterion = trial.suggest_categorical('criterion', ['gini', 'entropy'])
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, criterion=criterion, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()

def objective_rf(trial, X_tr, y_tr):
    n_estimators = trial.suggest_int('n_estimators', 10, 250)
    max_depth = trial.suggest_int('max_depth', 5, 40)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()

def objective_svm(trial, X_tr, y_tr):
    c = trial.suggest_float('C', 0.1, 10.0, log=True)
    kernel = trial.suggest_categorical('kernel', ['rbf', 'linear'])
    model = SVC(C=c, kernel=kernel, gamma='scale', random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=2).mean()

def objective_mlp(trial, X_tr, y_tr):
    hidden_layer_size = trial.suggest_int('hidden_layer_size', 50, 400, step=50)
    lr_init = trial.suggest_float('learning_rate_init', 1e-4, 1e-1, log=True)
    model = MLPClassifier(hidden_layer_sizes=(hidden_layer_size,), learning_rate_init=lr_init, solver='adam', max_iter=300, random_state=42, early_stopping=True)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()

def instanciar_mejor_modelo(nombre, best_params):
    """Re-instancia el modelo óptimo a partir de los hiperparámetros encontrados"""
    if nombre == 'DT':
        return DecisionTreeClassifier(**best_params, random_state=42)
    elif nombre == 'RF':
        return RandomForestClassifier(**best_params, n_jobs=-1, random_state=42)
    elif nombre == 'SVM':
        return SVC(**best_params, gamma='scale', random_state=42)
    elif nombre == 'MLP':
        params = best_params.copy()
        hidden_size = params.pop('hidden_layer_size')
        return MLPClassifier(hidden_layer_sizes=(hidden_size,), **params, solver='adam', max_iter=300, random_state=42, early_stopping=True)


# --- MOTOR DE OPTIMIZACIÓN Y EXPERIMENTACIÓN ---
def ejecutar_optimizacion_optuna_adults():
    print("\n" + "="*80)
    print(" OPTIMIZACIÓN DE HIPERPARÁMETROS CON OPTUNA (DATASET ADULTS)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")

    # 1. Cargar y preparar datos
    X, y = load_adult_dataset()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"Dataset cargado correctamente: {X.shape[0]} muestras, {X.shape[1]} características.")
    print(f"Muestras Entrenamiento: {X_train_s.shape[0]} | Muestras Test: {X_test_s.shape[0]}")

    optimizations = {
        'DT': objective_dt,
        'RF': objective_rf,
        'SVM': objective_svm,
        'MLP': objective_mlp
    }

    for nombre_modelo, obj_func in optimizations.items():
        id_exp = f"Adults_OPTUNA_{nombre_modelo}"
        print("\n" + "-"*80)
        print(f" OPTIMIZANDO {nombre_modelo} CON OPTUNA ({N_TRIALS} TRIALS POR RUN) - DATASET ADULTS")
        print("-" * 80)

        historico = {
            "train_acc": [], "test_acc": [], "time": [],
            "energy_cc": [], "co2_cc": [],
            "energy_e2": [], "co2_e2": [],
            "energy_fo": [], "co2_fo": [],
            "best_params": []
        }

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            # 1. Arrancar Trackers
            # Orden: Eco2AI -> CodeCarbon -> Fórmula. Se paran en orden inverso, de modo que el
            # arranque y la parada (lentos, varios segundos) de Eco2AI quedan FUERA de las
            # ventanas de medición de los otros dos trackers.
            tracker_e2 = None
            e2_csv = os.path.join(run_dir, "eco2ai.csv")
            if E2_AVAILABLE:
                try:
                    tracker_e2 = eco2ai.Tracker(
                        project_name=id_exp,
                        experiment_description=f"run_{r}",
                        file_name=e2_csv,
                        measure_period=1,        # por defecto 10 s; los runs son cortos
                        alpha_2_code="ES",       # factor de emisión de España
                        ignore_warnings=True,
                    )
                    tracker_e2.start()
                except Exception as e:
                    _aviso("Eco2AI", "arranque", e)
                    tracker_e2 = None

            tracker_cc = None
            if CC_AVAILABLE:
                try:
                    tracker_cc = EmissionsTracker(project_name=id_exp, output_dir=run_dir, log_level='error')
                    tracker_cc.start()
                except Exception as e:
                    _aviso("CodeCarbon", "arranque", e)
                    tracker_cc = None

            tracker_fo = None
            if FO_AVAILABLE:
                try:
                    tracker_fo = EstimadorFormula()
                    tracker_fo.start()
                except Exception as e:
                    _aviso("Fórmula", "arranque", e)
                    tracker_fo = None

            # 2. Ejecutar Estudio de Optuna
            start_time = time.perf_counter()
            study = optuna.create_study(direction='maximize')
            study.optimize(lambda trial: obj_func(trial, X_train_s, y_train), n_trials=N_TRIALS)
            end_time = time.perf_counter()
            tiempo_ejecucion = end_time - start_time

            # 3. Detener Trackers y extraer energía (kWh) y CO2 (g)
            kwh_fo, g_formula = 0.0, 0.0
            if tracker_fo:
                try:
                    kwh_fo, g_formula = tracker_fo.stop()
                except Exception as e:
                    _aviso("Fórmula", "parada", e)

            cc_raw, kwh_cc = 0.0, 0.0
            if tracker_cc:
                try:
                    cc_raw = tracker_cc.stop()
                    kwh_cc = energia_codecarbon_kwh(tracker_cc)
                except Exception as e:
                    _aviso("CodeCarbon", "parada", e)
            g_codecarbon = (cc_raw * 1000.0) if cc_raw else 0.0

            g_eco2ai, kwh_e2 = 0.0, 0.0
            if tracker_e2:
                try:
                    tracker_e2.stop()
                    g_eco2ai, kwh_e2 = extraer_co2_eco2ai(e2_csv)
                except Exception as e:
                    _aviso("Eco2AI", "parada", e)

            # 4. Re-entrenar y evaluar el mejor modelo
            best_params = study.best_params
            best_model = instanciar_mejor_modelo(nombre_modelo, best_params)
            best_model.fit(X_train_s, y_train)

            train_acc = accuracy_score(y_train, best_model.predict(X_train_s))
            test_acc = accuracy_score(y_test, best_model.predict(X_test_s))

            historico["train_acc"].append(train_acc)
            historico["test_acc"].append(test_acc)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_cc"].append(kwh_cc)
            historico["co2_cc"].append(g_codecarbon)
            historico["energy_e2"].append(kwh_e2)
            historico["co2_e2"].append(g_eco2ai)
            historico["energy_fo"].append(kwh_fo)
            historico["co2_fo"].append(g_formula)
            historico["best_params"].append(best_params)

            # Imprimir traza por cada ejecución N
            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo Búsqueda: {tiempo_ejecucion:.4f}s | Prec. Train: {train_acc:.4f} | Prec. Test: {test_acc:.4f}")
            print(f"             CodeCarbon: {g_codecarbon:.6f}g ({kwh_cc:.6f} kWh) | Eco2AI: {g_eco2ai:.6f}g ({kwh_e2:.6f} kWh) | Fórmula: {g_formula:.6f}g ({kwh_fo:.6f} kWh)")
            print(f"             Mejores Parámetros: {best_params}")

            gc.collect()

        # --- RESUMEN PROMEDIO DEL MODELO OPTIMIZADO ---
        print(f"\n>>>> PROMEDIOS FINALES OPTUNA (N={N_RUNS} RUNS): {nombre_modelo} (Dataset Adults) <<<<")
        print(f"  • Mejores Hiperparámetros (Última Run): {historico['best_params'][-1]}")
        print(f"  • Precisión Entrenamiento Media: {np.mean(historico['train_acc']):.4f}")
        print(f"  • Precisión Test Media:          {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Búsqueda Medio:        {np.mean(historico['time']):.4f} s")
        print(f"  • CO2 CodeCarbon Medio:         {np.mean(historico['co2_cc']):.6f} g   | Energía: {np.mean(historico['energy_cc']):.6f} kWh")
        print(f"  • CO2 Eco2AI Medio:             {np.mean(historico['co2_e2']):.6f} g   | Energía: {np.mean(historico['energy_e2']):.6f} kWh")
        print(f"  • CO2 Fórmula Medio:            {np.mean(historico['co2_fo']):.6f} g   | Energía: {np.mean(historico['energy_fo']):.6f} kWh")


# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    ejecutar_optimizacion_optuna_adults()
