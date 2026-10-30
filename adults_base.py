import time
import os
import gc
import warnings
import logging
import numpy as np
import pandas as pd

# --- SILENCIAMIENTO DE ADVERTENCIAS Y LOGS ---
warnings.filterwarnings('ignore')
logging.getLogger("apscheduler").setLevel(logging.CRITICAL)  # ruido de Eco2AI

# --- IMPORTACIONES DE SKLEARN ---
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# --- IMPORTACIÓN SEGURA DE AUDITORES ENERGÉTICOS ---
# Herramientas compatibles con Windows sin GPU NVIDIA:
#   1) CodeCarbon    pip install codecarbon
#   2) Eco2AI        pip install eco2ai "setuptools<81"   (requiere pandas<3)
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
N_RUNS = 5  # 5 ejecuciones independientes por modelo
EMISSIONS_DIR = "./emissions_logs"
os.makedirs(EMISSIONS_DIR, exist_ok=True)

# --- PARÁMETROS DE LA ESTIMACIÓN POR FÓRMULA ---
# potencia (W) = TDP_CPU_W * uso_medio_CPU + RAM_usada_GB * W_POR_GB_RAM
# energía (kWh) = potencia * tiempo * PUE / 1000 / 3600
TDP_CPU_W = 15.0           # Intel Core i5-8350U (TDP 15 W); cámbialo si usas otra CPU
W_POR_GB_RAM = 0.3725      # valor de referencia de Green Algorithms
PUE = 1.0                  # 1.0 para un PC personal; ~1.5-1.7 si fuera un centro de datos
FACTOR_CO2_G_KWH = 150.0   # g CO2 / kWh, ajústalo al mix eléctrico y año de referencia


# =====================================================================
# AUDITORES ENERGÉTICOS
# =====================================================================
def _aviso(tracker, fase, e):
    """Muestra el error real en vez de tragárselo en silencio"""
    print(f"  [AVISO] {tracker} falló en {fase}: {type(e).__name__}: {e}")


def energia_codecarbon_kwh(tracker):
    datos = getattr(tracker, "final_emissions_data", None)
    if datos is not None and hasattr(datos, "energy_consumed"):
        return float(datos.energy_consumed)
    return float(getattr(tracker, "final_energy_consumed", 0.0) or 0.0)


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


def iniciar_trackers(id_exp, run_dir, r):
    """Arranca los trackers. Orden: Eco2AI -> CodeCarbon -> Fórmula.
    Se paran en orden inverso, de modo que el arranque y la parada (lentos, varios
    segundos) de Eco2AI quedan FUERA de las ventanas de medición de los otros dos."""
    t = {"cc": None, "e2": None, "fo": None, "e2_csv": os.path.join(run_dir, "eco2ai.csv")}

    if E2_AVAILABLE:
        try:
            t["e2"] = eco2ai.Tracker(
                project_name=id_exp,
                experiment_description=f"run_{r}",
                file_name=t["e2_csv"],
                measure_period=1,        # por defecto 10 s; los runs son cortos
                alpha_2_code="ES",       # factor de emisión de España
                ignore_warnings=True,
            )
            t["e2"].start()
        except Exception as e:
            _aviso("Eco2AI", "arranque", e)
            t["e2"] = None

    if CC_AVAILABLE:
        try:
            t["cc"] = EmissionsTracker(project_name=id_exp, output_dir=run_dir, log_level='error')
            t["cc"].start()
        except Exception as e:
            _aviso("CodeCarbon", "arranque", e)
            t["cc"] = None

    if FO_AVAILABLE:
        try:
            t["fo"] = EstimadorFormula()
            t["fo"].start()
        except Exception as e:
            _aviso("Fórmula", "arranque", e)
            t["fo"] = None

    return t


def detener_trackers(t):
    """Para los trackers (orden inverso al de arranque) y devuelve energía (kWh) y CO2 (g)"""
    res = {"kwh_cc": 0.0, "g_cc": 0.0, "kwh_e2": 0.0, "g_e2": 0.0, "kwh_fo": 0.0, "g_fo": 0.0}

    if t["fo"]:
        try:
            res["kwh_fo"], res["g_fo"] = t["fo"].stop()
        except Exception as e:
            _aviso("Fórmula", "parada", e)

    if t["cc"]:
        try:
            cc_raw = t["cc"].stop()
            res["g_cc"] = (cc_raw * 1000.0) if cc_raw else 0.0
            res["kwh_cc"] = energia_codecarbon_kwh(t["cc"])
        except Exception as e:
            _aviso("CodeCarbon", "parada", e)

    if t["e2"]:
        try:
            t["e2"].stop()
            res["g_e2"], res["kwh_e2"] = extraer_co2_eco2ai(t["e2_csv"])
        except Exception as e:
            _aviso("Eco2AI", "parada", e)

    return res


# =====================================================================
# MODELOS BASE DE CLASIFICACIÓN (ADULTS)
# =====================================================================
def obtener_modelos_clasificacion_base():
    """Configuración estándar de modelos base del TFG"""
    return {
        "Decision Tree": DecisionTreeClassifier(max_depth=5, criterion='entropy', min_samples_split=10, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42),
        "SVM": SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(200,), solver='adam', max_iter=300, random_state=42, early_stopping=True, validation_fraction=0.1)
    }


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


def evaluar_clasificacion_base(X, y, dataset_name):
    print("\n" + "="*80)
    print(" EVALUACIÓN DE MODELOS BASE EN DATASET ADULTS (CENSUS INCOME)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")

    print(f"Dataset cargado correctamente: {X.shape[0]} observaciones, {X.shape[1]} características.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print(f"Muestras Entrenamiento: {X_train_s.shape[0]} | Muestras Test: {X_test_s.shape[0]} | Características: {X_train_s.shape[1]}")

    dict_modelos = obtener_modelos_clasificacion_base()

    for nombre_modelo, modelo_base in dict_modelos.items():
        id_exp = f"{dataset_name}_{nombre_modelo.replace(' ', '_')}"
        print("\n" + "-"*80)
        print(f" MODELO ({list(dict_modelos.keys()).index(nombre_modelo)+1}/{len(dict_modelos)}): {nombre_modelo} - Dataset {dataset_name}")
        print("-" * 80)

        historico = {k: [] for k in [
            "train_acc", "test_acc", "time",
            "energy_cc", "co2_cc", "energy_e2", "co2_e2", "energy_fo", "co2_fo"
        ]}

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)
            modelo = clone(modelo_base)

            # 1. Arrancar Trackers
            trackers = iniciar_trackers(id_exp, run_dir, r)

            # 2. Entrenamiento
            start_time = time.perf_counter()
            modelo.fit(X_train_s, y_train)
            end_time = time.perf_counter()
            tiempo_ejecucion = end_time - start_time

            # 3. Detener Trackers
            res = detener_trackers(trackers)

            # 4. Evaluación
            train_acc = accuracy_score(y_train, modelo.predict(X_train_s))
            test_acc = accuracy_score(y_test, modelo.predict(X_test_s))

            historico["train_acc"].append(train_acc)
            historico["test_acc"].append(test_acc)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_cc"].append(res["kwh_cc"])
            historico["co2_cc"].append(res["g_cc"])
            historico["energy_e2"].append(res["kwh_e2"])
            historico["co2_e2"].append(res["g_e2"])
            historico["energy_fo"].append(res["kwh_fo"])
            historico["co2_fo"].append(res["g_fo"])

            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo: {tiempo_ejecucion:.4f}s | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
            print(f"             CodeCarbon: {res['g_cc']:.6f}g ({res['kwh_cc']:.6f} kWh) | "
                  f"Eco2AI: {res['g_e2']:.6f}g ({res['kwh_e2']:.6f} kWh) | "
                  f"Fórmula: {res['g_fo']:.6f}g ({res['kwh_fo']:.6f} kWh)")

            gc.collect()

        print(f"\n>>>> PROMEDIOS FINALES MODELO BASE: {nombre_modelo} (Dataset {dataset_name}) <<<<")
        print(f"  • Precisión Entrenamiento: {np.mean(historico['train_acc']):.4f}")
        print(f"  • Precisión Test:          {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Ejecución Medio:  {np.mean(historico['time']):.4f} s")
        print(f"  • CO2 CodeCarbon Medio:    {np.mean(historico['co2_cc']):.6f} g   | Energía: {np.mean(historico['energy_cc']):.6f} kWh")
        print(f"  • CO2 Eco2AI Medio:        {np.mean(historico['co2_e2']):.6f} g   | Energía: {np.mean(historico['energy_e2']):.6f} kWh")
        print(f"  • CO2 Fórmula Medio:       {np.mean(historico['co2_fo']):.6f} g   | Energía: {np.mean(historico['energy_fo']):.6f} kWh")


# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    X, y = load_adult_dataset()
    evaluar_clasificacion_base(X, y, "Adults")
