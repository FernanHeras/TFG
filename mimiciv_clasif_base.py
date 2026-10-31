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
N_RUNS = 2  # ejecuciones independientes por modelo (tu valor original)
RUTA_DATOS = r"C:\Users\UAH\Desktop\TFG-FERNANDO"
DATA_DIR = RUTA_DATOS   # carpeta con fashion-mnist_train.csv / fashion-mnist_test.csv
MAX_SAMPLES = 5000      # Submuestreo para asegurar ejecuciones rápidas en CPU local
EMISSIONS_DIR = os.path.join(RUTA_DATOS, "emissions_logs_fashion_class")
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
# CARGA, DOCUMENTACIÓN DE TAMAÑOS Y PREPROCESAMIENTO DE DATOS
# =====================================================================
def load_and_preprocess_fashion_classification():
    print("\n" + "="*80)
    print(" PIPELINE DE CARGA Y LIMPIEZA: CLASIFICACIÓN FASHION-MNIST")
    print("="*80)

    train_path = os.path.join(DATA_DIR, "fashion-mnist_train.csv")
    test_path = os.path.join(DATA_DIR, "fashion-mnist_test.csv")

    if not os.path.exists(train_path):
        train_path = os.path.join(DATA_DIR, "fashion-mnist_train")
        test_path = os.path.join(DATA_DIR, "fashion-mnist_test")

    if not os.path.exists(train_path):
        print(f"⚠️ No se encontró fashion-mnist_train(.csv) en {DATA_DIR}.")
        print("⚠️ Generando dataset SINTÉTICO de prueba: los resultados NO son de Fashion-MNIST real.")
        np.random.seed(42)
        X = np.random.uniform(0, 1, (MAX_SAMPLES, 784))
        y = np.random.randint(0, 10, size=MAX_SAMPLES)
        return X, y

    print(f"[PASO 1] Leyendo conjunto de datos desde: {train_path}")
    df_train = pd.read_csv(train_path)
    print(f"  • [DIMENSIÓN CRUDO TRAIN]: {df_train.shape[0]:,} filas × {df_train.shape[1]} columnas")

    # Submuestreo controlado si la máquina es local para optimizar tiempos de entrenamiento
    if len(df_train) > MAX_SAMPLES:
        df_train = df_train.sample(n=MAX_SAMPLES, random_state=42).reset_index(drop=True)
        print(f"  • [DIMENSIÓN ACOTADA]: {df_train.shape[0]:,} muestras de imágenes (784 píxeles)")

    y = df_train.iloc[:, 0].values
    X_raw = df_train.iloc[:, 1:].values / 255.0  # Normalización [0, 1] de píxeles

    print("\n" + "-"*70)
    print(f" MATRIZ FINAL DE CLASIFICACIÓN LIMPIA (X): {X_raw.shape[0]} muestras × {X_raw.shape[1]} píxeles")
    print(f" DISTRIBUCIÓN DE CLASES (10 Clases de Prendas): {np.bincount(y)}")
    print("-" * 70)

    return X_raw, y

# =====================================================================
# EJECUCIÓN EXPERIMENTAL (DT, RF, SVM, MLP CON PRECISIÓN TRAIN/TEST)
# =====================================================================
def obtener_modelo(nombre, seed):
    if nombre == 'DT':
        return DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=seed)
    elif nombre == 'RF':
        return RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=seed)
    elif nombre == 'SVM':
        return SVC(C=1.0, kernel='rbf', gamma='scale', random_state=seed)
    elif nombre == 'MLP':
        return MLPClassifier(hidden_layer_sizes=(200,), max_iter=200, random_state=seed)


def ejecutar_clasificacion_fashion():
    X, y = load_and_preprocess_fashion_classification()

    print("\n" + "="*80)
    print(f" INICIANDO CLASIFICACIÓN FASHION-MNIST (N={N_RUNS} EJECUCIONES DINÁMICAS)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")

    modelos_nombres = ['DT', 'RF', 'SVM', 'MLP']

    for nombre in modelos_nombres:
        id_exp = f"Fashion_Class_{nombre}"
        historico = {k: [] for k in [
            "train_acc", "test_acc", "time",
            "energy_cc", "co2_cc", "energy_e2", "co2_e2", "energy_fo", "co2_fo"
        ]}

        print(f"\n---> Evaluando Modelo: {nombre}")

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

            m = obtener_modelo(nombre, seed_actual)

            # 1. Arrancar trackers
            trackers = iniciar_trackers(id_exp, run_dir, r)

            # 2. Entrenamiento
            start = time.perf_counter()
            m.fit(X_tr_s, y_train)
            exec_time = time.perf_counter() - start

            # 3. Detener trackers
            res = detener_trackers(trackers)

            # 4. Evaluación
            tr_acc = accuracy_score(y_train, m.predict(X_tr_s))
            te_acc = accuracy_score(y_test, m.predict(X_te_s))

            historico["train_acc"].append(tr_acc)
            historico["test_acc"].append(te_acc)
            historico["time"].append(exec_time)
            historico["energy_cc"].append(res["kwh_cc"])
            historico["co2_cc"].append(res["g_cc"])
            historico["energy_e2"].append(res["kwh_e2"])
            historico["co2_e2"].append(res["g_e2"])
            historico["energy_fo"].append(res["kwh_fo"])
            historico["co2_fo"].append(res["g_fo"])

            print(f"  [{nombre} RUN {r+1:02d}/{N_RUNS}] Tiempo: {exec_time:.4f}s | Prec. Train: {tr_acc:.4f} | Prec. Test: {te_acc:.4f}")
            print(f"             CodeCarbon: {res['g_cc']:.6f}g ({res['kwh_cc']:.8f} kWh) | "
                  f"Eco2AI: {res['g_e2']:.6f}g ({res['kwh_e2']:.8f} kWh) | "
                  f"Fórmula: {res['g_fo']:.6f}g ({res['kwh_fo']:.8f} kWh)")
            gc.collect()

        print(f"\n>>>> PROMEDIOS FINALES MODELO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Precisión Entrenamiento Media: {np.mean(historico['train_acc']):.4f} +/- {np.std(historico['train_acc']):.4f}")
        print(f"  • Precisión Test (Prueba) Media: {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Medio:                  {np.mean(historico['time']):.4f} s")
        print(f"  • CO2 CodeCarbon Medio:          {np.mean(historico['co2_cc']):.6f} g   | Energía: {np.mean(historico['energy_cc']):.8f} kWh")
        print(f"  • CO2 Eco2AI Medio:              {np.mean(historico['co2_e2']):.6f} g   | Energía: {np.mean(historico['energy_e2']):.8f} kWh")
        print(f"  • CO2 Fórmula Medio:             {np.mean(historico['co2_fo']):.6f} g   | Energía: {np.mean(historico['energy_fo']):.8f} kWh")

if __name__ == "__main__":
    ejecutar_clasificacion_fashion()
