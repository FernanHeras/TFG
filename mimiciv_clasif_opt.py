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
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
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
N_RUNS = 2          # ejecuciones independientes por modelo (tu valor original)
RUTA_DATOS = r"C:\Users\UAH\Desktop\TFG-FERNANDO"
# Misma estructura interna que tu ruta original (...\TFG\MIMIC-IV\mimiciv\...), colgando de la carpeta del TFG
MIMIC_DIR = os.path.join(RUTA_DATOS, "MIMIC-IV", "mimiciv", "physionet.org", "files", "mimiciv", "2.2")
HOSP_DIR = os.path.join(MIMIC_DIR, "hosp")
ICU_DIR = os.path.join(MIMIC_DIR, "icu")

CHUNK_SIZE = 200000  # Lectura por lotes
# Tu script original NO medía la búsqueda de hiperparámetros, solo el entrenamiento del modelo ya optimizado.
# Pon True para medir TAMBIÉN la búsqueda (RandomizedSearchCV) con los tres medidores.
MEDIR_BUSQUEDA = False
EMISSIONS_DIR = os.path.join(RUTA_DATOS, "emissions_logs_clasificacion_opt")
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
    """Estima energía y CO2 con TDP x uso real de CPU + RAM, sin hardware especial.

    Suma el tiempo de CPU de TODOS los procesos (padre + hijos) tomando una foto al empezar y
    otra al parar. Hace falta cuando el código usa procesos hijo (p. ej. RandomizedSearchCV con
    n_jobs=-1), porque en Windows psutil no suma el tiempo de los hijos al del padre."""
    def __init__(self):
        self.proc = psutil.Process()
        self.n_logicos = psutil.cpu_count(logical=True) or 1

    def _foto(self):
        """Devuelve ({pid: segundos_cpu}, ram_total_bytes) del proceso y todos sus hijos"""
        cpu, ram = {}, 0
        for p in [self.proc] + self.proc.children(recursive=True):
            try:
                t = p.cpu_times()
                cpu[p.pid] = t.user + t.system
                ram += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return cpu, ram

    def start(self):
        self.t0 = time.perf_counter()
        self.cpu0, _ = self._foto()

    def stop(self):
        dt = max(time.perf_counter() - self.t0, 1e-9)
        cpu1, ram_bytes = self._foto()
        cpu_s = sum(max(v - self.cpu0.get(pid, 0.0), 0.0) for pid, v in cpu1.items())
        uso = min(max(cpu_s / (dt * self.n_logicos), 0.0), 1.0)  # fracción media de la CPU
        potencia_w = TDP_CPU_W * uso + (ram_bytes / 1e9) * W_POR_GB_RAM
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


def medir(id_exp, run_dir, r, funcion):
    """Ejecuta `funcion` dentro de la ventana de medición de los tres trackers.
    Devuelve (resultado, tiempo_s, res_energia)."""
    os.makedirs(run_dir, exist_ok=True)
    trackers = iniciar_trackers(id_exp, run_dir, r)
    t0 = time.perf_counter()
    resultado = funcion()
    t1 = time.perf_counter()
    res = detener_trackers(trackers)
    return resultado, t1 - t0, res


def traza_energia(res, decimales=8):
    print(f"             CodeCarbon: {res['g_cc']:.6f}g ({res['kwh_cc']:.{decimales}f} kWh) | "
          f"Eco2AI: {res['g_e2']:.6f}g ({res['kwh_e2']:.{decimales}f} kWh) | "
          f"Fórmula: {res['g_fo']:.6f}g ({res['kwh_fo']:.{decimales}f} kWh)")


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
        print(f"⚠️ No se encontró {diag_file}.")
        print("⚠️ Generando dataset SINTÉTICO de prueba: los resultados NO son de MIMIC-IV real.")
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
# EJECUCIÓN EXPERIMENTAL CON OPTIMIZACIÓN Y EVALUACIÓN
# =====================================================================
def ejecutar_clasificacion_optimizada():
    X, y = extract_and_clean_classification_mimic()

    print("\n" + "="*80)
    print(f" INICIANDO CLASIFICACIÓN MIMIC-IV OPTIMIZADA (N={N_RUNS} EJECUCIONES DINÁMICAS)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")
    print(f"Medición de la búsqueda de hiperparámetros: {'SÍ' if MEDIR_BUSQUEDA else 'NO (solo el entrenamiento del modelo optimizado)'}")

    espacios = obtener_espacio_hiperparametros()

    for nombre, (base_model, param_grid) in espacios.items():
        id_exp = f"MIMIC_Class_Opt_{nombre}"
        historico = {k: [] for k in [
            "train_acc", "test_acc", "time",
            "energy_cc", "co2_cc", "energy_e2", "co2_e2", "energy_fo", "co2_fo"
        ]}

        print(f"\n---> [FASE 1] Buscando mejores hiperparámetros para: {nombre}")
        X_tr_opt, _, y_tr_opt, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        scaler_opt = StandardScaler()
        X_tr_opt_s = scaler_opt.fit_transform(X_tr_opt)

        search = RandomizedSearchCV(
            base_model, param_distributions=param_grid, n_iter=5, cv=3,
            scoring='accuracy', random_state=42, n_jobs=-1
        )

        if MEDIR_BUSQUEDA:
            _, t_busqueda, res_busqueda = medir(
                f"{id_exp}_busqueda", f"{EMISSIONS_DIR}/{id_exp}_busqueda", 0,
                lambda: search.fit(X_tr_opt_s, y_tr_opt)
            )
            print(f"  [BÚSQUEDA {nombre}] Tiempo: {t_busqueda:.4f}s")
            traza_energia(res_busqueda)
        else:
            search.fit(X_tr_opt_s, y_tr_opt)

        mejores_params = search.best_params_
        print(f"  ✓ Mejores hiperparámetros para {nombre}: {mejores_params}")

        print(f"\n---> [FASE 2] Evaluando modelo optimizado en {N_RUNS} ejecuciones dinámicas...")

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"

            seed_actual = 42 + r
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=seed_actual, stratify=y
            )
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_train)
            X_te_s = scaler.transform(X_test)

            m = base_model.set_params(**mejores_params)
            m.set_params(random_state=seed_actual)

            # Trackers alrededor del entrenamiento del modelo optimizado
            _, exec_time, res = medir(id_exp, run_dir, r, lambda: m.fit(X_tr_s, y_train))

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
            traza_energia(res)
            gc.collect()

        print(f"\n>>>> PROMEDIOS FINALES MODELO OPTIMIZADO {nombre} (N={N_RUNS}) <<<<")
        print(f"  • Configuración Óptima:          {mejores_params}")
        print(f"  • Precisión Entrenamiento Media: {np.mean(historico['train_acc']):.4f} +/- {np.std(historico['train_acc']):.4f}")
        print(f"  • Precisión Test (Prueba) Media: {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Medio:                  {np.mean(historico['time']):.4f} s")
        print(f"  • CO2 CodeCarbon Medio:          {np.mean(historico['co2_cc']):.6f} g   | Energía: {np.mean(historico['energy_cc']):.8f} kWh")
        print(f"  • CO2 Eco2AI Medio:              {np.mean(historico['co2_e2']):.6f} g   | Energía: {np.mean(historico['energy_e2']):.8f} kWh")
        print(f"  • CO2 Fórmula Medio:             {np.mean(historico['co2_fo']):.6f} g   | Energía: {np.mean(historico['energy_fo']):.8f} kWh")

if __name__ == "__main__":
    ejecutar_clasificacion_optimizada()
