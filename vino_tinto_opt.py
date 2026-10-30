import time
import pandas as pd
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# 1. Inicializar CodeCarbon (si está disponible)
try:
    from codecarbon import EmissionsTracker
    CODECARBON_AVAILABLE = True
except ImportError:
    CODECARBON_AVAILABLE = False
    print("Aviso: CodeCarbon no está disponible.")

# 2. Cargar el dataset de Vino Tinto
ruta_local = "./winequality-red.csv"
print(f"Cargando dataset de Vino Tinto desde: {ruta_local}...\n")
df = pd.read_csv(ruta_local, sep=";")

# 3. Preprocesamiento (Metodología de Rafael)
y = (df["quality"] >= 7).astype(int)
X = df.drop(columns=["quality"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

emissions_dir = "./emissions_logs_red"
os.makedirs(emissions_dir, exist_ok=True)

# =====================================================================
# FASE 1: MODELO BASE (Configuración original de Rafael)
# =====================================================================
print("="*60)
print(" FASE 1: Máquina de Vectores de Soporte (SVM) - MODELO BASE (Vino Tinto)")
print("="*60)

# Hiperparámetros exactos de la memoria (kernel='rbf', C=1.0, gamma='scale')
svm_base = SVC(
    kernel='rbf', 
    C=1.0, 
    gamma='scale', 
    random_state=42
)

tracker_base = None
if CODECARBON_AVAILABLE:
    tracker_base = EmissionsTracker(
        project_name="SVM_Base_Red",
        output_dir=emissions_dir,
        log_level='error'
    )
    tracker_base.start()

start_time_base = time.perf_counter()
svm_base.fit(X_train_scaled, y_train)
end_time_base = time.perf_counter()

# Detener tracker base
emissions_kg_base = 0
energy_kwh_base = 0
if tracker_base is not None:
    emisiones_raw = tracker_base.stop()
    emissions_kg_base = emisiones_raw if emisiones_raw else 0
    energy_kwh_base = getattr(tracker_base, 'final_energy_consumed', 0)

# Evaluar base
train_acc_base = accuracy_score(y_train, svm_base.predict(X_train_scaled))
test_acc_base = accuracy_score(y_test, svm_base.predict(X_test_scaled))
time_base = end_time_base - start_time_base

print(f"Precisión en Entrenamiento: {train_acc_base:.4f}")
print(f"Precisión en Test:          {test_acc_base:.4f}")
print(f"Tiempo de ejecución:        {time_base:.4f} s")
if CODECARBON_AVAILABLE:
    print(f"Energía consumida:          {energy_kwh_base:.6f} kWh")
    print(f"Emisiones de CO2:           {emissions_kg_base * 1000:.6f} g\n")


# =====================================================================
# FASE 2: MODELO OPTIMIZADO (GridSearchCV)
# =====================================================================
print("="*60)
print(" FASE 2: Máquina de Vectores de Soporte (SVM) - MODELO OPTIMIZADO (Vino Tinto)")
print("="*60)

svm_opt = SVC(random_state=42)

# Malla de hiperparámetros
param_grid = {
    'C': [0.1, 1.0, 10.0],
    'kernel': ['linear', 'rbf'],
    'gamma': ['scale', 'auto', 0.1]
}

grid = GridSearchCV(
    estimator=svm_opt, 
    param_grid=param_grid, 
    cv=5, 
    scoring='accuracy', 
    n_jobs=-1
)

tracker_opt = None
if CODECARBON_AVAILABLE:
    tracker_opt = EmissionsTracker(
        project_name="SVM_Opt_Red",
        output_dir=emissions_dir,
        log_level='error'
    )
    tracker_opt.start()

start_time_opt = time.perf_counter()
grid.fit(X_train_scaled, y_train)
end_time_opt = time.perf_counter()

# Detener tracker opt
emissions_kg_opt = 0
energy_kwh_opt = 0
if tracker_opt is not None:
    emisiones_raw = tracker_opt.stop()
    emissions_kg_opt = emisiones_raw if emisiones_raw else 0
    energy_kwh_opt = getattr(tracker_opt, 'final_energy_consumed', 0)

# Evaluar opt
best_svm = grid.best_estimator_
train_acc_opt = accuracy_score(y_train, best_svm.predict(X_train_scaled))
test_acc_opt = accuracy_score(y_test, best_svm.predict(X_test_scaled))
time_opt = end_time_opt - start_time_opt

print(f"Mejores hiperparámetros:    {grid.best_params_}")
print(f"Precisión en Entrenamiento: {train_acc_opt:.4f}")
print(f"Precisión en Test:          {test_acc_opt:.4f}")
print(f"Tiempo de ejecución:        {time_opt:.4f} s")
if CODECARBON_AVAILABLE:
    print(f"Energía consumida:          {energy_kwh_opt:.6f} kWh")
    print(f"Emisiones de CO2:           {emissions_kg_opt * 1000:.6f} g\n")


# =====================================================================
# CONCLUSIÓN COMPARATIVA
# =====================================================================
print("="*60)
print(" RESUMEN COMPARATIVO (SVM - Vino Tinto)")
print("="*60)
mejora_acc_train = (train_acc_opt - train_acc_base) * 100
mejora_acc_test = (test_acc_opt - test_acc_base) * 100
aumento_tiempo = time_opt / time_base if time_base > 0 else 0

print(f"Mejora en precisión (Entrenamiento): {mejora_acc_train:+.2f}%")
print(f"Mejora en precisión (Test):          {mejora_acc_test:+.2f}%")
print(f"El modelo optimizado tardó {aumento_tiempo:.1f} veces más que el modelo base.")

if CODECARBON_AVAILABLE and emissions_kg_base > 0:
    aumento_emisiones = emissions_kg_opt / emissions_kg_base
    print(f"El modelo optimizado contaminó {aumento_emisiones:.1f} veces más que el modelo base.")
