import time
import numpy as np
import pandas as pd
import os
import logging
import warnings
import torch

# Parche 1: Engañar a Pandas 2.0+ (Error del .view)
if not hasattr(pd.Series, 'view'):
    pd.Series.view = lambda self, dtype: self.astype(dtype)

# Parche 2: Desactivar bloqueo de seguridad de PyTorch 2.6+ (Error Unpickling)
original_load = torch.load
def patched_load(*args, **kwargs):
    kwargs['weights_only'] = False  # Forzamos a que permita cargar el modelo
    return original_load(*args, **kwargs)
torch.load = patched_load
# =================================================================

# Suprimir logs excesivos de NeuralProphet
logging.getLogger("WARN").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

# 1. Inicializar CodeCarbon
try:
    from codecarbon import EmissionsTracker
    CODECARBON_AVAILABLE = True
except ImportError:
    CODECARBON_AVAILABLE = False
    print("Aviso: CodeCarbon no está disponible.")

try:
    from neuralprophet import NeuralProphet
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    NP_AVAILABLE = True
except ImportError:
    NP_AVAILABLE = False
    print("Error: Necesitas instalar neuralprophet.")

if NP_AVAILABLE:
    # 2. Cargar el dataset de Air Passengers
    ruta_local = "AirPassengers.csv"
    print(f"Cargando dataset desde: {ruta_local}...\n")
    df = pd.read_csv(ruta_local)

    # 3. Preprocesamiento OBLIGATORIO para NeuralProphet
    df.columns = ['ds', 'y']
    df['ds'] = pd.to_datetime(df['ds'])
    df['y'] = df['y'].astype(float)

    # Partición temporal secuencial (80% train, 20% test)
    train_size = int(len(df) * 0.8)
    df_train = df.iloc[:train_size].copy()
    df_test = df.iloc[train_size:].copy()

    emissions_dir = "./emissions_logs_air"
    os.makedirs(emissions_dir, exist_ok=True)

    # =====================================================================
    # FASE 1: MODELO BASE
    # =====================================================================
    print("="*60)
    print(" FASE 1: NeuralProphet - MODELO BASE")
    print("="*60)

    tracker_base = EmissionsTracker(project_name="NP_Base", output_dir=emissions_dir, log_level='error') if CODECARBON_AVAILABLE else None
    if tracker_base: tracker_base.start()

    start_time_base = time.perf_counter()

    modelo_base = NeuralProphet()
    modelo_base.fit(df_train, freq="MS", progress=None)

    prediccion_base_df = modelo_base.predict(df_test)
    preds_base = prediccion_base_df['yhat1'].values
    y_test_real = df_test['y'].values

    end_time_base = time.perf_counter()

    emissions_kg_base = tracker_base.stop() if tracker_base else 0
    emissions_kg_base = emissions_kg_base if emissions_kg_base else 0

    rmse_base = np.sqrt(mean_squared_error(y_test_real, preds_base))
    mae_base = mean_absolute_error(y_test_real, preds_base)
    mape_base = np.mean(np.abs((y_test_real - preds_base) / y_test_real)) * 100
    time_base = end_time_base - start_time_base

    print(f"RMSE (Error Cuadrático Medio):  {rmse_base:.2f} pasajeros")
    print(f"MAE (Error Absoluto Medio):     {mae_base:.2f} pasajeros")
    print(f"MAPE (Error Porcentual):        {mape_base:.2f}%")
    print(f"Tiempo de ejecución:            {time_base:.4f} s")
    if CODECARBON_AVAILABLE: print(f"Emisiones de CO2:               {emissions_kg_base * 1000:.6f} g\n")


    # =====================================================================
    # FASE 2: MODELO OPTIMIZADO
    # =====================================================================
    print("="*60)
    print(" FASE 2: NeuralProphet - MODELO OPTIMIZADO")
    print("="*60)

    tracker_opt = EmissionsTracker(project_name="NP_Opt", output_dir=emissions_dir, log_level='error') if CODECARBON_AVAILABLE else None
    if tracker_opt: tracker_opt.start()

    start_time_opt = time.perf_counter()

    hiperparametros = [
        {'epochs': 50, 'learning_rate': 0.1},
        {'epochs': 100, 'learning_rate': 0.01}
    ]

    mejor_mae = float('inf')
    mejor_modelo = None
    mejores_params = None

    for params in hiperparametros:
        modelo_temp = NeuralProphet(epochs=params['epochs'], learning_rate=params['learning_rate'])
        modelo_temp.fit(df_train, freq="MS", progress=None)
        
        pred_temp = modelo_temp.predict(df_train)
        mae_temp = mean_absolute_error(df_train['y'], pred_temp['yhat1'].dropna())
        
        if mae_temp < mejor_mae:
            mejor_mae = mae_temp
            mejor_modelo = modelo_temp
            mejores_params = params

    prediccion_opt_df = mejor_modelo.predict(df_test)
    preds_opt = prediccion_opt_df['yhat1'].values

    end_time_opt = time.perf_counter()

    emissions_kg_opt = tracker_opt.stop() if tracker_opt else 0
    emissions_kg_opt = emissions_kg_opt if emissions_kg_opt else 0

    rmse_opt = np.sqrt(mean_squared_error(y_test_real, preds_opt))
    mae_opt = mean_absolute_error(y_test_real, preds_opt)
    mape_opt = np.mean(np.abs((y_test_real - preds_opt) / y_test_real)) * 100
    time_opt = end_time_opt - start_time_opt

    print(f"Mejores parámetros:             {mejores_params}")
    print(f"RMSE (Error Cuadrático Medio):  {rmse_opt:.2f} pasajeros")
    print(f"MAE (Error Absoluto Medio):     {mae_opt:.2f} pasajeros")
    print(f"MAPE (Error Porcentual):        {mape_opt:.2f}%")
    print(f"Tiempo de ejecución:            {time_opt:.4f} s")
    if CODECARBON_AVAILABLE: print(f"Emisiones de CO2:               {emissions_kg_opt * 1000:.6f} g\n")

    print("="*60)
    print(" RESUMEN COMPARATIVO (NeuralProphet - Air Passengers)")
    print("="*60)
    mejora_mape = mape_base - mape_opt
    aumento_tiempo = time_opt / time_base if time_base > 0 else 0

    print(f"Mejora en el error porcentual (MAPE): {mejora_mape:+.2f}%")
    print(f"El modelo optimizado tardó {aumento_tiempo:.1f} veces más que el modelo base.")
