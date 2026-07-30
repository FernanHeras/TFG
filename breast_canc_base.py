import time
import os
import gc
import re
import warnings
import logging
import numpy as np
import pandas as pd

# --- SILENCIAMIENTO DE ADVERTENCIAS Y LOGS ---
warnings.filterwarnings('ignore')
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

# --- PARCHE PARA COMPATIBILIDAD NEURALPROPHET Y PANDAS 2.0+ ---
if not hasattr(pd.Series, 'view'):
    def _patched_view(self, dtype=None, *args, **kwargs):
        if dtype in [np.int64, 'int64', int]:
            return self.astype('int64')
        return pd.Series(self.to_numpy().view(dtype, *args, **kwargs), index=self.index)
    pd.Series.view = _patched_view

# --- IMPORTACIONES DE SKLEARN ---
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# --- IMPORTACIONES DE SERIES TEMPORALES ---
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.datasets import sunspots as sm_sunspots, co2 as sm_co2
    SM_AVAILABLE = True
except Exception:
    SM_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

try:
    import lightning.pytorch as pl
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data.encoders import NaNLabelEncoder
    from pytorch_forecasting.metrics import QuantileLoss
    TFT_AVAILABLE = True
except Exception:
    TFT_AVAILABLE = False

try:
    from neuralprophet import NeuralProphet
    NP_AVAILABLE = True
except Exception:
    NP_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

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
N_RUNS = 5  # 5 ejecuciones independientes por modelo
EMISSIONS_DIR = "./emissions_logs"
os.makedirs(EMISSIONS_DIR, exist_ok=True)

# --- FUNCIONES AUXILIARES Y LIMPIEZA ---
def free_mem(tag: str = ""):
    """Libera recursos de GPU/CPU entre ejecuciones"""
    import matplotlib.pyplot as plt
    try: plt.close('all')
    except Exception: pass
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

def extraer_co2_carbontracker(log_dir):
    """Extrae las emisiones en gramos desde el log de CarbonTracker"""
    log_file = os.path.join(log_dir, "carbontracker_output.txt")
    if not os.path.exists(log_file): return 0.0
    try:
        with open(log_file, "r") as f: content = f.read()
        matches = re.findall(r"([\d\.]+)\s*g", content)
        if matches: return float(matches[-1])
    except Exception: pass
    return 0.0

def calculate_ts_metrics(y_true, y_pred):
    """Calcula RMSE, MAE, MAPE y R2 para series temporales"""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(1e-8, np.abs(y_true)))) * 100
    try:
        r2 = r2_score(y_true, y_pred)
        if np.isnan(r2): r2 = 0.0
    except Exception: r2 = 0.0
    return {"rmse": float(rmse), "mae": float(mae), "mape": float(mape), "r2": float(r2)}

# --- CLASES DE PYTORCH ---
if TORCH_AVAILABLE:
    class TimeSeriesDataset(Dataset):
        def __init__(self, sequences, targets):
            self.sequences = torch.FloatTensor(sequences)
            self.targets = torch.FloatTensor(targets)
        def __len__(self): return len(self.sequences)
        def __getitem__(self, idx): return self.sequences[idx], self.targets[idx]

    class LSTMModel(nn.Module):
        def __init__(self, input_size=1, hidden_size=50, num_layers=2, output_size=1):
            super(LSTMModel, self).__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)
        def forward(self, x):
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
            out, _ = self.lstm(x, (h0, c0))
            return self.fc(out[:, -1, :])

    class TransformerModel(nn.Module):
        def __init__(self, input_size=1, d_model=64, nhead=4, num_layers=2, output_size=1):
            super(TransformerModel, self).__init__()
            self.embedding = nn.Linear(input_size, d_model)
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.fc = nn.Linear(d_model, output_size)
        def forward(self, x):
            x = self.embedding(x)
            x = self.transformer(x)
            return self.fc(x[:, -1, :])

def create_sequences(data, seq_length=30):
    values = data['y_scaled'].values
    sequences, targets = [], []
    for i in range(len(values) - seq_length):
        sequences.append(values[i:i + seq_length])
        targets.append(values[i + seq_length])
    return np.array(sequences).reshape(-1, seq_length, 1), np.array(targets)

# =====================================================================
# 1. EVALUACIÓN DE MODELOS BASE DE CLASIFICACIÓN TABULAR
# =====================================================================
def obtener_modelos_clasificacion_base():
    """Configuración estándar de modelos base del TFG"""
    return {
        "DT": DecisionTreeClassifier(max_depth=5, criterion='entropy', min_samples_split=10, random_state=42),
        "RF": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42),
        "SVM": SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(200,), solver='adam', max_iter=300, random_state=42, early_stopping=True, validation_fraction=0.1)
    }

def evaluar_clasificacion_base(X, y, dataset_name):
    print("\n" + "="*80)
    print(f" EVALUANDO MODELOS BASE DE CLASIFICACIÓN: {dataset_name}")
    print("="*80)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    dict_modelos = obtener_modelos_clasificacion_base()
    
    for nombre_modelo, modelo_base in dict_modelos.items():
        id_exp = f"{dataset_name}_BASE_{nombre_modelo}"
        print("\n" + "-"*80)
        print(f" MODELO BASE: {nombre_modelo} - Dataset: {dataset_name} (Ejecutando {N_RUNS} runs)")
        print("-" * 80)
        
        historico = {
            "train_acc": [], "test_acc": [], "time": [], "energy_kwh": [],
            "co2_cc": [], "co2_ct": [], "co2_it": []
        }
        
        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)
            modelo = clone(modelo_base)
            
            # Arrancar Trackers
            tracker_cc = None
            if CC_AVAILABLE:
                try:
                    tracker_cc = EmissionsTracker(project_name=id_exp, output_dir=run_dir, log_level='error')
                    tracker_cc.start()
                except Exception: tracker_cc = None

            tracker_ct = None
            if CT_AVAILABLE:
                try:
                    tracker_ct = CarbonTracker(epochs=1, log_dir=run_dir, verbose=False)
                    tracker_ct.start()
                    tracker_ct.epoch_start()
                except Exception: tracker_ct = None

            tracker_it = None
            if IT_AVAILABLE:
                try:
                    tracker_it = ImpactTracker(run_dir)
                    tracker_it.start()
                except Exception: tracker_it = None

            # Entrenamiento
            start_time = time.perf_counter()
            modelo.fit(X_train_s, y_train)
            end_time = time.perf_counter()
            tiempo_ejecucion = end_time - start_time
            
            # Detener Trackers
            cc_raw, energy_kwh = 0.0, 0.0
            if tracker_cc:
                try:
                    cc_raw = tracker_cc.stop()
                    energy_kwh = getattr(tracker_cc, 'final_energy_consumed', 0.0)
                except Exception: pass

            if tracker_ct:
                try:
                    tracker_ct.epoch_end()
                    tracker_ct.stop()
                except Exception: pass

            if tracker_it:
                try: tracker_it.stop()
                except Exception: pass

            g_codecarbon = (cc_raw * 1000.0) if cc_raw else 0.0
            g_carbontracker = extraer_co2_carbontracker(run_dir)
            g_impacttracker = 0.0
            if IT_AVAILABLE:
                try: g_impacttracker = DataInterface([run_dir]).get_total_carbon_wasted()
                except Exception: pass

            train_acc = accuracy_score(y_train, modelo.predict(X_train_s))
            test_acc = accuracy_score(y_test, modelo.predict(X_test_s))
            
            historico["train_acc"].append(train_acc)
            historico["test_acc"].append(test_acc)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_kwh"].append(energy_kwh if energy_kwh else 0.0)
            historico["co2_cc"].append(g_codecarbon)
            historico["co2_ct"].append(g_carbontracker)
            historico["co2_it"].append(g_impacttracker)
            
            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo: {tiempo_ejecucion:.4f}s | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")
            print(f"             Energía: {energy_kwh:.6f} kWh | CO2 -> CodeCarbon: {g_codecarbon:.6f}g | CarbonTracker: {g_carbontracker:.6f}g | ImpactTracker: {g_impacttracker:.6f}g")
            
            free_mem(nombre_modelo)

        print(f"\n>>>> PROMEDIOS FINALES MODELO BASE: {nombre_modelo} ({dataset_name}) <<<<")
        print(f"  • Precisión Entrenamiento: {np.mean(historico['train_acc']):.4f}")
        print(f"  • Precisión Test:          {np.mean(historico['test_acc']):.4f} +/- {np.std(historico['test_acc']):.4f}")
        print(f"  • Tiempo Ejecución Medio:  {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida Media: {np.mean(historico['energy_kwh']):.6f} kWh")
        print(f"  • CO2 CodeCarbon Medio:    {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio: {np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio: {np.mean(historico['co2_it']):.6f} g")

# =====================================================================
# 2. EVALUACIÓN DE MODELOS BASE DE SERIES TEMPORALES
# =====================================================================
def evaluar_series_temporales_base(df_raw, dataset_name="Custom_Dataset", seq_length=30, freq="D", seasonal_period=7):
    print("\n" + "="*80)
    print(f" EVALUANDO MODELOS BASE DE SERIES TEMPORALES: {dataset_name}")
    print("="*80)

    df = df_raw.copy()
    df["ds"] = pd.to_datetime(df["ds"]).dt.tz_localize(None)
    df = df.dropna().sort_values("ds").reset_index(drop=True)

    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_data = df.iloc[split_idx:].copy().reset_index(drop=True)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data['y_scaled'] = scaler.fit_transform(train_data[['y']])
    test_data['y_scaled'] = scaler.transform(test_data[['y']])

    X_train, y_train_seq = create_sequences(train_data, seq_length)
    X_test, y_test_seq = create_sequences(test_data, seq_length)
    y_test_orig = scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    modelos_lista = ["ARIMA/SARIMA", "LSTM", "Transformer", "TFT", "NeuralProphet", "Prophet"]

    for nombre_modelo in modelos_lista:
        id_exp = f"{dataset_name}_BASE_{nombre_modelo.replace('/', '_')}"
        print("\n" + "-"*80)
        print(f" MODELO BASE: {nombre_modelo} - Dataset: {dataset_name} (Ejecutando {N_RUNS} runs)")
        print("-" * 80)

        historico = {
            "rmse": [], "mae": [], "mape": [], "r2": [],
            "time": [], "energy_kwh": [], "co2_cc": [], "co2_ct": [], "co2_it": []
        }

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            tracker_cc = None
            if CC_AVAILABLE:
                try:
                    tracker_cc = EmissionsTracker(project_name=id_exp, output_dir=run_dir, log_level='error')
                    tracker_cc.start()
                except Exception: tracker_cc = None

            tracker_ct = None
            if CT_AVAILABLE:
                try:
                    tracker_ct = CarbonTracker(epochs=1, log_dir=run_dir, verbose=False)
                    tracker_ct.start()
                    tracker_ct.epoch_start()
                except Exception: tracker_ct = None

            tracker_it = None
            if IT_AVAILABLE:
                try:
                    tracker_it = ImpactTracker(run_dir)
                    tracker_it.start()
                except Exception: tracker_it = None

            start_time = time.perf_counter()

            if nombre_modelo == "ARIMA/SARIMA":
                if seasonal_period > 1:
                    model = SARIMAX(train_data['y'].values, order=(1, 1, 1), seasonal_order=(1, 1, 1, seasonal_period), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                else:
                    model = ARIMA(train_data['y'].values, order=(1, 1, 1)).fit()
                preds = model.forecast(steps=len(test_data))
                y_true = test_data['y'].values

            elif nombre_modelo == "LSTM" and TORCH_AVAILABLE:
                train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=32, shuffle=True)
                model = LSTMModel(input_size=1, hidden_size=50, num_layers=2, output_size=1)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                criterion = nn.MSELoss()
                model.train()
                for _ in range(50):
                    for seqs, targets in train_loader:
                        optimizer.zero_grad()
                        loss = criterion(model(seqs).squeeze(), targets)
                        loss.backward()
                        optimizer.step()
                model.eval()
                with torch.no_grad():
                    preds = scaler.inverse_transform(model(torch.FloatTensor(X_test)).numpy()).flatten()
                y_true = y_test_orig

            elif nombre_modelo == "Transformer" and TORCH_AVAILABLE:
                train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=32, shuffle=True)
                model = TransformerModel(input_size=1, d_model=64, nhead=4, num_layers=2, output_size=1)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
                criterion = nn.MSELoss()
                model.train()
                for _ in range(50):
                    for seqs, targets in train_loader:
                        optimizer.zero_grad()
                        loss = criterion(model(seqs).squeeze(), targets)
                        loss.backward()
                        optimizer.step()
                model.eval()
                with torch.no_grad():
                    preds = scaler.inverse_transform(model(torch.FloatTensor(X_test)).numpy()).flatten()
                y_true = y_test_orig

            elif nombre_modelo == "TFT" and TFT_AVAILABLE:
                df_train_tft = train_data[['ds', 'y']].copy()
                df_test_tft = test_data[['ds', 'y']].copy()
                df_train_tft['time_idx'] = np.arange(len(df_train_tft))
                df_test_tft['time_idx'] = np.arange(len(df_train_tft), len(df_train_tft) + len(df_test_tft))
                df_train_tft['group'] = 'A'; df_test_tft['group'] = 'A'

                training = TimeSeriesDataSet(
                    df_train_tft, time_idx="time_idx", target="y", group_ids=["group"],
                    min_encoder_length=seq_length // 2, max_encoder_length=seq_length,
                    min_prediction_length=1, max_prediction_length=1,
                    time_varying_unknown_reals=["y"], categorical_encoders={"group": NaNLabelEncoder(add_nan=True)},
                    add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True
                )
                train_loader_tft = training.to_dataloader(train=True, batch_size=16, num_workers=0)
                tft = TemporalFusionTransformer.from_dataset(
                    training, learning_rate=0.01, hidden_size=8, attention_head_size=1,
                    dropout=0.1, hidden_continuous_size=4, loss=QuantileLoss(), optimizer="adamw"
                )
                trainer = pl.Trainer(max_epochs=30, accelerator='cpu', enable_progress_bar=False, logger=False, enable_checkpointing=False, enable_model_summary=False)
                trainer.fit(tft, train_dataloaders=train_loader_tft)

                hist_len = training.max_encoder_length
                df_hist = df_train_tft.tail(hist_len).copy()
                df_combined = pd.concat([df_hist, df_test_tft], ignore_index=True)
                df_combined["time_idx"] = df_hist["time_idx"].iloc[0] + np.arange(len(df_combined))
                df_combined["group"] = "A"

                infer_ds = TimeSeriesDataSet.from_dataset(training, df_combined, predict=False, stop_randomization=True)
                infer_loader = infer_ds.to_dataloader(train=False, batch_size=64, num_workers=0)
                preds = tft.predict(infer_loader).detach().cpu().numpy().reshape(-1)[-len(df_test_tft):]
                y_true = df_test_tft['y'].values

            elif nombre_modelo == "NeuralProphet" and NP_AVAILABLE:
                model = NeuralProphet(epochs=50, batch_size=32, learning_rate=0.01, daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
                model.fit(train_data[['ds', 'y']], freq=freq, minimal=True)
                future = model.make_future_dataframe(train_data[['ds', 'y']], periods=len(test_data))
                preds = model.predict(future)['yhat1'].values
                y_true = test_data['y'].values

            elif nombre_modelo == "Prophet" and PROPHET_AVAILABLE:
                model = Prophet(daily_seasonality=True, seasonality_mode="multiplicative", changepoint_prior_scale=0.2)
                model.fit(train_data[['ds', 'y']])
                future = model.make_future_dataframe(periods=len(test_data), include_history=False)
                preds = model.predict(future)['yhat'].values
                y_true = test_data['y'].values
            else:
                continue

            end_time = time.perf_counter()
            tiempo_ejecucion = end_time - start_time

            cc_raw, energy_kwh = 0.0, 0.0
            if tracker_cc:
                try:
                    cc_raw = tracker_cc.stop()
                    energy_kwh = getattr(tracker_cc, 'final_energy_consumed', 0.0)
                except Exception: pass

            if tracker_ct:
                try:
                    tracker_ct.epoch_end()
                    tracker_ct.stop()
                except Exception: pass

            if tracker_it:
                try: tracker_it.stop()
                except Exception: pass

            g_codecarbon = (cc_raw * 1000.0) if cc_raw else 0.0
            g_carbontracker = extraer_co2_carbontracker(run_dir)
            g_impacttracker = 0.0
            if IT_AVAILABLE:
                try: g_impacttracker = DataInterface([run_dir]).get_total_carbon_wasted()
                except Exception: pass

            metrics_res = calculate_ts_metrics(y_true, preds)

            historico["rmse"].append(metrics_res["rmse"])
            historico["mae"].append(metrics_res["mae"])
            historico["mape"].append(metrics_res["mape"])
            historico["r2"].append(metrics_res["r2"])
            historico["time"].append(tiempo_ejecucion)
            historico["energy_kwh"].append(energy_kwh if energy_kwh else 0.0)
            historico["co2_cc"].append(g_codecarbon)
            historico["co2_ct"].append(g_carbontracker)
            historico["co2_it"].append(g_impacttracker)

            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo: {tiempo_ejecucion:.4f}s | RMSE: {metrics_res['rmse']:.4f} | MAE: {metrics_res['mae']:.4f} | MAPE: {metrics_res['mape']:.2f}% | R2: {metrics_res['r2']:.4f}")
            print(f"             Energía: {energy_kwh:.6f} kWh | CO2 -> CodeCarbon: {g_codecarbon:.6f}g | CarbonTracker: {g_carbontracker:.6f}g | ImpactTracker: {g_impacttracker:.6f}g")

            free_mem(nombre_modelo)

        print(f"\n>>>> PROMEDIOS FINALES MODELO BASE (N={N_RUNS} RUNS): {nombre_modelo} ({dataset_name}) <<<<")
        print(f"  • RMSE Medio:             {np.mean(historico['rmse']):.4f} +/- {np.std(historico['rmse']):.4f}")
        print(f"  • MAE Medio:              {np.mean(historico['mae']):.4f} +/- {np.std(historico['mae']):.4f}")
        print(f"  • MAPE Medio (%):         {np.mean(historico['mape']):.2f}% +/- {np.std(historico['mape']):.2f}%")
        print(f"  • R2 Medio:               {np.mean(historico['r2']):.4f} +/- {np.std(historico['r2']):.4f}")
        print(f"  • Tiempo Ejecución Medio: {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida Media:{np.mean(historico['energy_kwh']):.6f} kWh")
        print(f"  • CO2 CodeCarbon Medio:   {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio:{np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio:{np.mean(historico['co2_it']):.6f} g")

# =====================================================================
# 3. BLOQUE DE EJECUCIÓN PRINCIPAL
# =====================================================================
if __name__ == "__main__":
    print("====================================================================")
    print(" INICIANDO SUITE GLOBAL DE EVALUACIÓN DE MODELOS BASE (GREEN AI) ")
    print("====================================================================")

    # A) CLASIFICACIÓN TABULAR: Breast Cancer Wisconsin
    bc_data = load_breast_cancer()
    evaluar_clasificacion_base(bc_data.data, bc_data.target, "BreastCancer")

    # B) CLASIFICACIÓN TABULAR: Digits
    digits_data = load_digits()
    evaluar_clasificacion_base(digits_data.data, digits_data.target, "Digits")

    # C) SERIES TEMPORALES: Synthetic
    np.random.seed(42)
    n = 500
    dates = pd.date_range('2020-01-01', periods=n, freq='D')
    y_synth = 0.5 * np.arange(n) + 10 * np.sin(2 * np.pi * np.arange(n) / 50) + np.random.normal(0, 2, n) + 50
    df_synth = pd.DataFrame({'ds': dates, 'y': y_synth})
    evaluar_series_temporales_base(df_synth, dataset_name="Synthetic", seq_length=30, freq="D", seasonal_period=7)

    # D) SERIES TEMPORALES: Sunspots (si está disponible)
    if SM_AVAILABLE:
        d_sun = sm_sunspots.load_pandas().data.copy()
        dates_sun = pd.to_datetime(d_sun['YEAR'].astype(int), format='%Y')
        df_sun = pd.DataFrame({'ds': dates_sun, 'y': pd.to_numeric(d_sun['SUNACTIVITY'], errors='coerce')}).dropna()
        evaluar_series_temporales_base(df_sun, dataset_name="Sunspots", seq_length=11, freq="YS", seasonal_period=11)
