import time
import numpy as np
import pandas as pd
import os
import gc
import re
import warnings
import logging
import optuna

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)

# --- PARCHE DEFINITIVO PARA COMPATIBILIDAD NEURALPROPHET Y PANDAS 2.0+ ---
if not hasattr(pd.Series, 'view'):
    def _patched_view(self, dtype=None, *args, **kwargs):
        if dtype in [np.int64, 'int64', int]:
            return self.astype('int64')
        return pd.Series(self.to_numpy().view(dtype, *args, **kwargs), index=self.index)
    pd.Series.view = _patched_view
# -------------------------------------------------------------------------

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import NaNLabelEncoder
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA
from neuralprophet import NeuralProphet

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
N_RUNS = 5      # 5 ejecuciones independientes por cada modelo
N_TRIALS = 10   # Número de pruebas por estudio de Optuna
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

def load_synthetic_data():
    """Genera el conjunto de datos sintético diario (tendencia + estacionalidad + ruido)"""
    np.random.seed(42)
    n_points = 500
    time_idx = np.arange(n_points)
    trend = 0.5 * time_idx
    seasonal = 10 * np.sin(2 * np.pi * time_idx / 50)
    noise = np.random.normal(0, 2, n_points)
    y = trend + seasonal + noise + 50
    dates = pd.date_range(start='2020-01-01', periods=n_points, freq='D')
    return pd.DataFrame({'ds': dates, 'y': y})

def calculate_metrics(y_true, y_pred):
    """Calcula todas las métricas de evaluación requeridas"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(1e-8, np.abs(y_true)))) * 100
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, mape, r2

# --- CLASES DE PYTORCH ---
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

# --- OBJETIVOS DE OPTUNA ---
def objective_arima(trial, train_y, val_y):
    p = trial.suggest_int('p', 0, 3)
    d = trial.suggest_int('d', 0, 2)
    q = trial.suggest_int('q', 0, 3)
    try:
        model = ARIMA(train_y, order=(p, d, q)).fit()
        preds = model.forecast(steps=len(val_y))
        return mean_squared_error(val_y, preds)
    except Exception:
        return float('inf')

def objective_lstm(trial, X_tr, y_tr, X_val, y_val, scaler):
    hidden_size = trial.suggest_int('hidden_size', 16, 128, step=16)
    num_layers = trial.suggest_int('num_layers', 1, 3)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    
    loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    model = LSTMModel(input_size=1, hidden_size=hidden_size, num_layers=num_layers, output_size=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for _ in range(30):
        for seqs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(seqs).squeeze(), targets)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        preds = scaler.inverse_transform(model(torch.FloatTensor(X_val)).numpy()).flatten()
    y_val_orig = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
    return mean_squared_error(y_val_orig, preds)

def objective_transformer(trial, X_tr, y_tr, X_val, y_val, scaler):
    d_model = trial.suggest_categorical('d_model', [32, 64, 128])
    nhead = trial.suggest_categorical('nhead', [2, 4])
    num_layers = trial.suggest_int('num_layers', 1, 3)
    lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
    
    loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=32, shuffle=True)
    model = TransformerModel(input_size=1, d_model=d_model, nhead=nhead, num_layers=num_layers, output_size=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    model.train()
    for _ in range(30):
        for seqs, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(seqs).squeeze(), targets)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        preds = scaler.inverse_transform(model(torch.FloatTensor(X_val)).numpy()).flatten()
    y_val_orig = scaler.inverse_transform(y_val.reshape(-1, 1)).flatten()
    return mean_squared_error(y_val_orig, preds)

def objective_tft(trial, df_tr, df_val):
    hidden_size = trial.suggest_int('hidden_size', 4, 32, step=4)
    attention_head_size = trial.suggest_int('attention_head_size', 1, 4)
    dropout = trial.suggest_float('dropout', 0.1, 0.3)
    lr = trial.suggest_float('lr', 1e-3, 1e-1, log=True)
    
    try:
        max_encoder_length = 30
        training = TimeSeriesDataSet(
            df_tr,
            time_idx="time_idx",
            target="y",
            group_ids=["group"],
            min_encoder_length=max_encoder_length // 2,
            max_encoder_length=max_encoder_length,
            min_prediction_length=1,
            max_prediction_length=1,
            time_varying_unknown_reals=["y"],
            categorical_encoders={"group": NaNLabelEncoder(add_nan=True)},
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
        )
        loader = training.to_dataloader(train=True, batch_size=16, num_workers=0)
        
        tft = TemporalFusionTransformer.from_dataset(
            training,
            learning_rate=lr,
            hidden_size=hidden_size,
            attention_head_size=attention_head_size,
            dropout=dropout,
            hidden_continuous_size=max(2, hidden_size // 2),
            loss=QuantileLoss(),
            optimizer="adamw"
        )
        trainer = pl.Trainer(max_epochs=15, accelerator='cpu', enable_progress_bar=False, logger=False, enable_checkpointing=False, enable_model_summary=False)
        trainer.fit(tft, train_dataloaders=loader)
        
        hist_len = training.max_encoder_length
        df_hist = df_tr.tail(hist_len).copy()
        df_combined = pd.concat([df_hist, df_val], ignore_index=True)
        df_combined["time_idx"] = df_hist["time_idx"].iloc[0] + np.arange(len(df_combined))
        df_combined["group"] = "A"

        infer_ds = TimeSeriesDataSet.from_dataset(training, df_combined, predict=False, stop_randomization=True)
        infer_loader = infer_ds.to_dataloader(train=False, batch_size=64, num_workers=0)
        preds = tft.predict(infer_loader).detach().cpu().numpy().reshape(-1)[-len(df_val):]
        return mean_squared_error(df_val['y'].values, preds)
    except Exception:
        return float('inf')

def objective_neuralprophet(trial, train_df, val_df):
    epochs = trial.suggest_int('epochs', 20, 80, step=20)
    lr = trial.suggest_float('lr', 1e-3, 1e-1, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32])
    
    try:
        model = NeuralProphet(epochs=epochs, batch_size=batch_size, learning_rate=lr, daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
        model.fit(train_df[['ds', 'y']], freq='D', minimal=True)
        future = model.make_future_dataframe(train_df[['ds', 'y']], periods=len(val_df))
        preds = model.predict(future)['yhat1'].values
        return mean_squared_error(val_df['y'].values, preds)
    except Exception:
        return float('inf')

# --- MOTOR DE OPTIMIZACIÓN Y EXPERIMENTACIÓN ---
def ejecutar_optimizacion_synthetic():
    print("\n" + "="*80)
    print(" OPTIMIZACIÓN DE HIPERPARÁMETROS CON OPTUNA (DATASET SYNTHETIC)")
    print("="*80)

    df = load_synthetic_data()
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_data = df.iloc[split_idx:].copy().reset_index(drop=True)

    # Partición interna para validación en Optuna (80% sub-train, 20% sub-val)
    val_split_idx = int(len(train_data) * 0.8)
    sub_train = train_data.iloc[:val_split_idx].copy().reset_index(drop=True)
    sub_val = train_data.iloc[val_split_idx:].copy().reset_index(drop=True)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data['y_scaled'] = scaler.fit_transform(train_data[['y']])
    test_data['y_scaled'] = scaler.transform(test_data[['y']])
    
    sub_train['y_scaled'] = scaler.transform(sub_train[['y']])
    sub_val['y_scaled'] = scaler.transform(sub_val[['y']])

    seq_length = 30
    X_train, y_train_seq = create_sequences(train_data, seq_length)
    X_test, y_test_seq = create_sequences(test_data, seq_length)
    y_test_orig = scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    X_sub_tr, y_sub_tr = create_sequences(sub_train, seq_length)
    X_sub_val, y_sub_val = create_sequences(sub_val, seq_length)

    modelos_lista = ["ARIMA", "LSTM", "Transformer", "TFT", "NeuralProphet"]

    for nombre_modelo in modelos_lista:
        id_exp = f"Synthetic_OPTUNA_{nombre_modelo}"
        print("\n" + "-"*80)
        print(f" OPTIMIZANDO {nombre_modelo} CON OPTUNA ({N_TRIALS} TRIALS POR RUN) - DATASET SYNTHETIC")
        print("-" * 80)

        historico = {
            "rmse": [], "mae": [], "mape": [], "r2": [],
            "time": [], "energy_kwh": [], "co2_cc": [], "co2_ct": [], "co2_it": [], "best_params": []
        }

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            # 1. Arrancar Trackers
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

            # 2. Búsqueda con Optuna
            start_time = time.perf_counter()
            study = optuna.create_study(direction='minimize')

            if nombre_modelo == "ARIMA":
                study.optimize(lambda trial: objective_arima(trial, sub_train['y'].values, sub_val['y'].values), n_trials=N_TRIALS)
            elif nombre_modelo == "LSTM":
                study.optimize(lambda trial: objective_lstm(trial, X_sub_tr, y_sub_tr, X_sub_val, y_sub_val, scaler), n_trials=N_TRIALS)
            elif nombre_modelo == "Transformer":
                study.optimize(lambda trial: objective_transformer(trial, X_sub_tr, y_sub_tr, X_sub_val, y_sub_val, scaler), n_trials=N_TRIALS)
            elif nombre_modelo == "TFT":
                df_sub_tr = sub_train[['ds', 'y']].copy()
                df_sub_val = sub_val[['ds', 'y']].copy()
                df_sub_tr['time_idx'] = np.arange(len(df_sub_tr))
                df_sub_val['time_idx'] = np.arange(len(df_sub_tr), len(df_sub_tr) + len(df_sub_val))
                df_sub_tr['group'] = 'A'; df_sub_val['group'] = 'A'
                study.optimize(lambda trial: objective_tft(trial, df_sub_tr, df_sub_val), n_trials=N_TRIALS)
            elif nombre_modelo == "NeuralProphet":
                study.optimize(lambda trial: objective_neuralprophet(trial, sub_train, sub_val), n_trials=N_TRIALS)

            end_time = time.perf_counter()
            tiempo_ejecucion = end_time - start_time

            # 3. Detener Trackers
            cc_raw = 0.0
            energy_kwh = 0.0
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

            # 4. Extraer Métricas de CO2 (g)
            g_codecarbon = (cc_raw * 1000.0) if cc_raw else 0.0
            g_carbontracker = extraer_co2_carbontracker(run_dir)
            g_impacttracker = 0.0
            if IT_AVAILABLE:
                try: g_impacttracker = DataInterface([run_dir]).get_total_carbon_wasted()
                except Exception: pass

            # 5. Re-entrenar y evaluar el modelo óptimo sobre el conjunto completo de test
            best_params = study.best_params
            
            if nombre_modelo == "ARIMA":
                p, d, q = best_params.get('p', 1), best_params.get('d', 1), best_params.get('q', 1)
                best_model = ARIMA(train_data['y'].values, order=(p, d, q)).fit()
                preds = best_model.forecast(steps=len(test_data))
                y_true = test_data['y'].values

            elif nombre_modelo == "LSTM":
                hidden_size = best_params.get('hidden_size', 50)
                num_layers = best_params.get('num_layers', 2)
                lr = best_params.get('lr', 0.001)
                
                train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=32, shuffle=True)
                best_model = LSTMModel(input_size=1, hidden_size=hidden_size, num_layers=num_layers, output_size=1)
                optimizer = torch.optim.Adam(best_model.parameters(), lr=lr)
                criterion = nn.MSELoss()
                
                best_model.train()
                for _ in range(50):
                    for seqs, targets in train_loader:
                        optimizer.zero_grad()
                        loss = criterion(best_model(seqs).squeeze(), targets)
                        loss.backward()
                        optimizer.step()
                best_model.eval()
                with torch.no_grad():
                    preds = scaler.inverse_transform(best_model(torch.FloatTensor(X_test)).numpy()).flatten()
                y_true = y_test_orig

            elif nombre_modelo == "Transformer":
                d_model = best_params.get('d_model', 64)
                nhead = best_params.get('nhead', 4)
                num_layers = best_params.get('num_layers', 2)
                lr = best_params.get('lr', 0.001)
                
                train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=32, shuffle=True)
                best_model = TransformerModel(input_size=1, d_model=d_model, nhead=nhead, num_layers=num_layers, output_size=1)
                optimizer = torch.optim.Adam(best_model.parameters(), lr=lr)
                criterion = nn.MSELoss()
                
                best_model.train()
                for _ in range(50):
                    for seqs, targets in train_loader:
                        optimizer.zero_grad()
                        loss = criterion(best_model(seqs).squeeze(), targets)
                        loss.backward()
                        optimizer.step()
                best_model.eval()
                with torch.no_grad():
                    preds = scaler.inverse_transform(best_model(torch.FloatTensor(X_test)).numpy()).flatten()
                y_true = y_test_orig

            elif nombre_modelo == "TFT":
                df_train_tft = train_data[['ds', 'y']].copy()
                df_test_tft = test_data[['ds', 'y']].copy()
                df_train_tft['time_idx'] = np.arange(len(df_train_tft))
                df_test_tft['time_idx'] = np.arange(len(df_train_tft), len(df_train_tft) + len(df_test_tft))
                df_train_tft['group'] = 'A'; df_test_tft['group'] = 'A'

                max_encoder_length = 30
                training = TimeSeriesDataSet(
                    df_train_tft,
                    time_idx="time_idx",
                    target="y",
                    group_ids=["group"],
                    min_encoder_length=max_encoder_length // 2,
                    max_encoder_length=max_encoder_length,
                    min_prediction_length=1,
                    max_prediction_length=1,
                    time_varying_unknown_reals=["y"],
                    categorical_encoders={"group": NaNLabelEncoder(add_nan=True)},
                    add_relative_time_idx=True,
                    add_target_scales=True,
                    add_encoder_length=True,
                )
                train_loader_tft = training.to_dataloader(train=True, batch_size=16, num_workers=0)

                tft = TemporalFusionTransformer.from_dataset(
                    training,
                    learning_rate=best_params.get('lr', 0.01),
                    hidden_size=best_params.get('hidden_size', 8),
                    attention_head_size=best_params.get('attention_head_size', 1),
                    dropout=best_params.get('dropout', 0.1),
                    hidden_continuous_size=max(2, best_params.get('hidden_size', 8) // 2),
                    loss=QuantileLoss(),
                    optimizer="adamw"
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

            elif nombre_modelo == "NeuralProphet":
                epochs = best_params.get('epochs', 50)
                lr = best_params.get('lr', 0.01)
                batch_size = best_params.get('batch_size', 32)
                
                best_model = NeuralProphet(epochs=epochs, batch_size=batch_size, learning_rate=lr, daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
                best_model.fit(train_data[['ds', 'y']], freq='D', minimal=True)
                future = best_model.make_future_dataframe(train_data[['ds', 'y']], periods=len(test_data))
                preds = best_model.predict(future)['yhat1'].values
                y_true = test_data['y'].values

            rmse, mae, mape, r2 = calculate_metrics(y_true, preds)

            historico["rmse"].append(rmse)
            historico["mae"].append(mae)
            historico["mape"].append(mape)
            historico["r2"].append(r2)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_kwh"].append(energy_kwh if energy_kwh else 0.0)
            historico["co2_cc"].append(g_codecarbon)
            historico["co2_ct"].append(g_carbontracker)
            historico["co2_it"].append(g_impacttracker)
            historico["best_params"].append(best_params)

            # Traza por cada ejecución N
            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo Búsqueda: {tiempo_ejecucion:.4f}s | RMSE: {rmse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.2f}% | R2: {r2:.4f}")
            print(f"             Energía: {energy_kwh:.6f} kWh | CO2 -> CodeCarbon: {g_codecarbon:.6f}g | CarbonTracker: {g_carbontracker:.6f}g | ImpactTracker: {g_impacttracker:.6f}g")
            print(f"             Mejores Parámetros: {best_params}")

            gc.collect()

        # --- RESUMEN PROMEDIO DEL MODELO OPTIMIZADO ---
        print(f"\n>>>> PROMEDIOS FINALES OPTUNA (N={N_RUNS} RUNS): {nombre_modelo} (Dataset Synthetic) <<<<")
        print(f"  • Mejores Hiperparámetros (Última Run): {historico['best_params'][-1]}")
        print(f"  • RMSE Medio:             {np.mean(historico['rmse']):.4f} +/- {np.std(historico['rmse']):.4f}")
        print(f"  • MAE Medio:              {np.mean(historico['mae']):.4f} +/- {np.std(historico['mae']):.4f}")
        print(f"  • MAPE Medio (%):         {np.mean(historico['mape']):.2f}% +/- {np.std(historico['mape']):.2f}%")
        print(f"  • R2 Medio:               {np.mean(historico['r2']):.4f} +/- {np.std(historico['r2']):.4f}")
        print(f"  • Tiempo Búsqueda Medio:  {np.mean(historico['time']):.4f} s")
        print(f"  • Energía Consumida Media:{np.mean(historico['energy_kwh']):.6f} kWh")
        print(f"  • CO2 CodeCarbon Medio:   {np.mean(historico['co2_cc']):.6f} g")
        print(f"  • CO2 CarbonTracker Medio:{np.mean(historico['co2_ct']):.6f} g")
        print(f"  • CO2 ImpactTracker Medio:{np.mean(historico['co2_it']):.6f} g")

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    ejecutar_optimizacion_synthetic()
