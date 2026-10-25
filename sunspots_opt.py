import time
import numpy as np
import pandas as pd
import os
import gc
import warnings
import logging
import optuna

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.ERROR)
logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
logging.getLogger("apscheduler").setLevel(logging.CRITICAL)  # ruido de Eco2AI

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
from statsmodels.datasets import sunspots as sm_sunspots
try:
    from neuralprophet import NeuralProphet
    NP_AVAILABLE = True
except Exception as e:
    NP_AVAILABLE = False
    print(f"[AVISO] NeuralProphet no disponible (se omitirá ese modelo): {type(e).__name__}: {e}")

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

# --- SILENCIAR AVISOS TRAS LAS IMPORTACIONES ---
# Algunas librerías (p. ej. NeuralProphet) reconfiguran los avisos al importarse, así que se
# vuelven a silenciar aquí, ya con todo importado.
warnings.filterwarnings('ignore')
logging.captureWarnings(False)                            # que los avisos no pasen a los logs
logging.getLogger("py.warnings").setLevel(logging.CRITICAL)
logging.getLogger("NP").setLevel(logging.ERROR)           # logs internos de NeuralProphet
logging.getLogger("codecarbon").setLevel(logging.ERROR)   # incluye "Multiple instances of codecarbon..."

# --- CONFIGURACIÓN GENERAL ---
N_RUNS = 5      # 5 ejecuciones independientes por cada modelo
N_TRIALS = 10   # Número de pruebas por estudio de Optuna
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


# --- FUNCIONES AUXILIARES ---
def load_sunspots_data():
    """Carga datos reales de Sunspots desde statsmodels"""
    d = sm_sunspots.load_pandas().data.copy()
    dates = pd.to_datetime(d['YEAR'].astype(int), format='%Y')
    df = pd.DataFrame({'ds': dates, 'y': pd.to_numeric(d['SUNACTIVITY'], errors='coerce')})
    return df.dropna().sort_values('ds').reset_index(drop=True)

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

def create_sequences(data, seq_length=11):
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

    loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=16, shuffle=True)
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

    loader = DataLoader(TimeSeriesDataset(X_tr, y_tr), batch_size=16, shuffle=True)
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
        max_encoder_length = 11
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
        model.fit(train_df[['ds', 'y']], freq='YS', minimal=True)
        future = model.make_future_dataframe(train_df[['ds', 'y']], periods=len(val_df))
        preds = model.predict(future)['yhat1'].values
        return mean_squared_error(val_df['y'].values, preds)
    except Exception:
        return float('inf')

# --- MOTOR DE OPTIMIZACIÓN Y EXPERIMENTACIÓN ---
def ejecutar_optimizacion_sunspots():
    print("\n" + "="*80)
    print(" OPTIMIZACIÓN DE HIPERPARÁMETROS CON OPTUNA (DATASET SUNSPOTS)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")

    df = load_sunspots_data()
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_data = df.iloc[split_idx:].copy().reset_index(drop=True)

    # Sub-split de validación interna para Optuna
    val_split_idx = int(len(train_data) * 0.8)
    sub_train = train_data.iloc[:val_split_idx].copy().reset_index(drop=True)
    sub_val = train_data.iloc[val_split_idx:].copy().reset_index(drop=True)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data['y_scaled'] = scaler.fit_transform(train_data[['y']])
    test_data['y_scaled'] = scaler.transform(test_data[['y']])

    sub_train['y_scaled'] = scaler.transform(sub_train[['y']])
    sub_val['y_scaled'] = scaler.transform(sub_val[['y']])

    seq_length = 11  # Ciclo de Schwabe
    X_train, y_train_seq = create_sequences(train_data, seq_length)
    X_test, y_test_seq = create_sequences(test_data, seq_length)
    y_test_orig = scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    X_sub_tr, y_sub_tr = create_sequences(sub_train, seq_length)
    X_sub_val, y_sub_val = create_sequences(sub_val, seq_length)

    modelos_lista = ["ARIMA", "LSTM", "Transformer", "TFT", "NeuralProphet"]
    if not NP_AVAILABLE:
        modelos_lista.remove("NeuralProphet")

    for nombre_modelo in modelos_lista:
        id_exp = f"Sunspots_OPTUNA_{nombre_modelo}"
        print("\n" + "-"*80)
        print(f" OPTIMIZANDO {nombre_modelo} CON OPTUNA ({N_TRIALS} TRIALS POR RUN) - DATASET SUNSPOTS")
        print("-" * 80)

        historico = {
            "rmse": [], "mae": [], "mape": [], "r2": [], "time": [],
            "energy_cc": [], "co2_cc": [],
            "energy_e2": [], "co2_e2": [],
            "energy_fo": [], "co2_fo": [],
            "best_params": []
        }

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            # 1. Arrancar Trackers
            trackers = iniciar_trackers(id_exp, run_dir, r)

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

            # 3. Detener Trackers y extraer energía (kWh) y CO2 (g)
            res = detener_trackers(trackers)

            # 4. Re-entrenar y evaluar el modelo óptimo sobre el conjunto completo de test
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

                train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=16, shuffle=True)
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

                train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=16, shuffle=True)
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

                max_encoder_length = 11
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
                batch_size = best_params.get('batch_size', 16)

                best_model = NeuralProphet(epochs=epochs, batch_size=batch_size, learning_rate=lr, daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
                best_model.fit(train_data[['ds', 'y']], freq='YS', minimal=True)
                future = best_model.make_future_dataframe(train_data[['ds', 'y']], periods=len(test_data))
                preds = best_model.predict(future)['yhat1'].values
                y_true = test_data['y'].values

            rmse, mae, mape, r2 = calculate_metrics(y_true, preds)

            historico["rmse"].append(rmse)
            historico["mae"].append(mae)
            historico["mape"].append(mape)
            historico["r2"].append(r2)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_cc"].append(res["kwh_cc"])
            historico["co2_cc"].append(res["g_cc"])
            historico["energy_e2"].append(res["kwh_e2"])
            historico["co2_e2"].append(res["g_e2"])
            historico["energy_fo"].append(res["kwh_fo"])
            historico["co2_fo"].append(res["g_fo"])
            historico["best_params"].append(best_params)

            # Traza por cada ejecución N
            print(f"  [RUN {r+1}/{N_RUNS}] -> Tiempo Búsqueda: {tiempo_ejecucion:.4f}s | RMSE: {rmse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.2f}% | R2: {r2:.4f}")
            print(f"             CodeCarbon: {res['g_cc']:.6f}g ({res['kwh_cc']:.6f} kWh) | "
                  f"Eco2AI: {res['g_e2']:.6f}g ({res['kwh_e2']:.6f} kWh) | "
                  f"Fórmula: {res['g_fo']:.6f}g ({res['kwh_fo']:.6f} kWh)")
            print(f"             Mejores Parámetros: {best_params}")

            gc.collect()

        # --- RESUMEN PROMEDIO DEL MODELO OPTIMIZADO ---
        print(f"\n>>>> PROMEDIOS FINALES OPTUNA (N={N_RUNS} RUNS): {nombre_modelo} (Dataset Sunspots) <<<<")
        print(f"  • Mejores Hiperparámetros (Última Run): {historico['best_params'][-1]}")
        print(f"  • RMSE Medio:             {np.mean(historico['rmse']):.4f} +/- {np.std(historico['rmse']):.4f}")
        print(f"  • MAE Medio:              {np.mean(historico['mae']):.4f} +/- {np.std(historico['mae']):.4f}")
        print(f"  • MAPE Medio (%):         {np.mean(historico['mape']):.2f}% +/- {np.std(historico['mape']):.2f}%")
        print(f"  • R2 Medio:               {np.mean(historico['r2']):.4f} +/- {np.std(historico['r2']):.4f}")
        print(f"  • Tiempo Búsqueda Medio:  {np.mean(historico['time']):.4f} s")
        print(f"  • CO2 CodeCarbon Medio:   {np.mean(historico['co2_cc']):.6f} g   | Energía: {np.mean(historico['energy_cc']):.6f} kWh")
        print(f"  • CO2 Eco2AI Medio:       {np.mean(historico['co2_e2']):.6f} g   | Energía: {np.mean(historico['energy_e2']):.6f} kWh")
        print(f"  • CO2 Fórmula Medio:      {np.mean(historico['co2_fo']):.6f} g   | Energía: {np.mean(historico['energy_fo']):.6f} kWh")

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    ejecutar_optimizacion_sunspots()
