"""
Serie sintética (tendencia + estacionalidad de 50 días + ruido) - MODELOS BASE.

Convertido el 22/11/2026 desde synthetic.ipynb, celda 0. El código de carga de datos, modelos,
entrenamiento, búsqueda de Optuna y evaluación es EXACTAMENTE el del notebook.
Solo cambia la instrumentación, para que sea igual en todo el TFG:
  - medidores.py: CodeCarbon + Eco2AI (cada 10 s) + fórmula, mismo orden de
    arranque y parada, NaN en vez de 0 si un medidor falla (el notebook usaba Eco2AI cada 1 s, que con
    CodeCarbon ralentizaba el entrenamiento cientos de veces)
  - N_RUNS y N_TRIALS comunes (15 y 10, en medidores.py)
  - calentamiento descartado antes del primer run
  - 8 decimales en pantalla y un CSV con las columnas de la hoja Resultados
  - opción TFG_MODELOS para ejecutar solo algunos modelos

Requiere en la misma carpeta: medidores.py
"""
import time
import numpy as np
import pandas as pd
import os
import gc
import warnings
import logging

warnings.filterwarnings('ignore')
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

try:
    from neuralprophet import NeuralProphet
    NP_AVAILABLE = True
except Exception as e:
    NP_AVAILABLE = False
    print(f"[AVISO] NeuralProphet no disponible (se omitirá ese modelo): {type(e).__name__}: {e}")

# --- MEDIDORES COMUNES DEL TFG (medidores.py) ---
import medidores as M
CC_AVAILABLE, E2_AVAILABLE, FO_AVAILABLE = M.CC_AVAILABLE, M.E2_AVAILABLE, M.FO_AVAILABLE

# --- SILENCIAR AVISOS TRAS LAS IMPORTACIONES ---
# Algunas librerías (p. ej. NeuralProphet) reconfiguran los avisos al importarse, así que se
# vuelven a silenciar aquí, ya con todo importado.
warnings.filterwarnings('ignore')
logging.captureWarnings(False)                            # que los avisos no pasen a los logs
logging.getLogger("py.warnings").setLevel(logging.CRITICAL)
logging.getLogger("NP").setLevel(logging.ERROR)           # logs internos de NeuralProphet
logging.getLogger("codecarbon").setLevel(logging.ERROR)   # incluye "Multiple instances of codecarbon..."

# --- CONFIGURACIÓN GENERAL ---
N_RUNS = M.N_RUNS     # común a todo el TFG (medidores.py)
EMISSIONS_DIR = os.path.join(M.RUTA_DATOS, "emissions_logs")
os.makedirs(EMISSIONS_DIR, exist_ok=True)

# --- HIPERPARÁMETROS BASE (fijos, sin optimización) ---
# Son los de tu script original del dataset sintético.
SEQ_LENGTH = 30
ARIMA_ORDER = (1, 1, 1)
LSTM_PARAMS = {"hidden_size": 50, "num_layers": 2, "lr": 0.001, "epochs": 50, "batch_size": 32}
TRANSFORMER_PARAMS = {"d_model": 64, "nhead": 4, "num_layers": 2, "lr": 0.001, "epochs": 50, "batch_size": 32}
TFT_PARAMS = {"lr": 0.01, "hidden_size": 8, "attention_head_size": 1, "dropout": 0.1,
              "hidden_continuous_size": 4, "max_epochs": 30, "batch_size": 16}
NP_PARAMS = {"epochs": 50, "batch_size": 32, "lr": 0.01}

# --- PARÁMETROS DE LA ESTIMACIÓN POR FÓRMULA ---
# potencia (W) = TDP_CPU_W * uso_medio_CPU + RAM_usada_GB * W_POR_GB_RAM
# energía (kWh) = potencia * tiempo * PUE / 1000 / 3600
TDP_CPU_W = M.TDP_CPU_W
W_POR_GB_RAM = M.W_POR_GB_RAM
PUE = M.PUE
FACTOR_CO2_G_KWH = M.FACTOR_CO2_G_KWH


# =====================================================================
# MEDIDORES: ahora vienen de medidores.py (mismo orden de arranque y parada:
# Eco2AI -> CodeCarbon -> Fórmula, y parada en orden inverso)
# =====================================================================
def iniciar_trackers(id_exp, run_dir, r):
    return M.Medidores(id_exp, run_dir, r).iniciar()


def detener_trackers(t):
    """Devuelve el mismo diccionario que antes (kwh_cc, g_cc, kwh_e2, g_e2, kwh_fo, g_fo)
    más 'tiempo'. Un medidor que falla da NaN, no 0."""
    return t.detener()


# --- FUNCIONES AUXILIARES ---
def load_synthetic_data():
    """Genera el conjunto de datos sintético con tendencia, estacionalidad y ruido"""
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


# --- MOTOR DE EXPERIMENTACIÓN ---
def ejecutar_experimento_synthetic():
    print("\n" + "="*80)
    print(" EVALUACIÓN DE MODELOS BASE EN DATASET SYNTHETIC (5 EJECUCIONES POR MODELO)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")
    M.resumen_configuracion()
    reg = M.RegistroResultados(__file__, "Sintético", "Serie temporal", "Base")

    df = load_synthetic_data()
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_data = df.iloc[split_idx:].copy().reset_index(drop=True)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data['y_scaled'] = scaler.fit_transform(train_data[['y']])
    test_data['y_scaled'] = scaler.transform(test_data[['y']])

    X_train, y_train_seq = create_sequences(train_data, SEQ_LENGTH)
    X_test, y_test_seq = create_sequences(test_data, SEQ_LENGTH)
    y_test_orig = scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    print(f"Muestras Entrenamiento: {len(train_data)} | Muestras Test: {len(test_data)}")

    modelos_lista = ["ARIMA", "LSTM", "Transformer", "TFT", "NeuralProphet"]
    if not NP_AVAILABLE:
        modelos_lista.remove("NeuralProphet")
    modelos_lista = M.filtrar_modelos(modelos_lista)

    M.calentar()   # ejecución preliminar descartada

    for nombre_modelo in modelos_lista:
        id_exp = f"Synthetic_{nombre_modelo}"
        print("\n" + "-"*80)
        print(f" MODELO ({modelos_lista.index(nombre_modelo)+1}/{len(modelos_lista)}): {nombre_modelo} - Iniciando {N_RUNS} ejecuciones...")
        print("-" * 80)

        historico = {
            "rmse": [], "mae": [], "mape": [], "r2": [], "time": [],
            "energy_cc": [], "co2_cc": [],
            "energy_e2": [], "co2_e2": [],
            "energy_fo": [], "co2_fo": [],
        }

        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            # 1. Arrancar Trackers
            trackers = iniciar_trackers(id_exp, run_dir, r)

            # 2. Entrenamiento y predicción (re-instanciación limpia en cada run)
            start_time = time.perf_counter()
            # Servidor (26/12/2026): si dura menos de medidores.MIN_VENTANA_OPT_S (30 s; 0 en el
            # portátil, donde no cambia nada) se repite dentro de la ventana y se divide.
            n_aj = 0
            while True:
                n_aj += 1

                if nombre_modelo == "ARIMA":
                    model = ARIMA(train_data['y'].values, order=ARIMA_ORDER).fit()
                    preds = model.forecast(steps=len(test_data))
                    y_true = test_data['y'].values

                elif nombre_modelo == "LSTM":
                    p = LSTM_PARAMS
                    train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=p["batch_size"], shuffle=True)
                    model = LSTMModel(input_size=1, hidden_size=p["hidden_size"], num_layers=p["num_layers"], output_size=1)
                    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
                    criterion = nn.MSELoss()
                    model.train()
                    for _ in range(p["epochs"]):
                        for seqs, targets in train_loader:
                            optimizer.zero_grad()
                            loss = criterion(model(seqs).squeeze(), targets)
                            loss.backward()
                            optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        preds = scaler.inverse_transform(model(torch.FloatTensor(X_test)).numpy()).flatten()
                    y_true = y_test_orig

                elif nombre_modelo == "Transformer":
                    p = TRANSFORMER_PARAMS
                    train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=p["batch_size"], shuffle=True)
                    model = TransformerModel(input_size=1, d_model=p["d_model"], nhead=p["nhead"], num_layers=p["num_layers"], output_size=1)
                    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
                    criterion = nn.MSELoss()
                    model.train()
                    for _ in range(p["epochs"]):
                        for seqs, targets in train_loader:
                            optimizer.zero_grad()
                            loss = criterion(model(seqs).squeeze(), targets)
                            loss.backward()
                            optimizer.step()
                    model.eval()
                    with torch.no_grad():
                        preds = scaler.inverse_transform(model(torch.FloatTensor(X_test)).numpy()).flatten()
                    y_true = y_test_orig

                elif nombre_modelo == "TFT":
                    p = TFT_PARAMS
                    df_train_tft = train_data[['ds', 'y']].copy()
                    df_test_tft = test_data[['ds', 'y']].copy()
                    df_train_tft['time_idx'] = np.arange(len(df_train_tft))
                    df_test_tft['time_idx'] = np.arange(len(df_train_tft), len(df_train_tft) + len(df_test_tft))
                    df_train_tft['group'] = 'A'; df_test_tft['group'] = 'A'

                    training = TimeSeriesDataSet(
                        df_train_tft,
                        time_idx="time_idx",
                        target="y",
                        group_ids=["group"],
                        min_encoder_length=SEQ_LENGTH // 2,
                        max_encoder_length=SEQ_LENGTH,
                        min_prediction_length=1,
                        max_prediction_length=1,
                        time_varying_unknown_reals=["y"],
                        categorical_encoders={"group": NaNLabelEncoder(add_nan=True)},
                        add_relative_time_idx=True,
                        add_target_scales=True,
                        add_encoder_length=True,
                    )
                    train_loader_tft = training.to_dataloader(train=True, batch_size=p["batch_size"], num_workers=0)

                    tft = TemporalFusionTransformer.from_dataset(
                        training,
                        learning_rate=p["lr"],
                        hidden_size=p["hidden_size"],
                        attention_head_size=p["attention_head_size"],
                        dropout=p["dropout"],
                        hidden_continuous_size=p["hidden_continuous_size"],
                        loss=QuantileLoss(),
                        optimizer="adamw"
                    )
                    trainer = pl.Trainer(max_epochs=p["max_epochs"], accelerator='cpu', enable_progress_bar=False, logger=False, enable_checkpointing=False, enable_model_summary=False)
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
                    p = NP_PARAMS
                    model = NeuralProphet(epochs=p["epochs"], batch_size=p["batch_size"], learning_rate=p["lr"],
                                          daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
                    model.fit(train_data[['ds', 'y']], freq='D', minimal=True)
                    future = model.make_future_dataframe(train_data[['ds', 'y']], periods=len(test_data))
                    preds = model.predict(future)['yhat1'].values
                    y_true = test_data['y'].values
                if not M.seguir_repitiendo(start_time, n_aj, M.MIN_VENTANA_OPT_S):
                    break

            end_time = time.perf_counter()
            tiempo_ejecucion = (end_time - start_time) / n_aj

            # 3. Detener Trackers y extraer energía (kWh) y CO2 (g)
            res = M.dividir(detener_trackers(trackers), n_aj)

            # 4. Métricas de rendimiento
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

            # Traza por cada ejecución N
            print(f"  [{nombre_modelo} | RUN {r+1}/{N_RUNS}] -> Tiempo: {tiempo_ejecucion:.4f}s | RMSE: {rmse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.2f}% | R2: {r2:.4f}")
            reg.anotar(nombre_modelo, r + 1, res, notas=M.nota_repeticion(n_aj, "ajustes"), rmse=rmse, mae=mae, mape=mape, r2=r2,
                       hiperparametros=None)
            print(M.linea_carbono(res))

            gc.collect()

        # --- RESUMEN PROMEDIO DEL MODELO BASE ---
        print(f"\n>>>> PROMEDIOS FINALES (N={N_RUNS} RUNS): {nombre_modelo} (Dataset Synthetic) <<<<")
        print(f"  • RMSE Medio:             {np.mean(historico['rmse']):.4f} +/- {np.std(historico['rmse']):.4f}")
        print(f"  • MAE Medio:              {np.mean(historico['mae']):.4f} +/- {np.std(historico['mae']):.4f}")
        print(f"  • MAPE Medio (%):         {np.mean(historico['mape']):.2f}% +/- {np.std(historico['mape']):.2f}%")
        print(f"  • R2 Medio:               {np.mean(historico['r2']):.4f} +/- {np.std(historico['r2']):.4f}")
        print(f"  • Tiempo Ejecución Medio: {np.mean(historico['time']):.4f} s")
        print(f"  • CO2 CodeCarbon Medio:   {np.mean(historico['co2_cc']):.6f} g   | Energía: {np.mean(historico['energy_cc']):.6f} kWh")
        print(f"  • CO2 Eco2AI Medio:       {np.mean(historico['co2_e2']):.6f} g   | Energía: {np.mean(historico['energy_e2']):.6f} kWh")
        print(f"  • CO2 Fórmula Medio:      {np.mean(historico['co2_fo']):.6f} g   | Energía: {np.mean(historico['energy_fo']):.6f} kWh")

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    ejecutar_experimento_synthetic()