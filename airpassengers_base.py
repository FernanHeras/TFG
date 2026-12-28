"""
Air Passengers - MODELOS BASE.

Creado a partir de sunspots_base.py, con los mismos modelos, hiperparámetros, búsqueda de
Optuna, medidores y registro de resultados. Solo cambian:
  - la carga de datos: la serie G de Box y Jenkins (144 valores mensuales, 1949-1960),
    escrita en el propio script, sin descargas;
  - la longitud de las secuencias de LSTM, Transformer y TFT: 12 meses (un año), en lugar
    de los 11 años del ciclo solar.
Como en el resto del TFG: N_RUNS y N_TRIALS de medidores.py (15 y 10), calentamiento
descartado, ventana mínima de medida en el servidor y opción TFG_MODELOS.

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

# --- PARCHE PARA COMPATIBILIDAD NEURALPROPHET Y PANDAS 2.0+ ---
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
TDP_CPU_W, PUE, FACTOR_CO2_G_KWH = M.TDP_CPU_W, M.PUE, M.FACTOR_CO2_G_KWH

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


# Serie G de Box y Jenkins (Air Passengers): pasajeros de líneas aéreas internacionales,
# en miles, mensual de enero de 1949 a diciembre de 1960 (144 valores).
AIR_PASSENGERS = [
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
    115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
    145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
    171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
    196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
    204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
    242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
    284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
    315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
    340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
    360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
    417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
]


def load_airpassengers_data():
    """Carga Air Passengers (144 observaciones mensuales, 1949-1960)"""
    fechas = pd.date_range('1949-01-01', periods=len(AIR_PASSENGERS), freq='MS')
    return pd.DataFrame({'ds': fechas, 'y': np.asarray(AIR_PASSENGERS, dtype=float)})


def _np_df(df):
    """Datos para NeuralProphet: las fechas mensuales de 1949-1960 se usan tal cual."""
    return df[['ds', 'y']].reset_index(drop=True).copy()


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

def create_sequences(data, seq_length=12):
    values = data['y_scaled'].values
    sequences, targets = [], []
    for i in range(len(values) - seq_length):
        sequences.append(values[i:i + seq_length])
        targets.append(values[i + seq_length])
    return np.array(sequences).reshape(-1, seq_length, 1), np.array(targets)

# --- MOTOR PRINCIPAL DE EXPERIMENTACIÓN ---
def ejecutar_experimento_airpassengers():
    print("\n" + "="*80)
    print(f" EVALUACIÓN DE MODELOS BASE EN DATASET AIR PASSENGERS ({N_RUNS} EJECUCIONES POR MODELO)")
    print("="*80)
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    print(f"Fórmula: TDP={TDP_CPU_W} W | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")

    df = load_airpassengers_data()
    split_idx = int(len(df) * 0.8)
    train_data = df.iloc[:split_idx].copy()
    test_data = df.iloc[split_idx:].copy()

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data['y_scaled'] = scaler.fit_transform(train_data[['y']])
    test_data['y_scaled'] = scaler.transform(test_data[['y']])

    seq_length = 12  # un año de datos mensuales
    X_train, y_train_seq = create_sequences(train_data, seq_length)
    X_test, y_test_seq = create_sequences(test_data, seq_length)
    y_test_orig = scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    modelos_lista = ["ARIMA", "LSTM", "Transformer", "TFT", "NeuralProphet"]
    if not NP_AVAILABLE:
        modelos_lista.remove("NeuralProphet")
    modelos_lista = M.filtrar_modelos(modelos_lista)
    M.resumen_configuracion()
    reg = M.RegistroResultados(__file__, "Air Passengers", "Serie temporal", "Base")

    M.calentar()   # ejecución preliminar descartada

    for nombre_modelo in modelos_lista:
        id_exp = f"AirPassengers_{nombre_modelo}"
        print("\n" + "-"*80)
        print(f" MODELO ({modelos_lista.index(nombre_modelo)+1}/{len(modelos_lista)}): {nombre_modelo} - Iniciando {N_RUNS} ejecuciones...")
        print("-" * 80)

        historico = {
            "rmse": [], "mae": [], "mape": [], "r2": [], "time": [],
            "energy_cc": [], "co2_cc": [],
            "energy_e2": [], "co2_e2": [],
            "energy_fo": [], "co2_fo": [],
        }

        # BUCLE INTERNO: 5 ejecuciones completas por CADA modelo
        for r in range(N_RUNS):
            run_dir = f"{EMISSIONS_DIR}/{id_exp}_run_{r}"
            os.makedirs(run_dir, exist_ok=True)

            # 1. Arrancar los medidores (medidores.py: Eco2AI -> CodeCarbon -> Fórmula)
            med = M.Medidores(id_exp, run_dir, r).iniciar()

            # 2. Re-instanciación y Entrenamiento por cada Run
            start_time = time.perf_counter()
            # Servidor (26/12/2026): si dura menos de medidores.MIN_VENTANA_OPT_S (30 s; 0 en el
            # portátil, donde no cambia nada) se repite dentro de la ventana y se divide.
            n_aj = 0
            while True:
                n_aj += 1

                if nombre_modelo == "ARIMA":
                    model_arima = ARIMA(train_data['y'].values, order=(1, 1, 1)).fit()
                    preds = model_arima.forecast(steps=len(test_data))
                    y_true = test_data['y'].values

                elif nombre_modelo == "LSTM":
                    train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=16, shuffle=True)
                    model_lstm = LSTMModel(input_size=1, hidden_size=50, num_layers=2, output_size=1)
                    optimizer = torch.optim.Adam(model_lstm.parameters(), lr=0.001)
                    criterion = nn.MSELoss()
                    model_lstm.train()
                    for epoch in range(50):
                        for seqs, targets in train_loader:
                            optimizer.zero_grad()
                            loss = criterion(model_lstm(seqs).squeeze(), targets)
                            loss.backward()
                            optimizer.step()
                    model_lstm.eval()
                    with torch.no_grad():
                        preds = scaler.inverse_transform(model_lstm(torch.FloatTensor(X_test)).numpy()).flatten()
                    y_true = y_test_orig

                elif nombre_modelo == "Transformer":
                    train_loader = DataLoader(TimeSeriesDataset(X_train, y_train_seq), batch_size=16, shuffle=True)
                    model_trans = TransformerModel(input_size=1, d_model=64, nhead=4, num_layers=2, output_size=1)
                    optimizer = torch.optim.Adam(model_trans.parameters(), lr=0.001)
                    criterion = nn.MSELoss()
                    model_trans.train()
                    for epoch in range(50):
                        for seqs, targets in train_loader:
                            optimizer.zero_grad()
                            loss = criterion(model_trans(seqs).squeeze(), targets)
                            loss.backward()
                            optimizer.step()
                    model_trans.eval()
                    with torch.no_grad():
                        preds = scaler.inverse_transform(model_trans(torch.FloatTensor(X_test)).numpy()).flatten()
                    y_true = y_test_orig

                elif nombre_modelo == "TFT":
                    df_train_tft = train_data[['ds', 'y']].copy()
                    df_test_tft = test_data[['ds', 'y']].copy()
                    df_train_tft['time_idx'] = np.arange(len(df_train_tft))
                    df_test_tft['time_idx'] = np.arange(len(df_train_tft), len(df_train_tft) + len(df_test_tft))
                    df_train_tft['group'] = 'A'
                    df_test_tft['group'] = 'A'

                    max_encoder_length = 12
                    max_prediction_length = 1

                    training = TimeSeriesDataSet(
                        df_train_tft,
                        time_idx="time_idx",
                        target="y",
                        group_ids=["group"],
                        min_encoder_length=max_encoder_length // 2,
                        max_encoder_length=max_encoder_length,
                        min_prediction_length=1,
                        max_prediction_length=max_prediction_length,
                        time_varying_unknown_reals=["y"],
                        categorical_encoders={"group": NaNLabelEncoder(add_nan=True)},
                        add_relative_time_idx=True,
                        add_target_scales=True,
                        add_encoder_length=True,
                    )
                    train_loader_tft = training.to_dataloader(train=True, batch_size=16, num_workers=0)

                    tft = TemporalFusionTransformer.from_dataset(
                        training,
                        learning_rate=0.01,
                        hidden_size=8,
                        attention_head_size=1,
                        dropout=0.1,
                        hidden_continuous_size=4,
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

                    preds_tft = tft.predict(infer_loader)
                    preds = preds_tft.detach().cpu().numpy().reshape(-1)[-len(df_test_tft):]
                    y_true = df_test_tft['y'].values

                elif nombre_modelo == "NeuralProphet":
                    model_np = NeuralProphet(epochs=50, batch_size=16, learning_rate=0.01, daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
                    model_np.fit(_np_df(train_data), freq='MS', minimal=True)
                    future = model_np.make_future_dataframe(_np_df(train_data), periods=len(test_data))
                    preds = model_np.predict(future)['yhat1'].values
                    y_true = test_data['y'].values
                if not M.seguir_repitiendo(start_time, n_aj, M.MIN_VENTANA_OPT_S):
                    break

            # 3. Detener medidores (orden inverso). Un medidor que falla da NaN, no 0.
            res = M.dividir(med.detener(), n_aj)
            tiempo_ejecucion = res['tiempo']
            kwh_fo, g_formula = res['kwh_fo'], res['g_fo']
            kwh_cc, g_codecarbon = res['kwh_cc'], res['g_cc']
            kwh_e2, g_eco2ai = res['kwh_e2'], res['g_e2']

            # 4. Cálculo de Métricas de Rendimiento
            rmse, mae, mape, r2 = calculate_metrics(y_true, preds)

            historico["rmse"].append(rmse)
            historico["mae"].append(mae)
            historico["mape"].append(mape)
            historico["r2"].append(r2)
            historico["time"].append(tiempo_ejecucion)
            historico["energy_cc"].append(kwh_cc)
            historico["co2_cc"].append(g_codecarbon)
            historico["energy_e2"].append(kwh_e2)
            historico["co2_e2"].append(g_eco2ai)
            historico["energy_fo"].append(kwh_fo)
            historico["co2_fo"].append(g_formula)

            # Imprimir traza por cada ejecución N individual
            print(f"  [{nombre_modelo} | RUN {r+1}/{N_RUNS}] -> Tiempo: {tiempo_ejecucion:.4f}s | RMSE: {rmse:.4f} | MAE: {mae:.4f} | MAPE: {mape:.2f}% | R2: {r2:.4f}")
            print(M.linea_carbono(res))
            reg.anotar(nombre_modelo, r + 1, res, notas=M.nota_repeticion(n_aj, "ajustes"), rmse=rmse, mae=mae, mape=mape, r2=r2)

            gc.collect()

        # --- RESUMEN PROMEDIO DE LAS 5 EJECUCIONES DE ESTE MODELO ---
        print(f"\n>>>> PROMEDIOS FINALES (N={N_RUNS} RUNS): {nombre_modelo} (Dataset Air Passengers) <<<<")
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
    ejecutar_experimento_airpassengers()