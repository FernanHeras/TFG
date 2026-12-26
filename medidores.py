"""
medidores.py - Instrumentación energética común a los scripts del TFG.

Reúne en un solo sitio los tres estimadores que usan todos los experimentos:
  1) CodeCarbon    pip install codecarbon
  2) Eco2AI        pip install eco2ai "setuptools<81"   (requiere pandas<3)
  3) Fórmula       Green Algorithms adaptada (usa psutil, que ya instala CodeCarbon)

Este fichero debe estar en la MISMA carpeta que los scripts que lo importan.

Uso típico dentro de un script:

    med = Medidores(id_exp, run_dir, r)
    med.iniciar()
    ...  # código cuyo consumo se quiere medir
    res = med.detener()
    print(linea_carbono(res))

Revisión 06/12/2026: las columnas de clusterización pasan a ser NMI, ARI y ACC
(métricas de DeepDPM) en lugar de silueta, Davies-Bouldin y Calinski-Harabasz.
Si un CSV de resultados ya existe con otras columnas, se escribe en uno nuevo.

Revisión 11/12/2026: todos los CSV llevan las columnas de la hoja Resultados del Excel
en su orden (32 en el portátil, 35 en el servidor), con las nuevas «F1 test», «AUC test»,
«NMI», «ARI» y «ACC» al final. F1 en todos los conjuntos de clasificación; AUC solo en los
binarios.

Revisión 26/12/2026 (solo servidor): ventana mínima de 30 s en todas las mediciones, para
que Eco2AI sea válido (ver MIN_VENTANA_SERVIDOR_S). En el portátil no cambia nada.
"""
import os
import csv
import math
import time
import logging
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
logging.getLogger("apscheduler").setLevel(logging.CRITICAL)  # ruido de Eco2AI
import socket
NODO = socket.gethostname()

# =====================================================================
# CONFIGURACIÓN COMÚN
# =====================================================================
# Carpeta raíz del proyecto. Se puede cambiar sin tocar el código con la
# variable de entorno TFG_RUTA_DATOS.
# Equipo en el que se ejecuta: "portatil" (por defecto) o "servidor" (HPC de la UAH).
# En el servidor lo pone lanzar_tanda.sbatch; en el portátil no hay que hacer nada.
EQUIPO = os.environ.get("TFG_EQUIPO", "portatil").strip().lower()
EN_SERVIDOR = EQUIPO == "servidor"

_RUTA_DEFECTO = (os.path.dirname(os.path.abspath(__file__)) if EN_SERVIDOR
                 else r"C:\Users\UAH\Desktop\TFG-FERNANDO")
RUTA_DATOS = os.environ.get("TFG_RUTA_DATOS", _RUTA_DEFECTO)

# Número de ejecuciones independientes por modelo (mismo valor que el resto del TFG).
# Para una prueba rápida: variable de entorno TFG_N_RUNS=2
N_RUNS = int(os.environ.get("TFG_N_RUNS", "10"))

# Pruebas por estudio de Optuna (mismo valor que el resto del TFG).
N_TRIALS = int(os.environ.get("TFG_N_TRIALS", "10"))

# Ejecutar solo algunos modelos, p. ej. para repetir uno sin rehacer los demás:
#   PowerShell:  $env:TFG_MODELOS="MLP"        (varios: "SVM,MLP")
MODELOS_FILTRO = [s.strip() for s in os.environ.get("TFG_MODELOS", "").split(",") if s.strip()]

USAR_ECO2AI = True        # ponlo en False si Eco2AI da problemas en tu entorno
# Intervalo de muestreo de Eco2AI. NO BAJARLO DE 10 s.
# Probado el 21/11/2026 en el i5-8350U: con 1 s y CodeCarbon funcionando a la vez,
# el MLP pasaba de 0,08 s a 50 s por época (unas 600 veces más lento) y Eco2AI
# devolvía nan. Con 10 s (el valor por defecto, y el que usan los scripts de Adults)
# no hay ningún efecto. En runs cortos no se pierde la medida: Eco2AI calcula el
# consumo del tramo final al pararse.
ECO2AI_PERIODO_S = 10

# --- PARÁMETROS DE LA ESTIMACIÓN POR FÓRMULA ---
# potencia (W)  = TDP_CPU_W * uso_medio_CPU + RAM_usada_GB * W_POR_GB_RAM
# energía (kWh) = potencia * tiempo * PUE / 1000 / 3600
W_POR_GB_RAM = 0.3725      # valor de referencia de Green Algorithms
# PUE = 1 también en el servidor, para que las tres herramientas sean comparables entre
# equipos (Eco2AI no admite PUE). El efecto del centro de datos se comenta aparte en la memoria.
PUE = float(os.environ.get("TFG_PUE", "1.0"))


def _sockets():
    """Nº de procesadores físicos (sockets). En Windows/portátil, 1."""
    try:
        with open("/proc/cpuinfo") as f:
            ids = {l.split(":")[1].strip() for l in f if l.startswith("physical id")}
        return max(len(ids), 1)
    except Exception:
        return 1


def modelo_cpu():
    try:
        with open("/proc/cpuinfo") as f:
            for l in f:
                if l.startswith("model name"):
                    return l.split(":", 1)[1].strip()
    except Exception:
        pass
    import platform
    return platform.processor() or "desconocido"


def cpus_reservadas():
    """CPUs que puede usar este proceso: en Slurm, las reservadas; en el portátil, todas."""
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


SOCKETS = _sockets()
if EN_SERVIDOR:
    # TDP de UN procesador según su ficha técnica (lo pone config_servidor.sh). Se multiplica
    # por el nº de sockets porque la fórmula reparte el TDP entre TODAS las CPU lógicas del
    # nodo: con 8 CPU reservadas de 128, al 100 % se imputa 8/128 del TDP total. Es el mismo
    # criterio de reparto que usa Eco2AI.
    _tdp = os.environ.get("TFG_TDP_CPU_W", "")
    TDP_POR_SOCKET_W = float(_tdp) if _tdp else float("nan")
else:
    TDP_POR_SOCKET_W = 15.0    # Intel Core i5-8350U (TDP 15 W)
TDP_CPU_W = TDP_POR_SOCKET_W * SOCKETS
FACTOR_CO2_G_KWH = 150.0   # g CO2 / kWh, ajústalo al mix eléctrico y año de referencia

# =====================================================================
# IMPORTACIÓN SEGURA DE LOS AUDITORES
# =====================================================================
# Servidor (19/12/2026): dentro de un trabajo de Slurm, CodeCarbon lee SLURM_JOB_ID al
# importarse y, al arrancar, ejecuta «scontrol show job» para contar las CPU. En el contenedor
# no existe scontrol: CodeCarbon fallaba al arrancar, se tragaba el error y devolvía 0 kWh
# (campaña del 14/12, todos los runs). Sin esa variable usa el nº de CPU del nodo, que es su
# propio comportamiento de reserva y el mismo reparto que Eco2AI y la fórmula.
SLURM_OCULTO = {}
if EN_SERVIDOR:
    import shutil
    if shutil.which("scontrol") is None:
        SLURM_OCULTO = {k: os.environ.pop(k) for k in ("SLURM_JOB_ID", "SLURM_JOBID") if k in os.environ}

try:
    from codecarbon import EmissionsTracker, OfflineEmissionsTracker
    CC_AVAILABLE = True
except Exception as e:
    CC_AVAILABLE = False
    print(f"[AVISO] CodeCarbon no disponible: {type(e).__name__}: {e}")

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


def resumen_configuracion():
    print(f"Equipo: {EQUIPO} | Nodo: {NODO} | CPU: {modelo_cpu()} | sockets: {SOCKETS} | "
          f"CPU lógicas del nodo: {os.cpu_count()} | reservadas: {cpus_reservadas()}")
    print(f"Auditores disponibles -> CodeCarbon: {CC_AVAILABLE} | Eco2AI: {E2_AVAILABLE} | Fórmula: {FO_AVAILABLE}")
    if EN_SERVIDOR:
        print("CodeCarbon en modo 'process' (nodo compartido) y país fijo ESP, sin consultar internet")
    print(f"Fórmula: TDP={TDP_CPU_W} W ({TDP_POR_SOCKET_W} W × {SOCKETS} socket/s) | PUE={PUE} | Factor={FACTOR_CO2_G_KWH} g/kWh")
    print(f"N_RUNS={N_RUNS} | N_TRIALS={N_TRIALS} | Datos en: {RUTA_DATOS}")
    if EN_SERVIDOR:
        print(f"Ventana mínima de medida: {MIN_VENTANA_SERVIDOR_S:g} s en todas las mediciones "
              "(lo que dura menos se repite dentro de la ventana y se divide)")


def filtrar_modelos(nombres):
    """Aplica TFG_MODELOS si está definida; si no, devuelve todos."""
    if not MODELOS_FILTRO:
        return list(nombres)
    sel = [n for n in nombres if n in MODELOS_FILTRO]
    if not sel:
        raise ValueError(f"TFG_MODELOS={MODELOS_FILTRO} no coincide con ninguno de {list(nombres)}")
    print(f"Solo se ejecutan: {sel} (variable TFG_MODELOS)")
    return sel


def _aviso(tracker, fase, e):
    """Muestra el error real en vez de tragárselo en silencio"""
    print(f"  [AVISO] {tracker} falló en {fase}: {type(e).__name__}: {e}")


# =====================================================================
# ESTIMADOR POR FÓRMULA
# =====================================================================
class EstimadorFormula:
    """Estima energía y CO2 con TDP x uso real de CPU + RAM, sin hardware especial.

    A diferencia de la versión anterior, también suma la CPU de los procesos
    hijos VIVOS. Es necesario porque scikit-learn y Optuna con n_jobs=-1 lanzan
    procesos trabajadores (loky) que siguen vivos al terminar la medición, y su
    CPU no aparecería en children_user/children_system: la fórmula infravaloraría
    el consumo de cualquier modelo paralelizado.
    """
    def __init__(self):
        self.proc = psutil.Process()
        self.n_logicos = psutil.cpu_count(logical=True) or 1

    def _foto(self):
        t = self.proc.cpu_times()
        propio = t.user + t.system
        muertos = getattr(t, "children_user", 0.0) + getattr(t, "children_system", 0.0)
        vivos = {}
        for c in self.proc.children(recursive=True):
            try:
                ct = c.cpu_times()
                vivos[c.pid] = ct.user + ct.system
            except psutil.Error:
                pass
        return propio, muertos, vivos

    def _ram_gb(self):
        rss = self.proc.memory_info().rss
        for c in self.proc.children(recursive=True):
            try:
                rss += c.memory_info().rss
            except psutil.Error:
                pass
        return rss / 1e9

    def start(self):
        self.t0 = time.perf_counter()
        self.p0, self.m0, self.v0 = self._foto()

    def stop(self):
        dt = max(time.perf_counter() - self.t0, 1e-9)
        p1, m1, v1 = self._foto()
        cpu = (p1 - self.p0) + (m1 - self.m0)
        cpu += sum(v1[pid] - self.v0.get(pid, 0.0) for pid in v1)
        if os.name == "posix":
            # hijos que vivían al empezar y han muerto: su CPU total ya está en
            # children_*, incluida la previa a la ventana, que hay que descontar
            cpu -= sum(c for pid, c in self.v0.items() if pid not in v1)
        uso = min(max(cpu / (dt * self.n_logicos), 0.0), 1.0)   # fracción media de CPU
        potencia_w = TDP_CPU_W * uso + self._ram_gb() * W_POR_GB_RAM
        kwh = potencia_w * dt * PUE / 1000.0 / 3600.0
        return kwh, kwh * FACTOR_CO2_G_KWH


# =====================================================================
# LOS TRES MEDIDORES JUNTOS
# =====================================================================
def _energia_codecarbon_kwh(tracker):
    datos = getattr(tracker, "final_emissions_data", None)
    if datos is not None and hasattr(datos, "energy_consumed"):
        return float(datos.energy_consumed)
    return float(getattr(tracker, "final_energy_consumed", 0.0) or 0.0)


def _leer_eco2ai(csv_path, duracion_ventana=None):
    """Devuelve (gramos CO2, kWh) de la última fila del CSV de Eco2AI"""
    nan = float("nan")
    if not os.path.exists(csv_path):
        print(f"  [AVISO] Eco2AI: no se generó {csv_path}")
        return nan, nan
    try:
        import pandas as pd
        ultima = pd.read_csv(csv_path).iloc[-1]
        g, kwh = float(ultima["CO2_emissions(kg)"]) * 1000.0, float(ultima["power_consumption(kWh)"])
        # Si su hilo de muestreo se paró a mitad (noche del 11/12), la última fila solo
        # cubre una parte de la ventana: ese valor no vale y se deja vacío.
        if duracion_ventana is not None and "duration(s)" in ultima:
            cubierto = float(ultima["duration(s)"])
            if duracion_ventana > 60 and cubierto < 0.9 * duracion_ventana - 30:
                print(f"  [AVISO] Eco2AI solo registró {cubierto:.0f} s de {duracion_ventana:.0f} s: "
                      "su medida queda vacía.")
                return nan, nan
        return g, kwh
    except Exception as e:
        _aviso("Eco2AI", "lectura del CSV", e)
        return nan, nan


class Medidores:
    """Arranca y para CodeCarbon, Eco2AI y la fórmula sobre la misma ventana.

    Orden de arranque: Eco2AI -> CodeCarbon -> Fórmula. Se paran en orden
    inverso, de modo que el arranque y la parada de Eco2AI (lentos, varios
    segundos) quedan FUERA de las ventanas de medición de los otros dos.

    Si un medidor no está disponible o falla, su valor queda como NaN (no 0),
    para que no se confunda con un consumo nulo.
    """
    def __init__(self, id_exp, run_dir, r):
        self.id_exp, self.run_dir, self.r = id_exp, run_dir, r
        os.makedirs(run_dir, exist_ok=True)
        self.e2_csv = os.path.join(run_dir, "eco2ai.csv")
        self.cc = self.e2 = self.fo = None

    def iniciar(self):
        if E2_AVAILABLE:
            try:
                # Eco2AI AÑADE filas al CSV: si quedara uno de una ejecución
                # anterior y esta vez fallase, se leería un valor antiguo.
                if os.path.exists(self.e2_csv):
                    os.remove(self.e2_csv)
                self.e2 = eco2ai.Tracker(
                    project_name=self.id_exp,
                    experiment_description=f"run_{self.r}",
                    file_name=self.e2_csv,
                    measure_period=ECO2AI_PERIODO_S,
                    alpha_2_code="ES",       # factor de emisión de España
                    ignore_warnings=True,
                )
                self.e2.start()
            except Exception as e:
                _aviso("Eco2AI", "arranque", e)
                self.e2 = None

        if CC_AVAILABLE:
            try:
                if EN_SERVIDOR:
                    # Nodo compartido con otros usuarios: en modo 'machine' (el de por
                    # defecto) CodeCarbon mediría el procesador entero, incluidos los
                    # trabajos ajenos. 'process' atribuye solo el consumo de este proceso.
                    # País fijo: los nodos pueden no tener salida a internet.
                    self.cc = OfflineEmissionsTracker(project_name=self.id_exp, output_dir=self.run_dir,
                                                      log_level="error", country_iso_code="ESP",
                                                      tracking_mode="process")
                else:
                    self.cc = EmissionsTracker(project_name=self.id_exp, output_dir=self.run_dir,
                                               log_level="error")
                self.cc.start()
                # CodeCarbon silencia sus propios errores al arrancar: si no ha empezado a
                # medir, que quede vacío (NaN) y con aviso, nunca como 0 kWh
                if getattr(self.cc, "_start_time", 0) is None:
                    raise RuntimeError("no ha llegado a arrancar (error interno silenciado por CodeCarbon)")
            except Exception as e:
                _aviso("CodeCarbon", "arranque", e)
                self.cc = None

        if FO_AVAILABLE:
            try:
                self.fo = EstimadorFormula()
                self.fo.start()
            except Exception as e:
                _aviso("Fórmula", "arranque", e)
                self.fo = None

        self.t0 = time.perf_counter()
        return self

    def detener(self):
        """Para los medidores (orden inverso) y devuelve tiempo, energía (kWh) y CO2 (g)"""
        tiempo = time.perf_counter() - self.t0
        nan = float("nan")
        res = {"tiempo": tiempo, "kwh_cc": nan, "g_cc": nan, "kwh_e2": nan, "g_e2": nan,
               "kwh_fo": nan, "g_fo": nan}

        if self.fo:
            try:
                res["kwh_fo"], res["g_fo"] = self.fo.stop()
            except Exception as e:
                _aviso("Fórmula", "parada", e)

        if self.cc:
            ok, kg = _con_limite(self.cc.stop, "CodeCarbon")
            if ok and kg is None:
                print("  [AVISO] CodeCarbon no ha devuelto ninguna medida: queda vacía.")
            elif ok:
                try:
                    res["g_cc"] = kg * 1000.0 if kg is not None else nan
                    res["kwh_cc"] = _energia_codecarbon_kwh(self.cc)
                except Exception as e:
                    _aviso("CodeCarbon", "lectura", e)

        if self.e2:
            ok, _ = _con_limite(self.e2.stop, "Eco2AI")
            if ok:
                res["g_e2"], res["kwh_e2"] = _leer_eco2ai(self.e2_csv, tiempo)

        return res


# Parada con tiempo límite (12/12/2026). En la noche del 11/12, en un ajuste de 2,8 h, el
# hilo de muestreo de Eco2AI dejó de escribir a los 42 min y, al terminar, su stop() se
# quedó esperándolo indefinidamente: el script se colgó toda la noche sin dar error. Ahora,
# si una herramienta no se para en PARADA_MAX_S, su valor queda vacío (NaN), se avisa y el
# script sigue.
PARADA_MAX_S = 120


def _con_limite(funcion, nombre):
    import threading
    out = {}

    def _llamar():
        try:
            out["v"] = funcion()
        except Exception as e:
            out["e"] = e

    h = threading.Thread(target=_llamar, daemon=True)
    h.start()
    h.join(PARADA_MAX_S)
    if h.is_alive():
        print(f"  [AVISO] {nombre} no se ha parado en {PARADA_MAX_S} s: su medida queda vacía y se sigue.")
        return False, None
    if "e" in out:
        _aviso(nombre, "parada", out["e"])
        return False, None
    return True, out.get("v")


def linea_carbono(res):
    """Misma línea que imprimen el resto de scripts, pero con 8 decimales: con 6,
    los modelos rápidos salían como 0.000001 g (límite de impresión, no medida)."""
    return (f"             CodeCarbon: {res['g_cc']:.8f}g ({res['kwh_cc']:.8f} kWh) | "
            f"Eco2AI: {res['g_e2']:.8f}g ({res['kwh_e2']:.8f} kWh) | "
            f"Fórmula: {res['g_fo']:.8f}g ({res['kwh_fo']:.8f} kWh)")


# =====================================================================
# REGISTRO AUTOMÁTICO EN CSV (MISMAS COLUMNAS QUE LA HOJA "Resultados")
# =====================================================================
COLUMNAS_EXCEL = [
    "Fecha", "Script", "Dataset", "Tarea", "Tipo", "Modelo", "Run", "Tiempo (s)",
    "Prec. train", "Prec. test", "RMSE", "MAE", "MAPE (%)", "R2",
    "CodeCarbon CO2 (g)", "CodeCarbon (kWh)", "Eco2AI CO2 (g)", "Eco2AI (kWh)",
    "Fórmula CO2 (g)", "Fórmula (kWh)", "Hiperparámetros", "Notas",
]
# Columnas que siguen a las 22 anteriores. Desde el 11/12/2026 TODOS los CSV llevan las
# mismas columnas y en el mismo orden que la hoja Resultados del Excel (A:AF), sea cual sea
# la tarea, con vacías las que no apliquen: una fila de cualquier script se pega tal cual.
#  - W:Z  métricas de clusterización ANTIGUAS (silueta, Davies-Bouldin, Calinski-Harabasz,
#         hasta el 22/11) y nº de clusters, que se sigue usando
#  - AA   Exclusión (se rellena a mano en el Excel; aquí siempre vacía)
#  - AB:AF métricas nuevas: F1 y AUC (clasificación) y NMI, ARI y ACC (clusterización, DeepDPM)
COLUMNAS_CLUSTER_ANTIGUAS = ["Silueta", "Davies-Bouldin", "Calinski-Harabasz", "N clusters"]
COLUMNAS_NUEVAS = ["F1 test", "AUC test", "NMI", "ARI", "ACC"]
COLUMNAS_PORTATIL = COLUMNAS_EXCEL + COLUMNAS_CLUSTER_ANTIGUAS + ["Exclusión"] + COLUMNAS_NUEVAS   # 32
# Hoja «Resultados - servidor» (A:AI): las mismas, con Nodo, CPUs reservadas y CPU antes de
# las métricas nuevas, que se añadieron al final para no mover las columnas existentes.
COLUMNAS_SERVIDOR = (COLUMNAS_EXCEL + COLUMNAS_CLUSTER_ANTIGUAS
                     + ["Exclusión", "Nodo", "CPUs reservadas", "CPU"] + COLUMNAS_NUEVAS)       # 35
# Compatibilidad con código que importe los nombres anteriores
COLUMNAS_CLASIF = ["F1 test", "AUC test"]
COLUMNAS_CLUSTER = ["NMI", "ARI", "ACC", "N clusters"]


def _num(x):
    """Número con coma decimal (Excel en español). NaN/None -> celda vacía."""
    if x is None:
        return ""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return ""
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    if isinstance(x, float):
        # decimal fijo (sin notación científica, que Excel en español no siempre lee)
        s = f"{x:.12f}".rstrip("0").rstrip(".")
        return (s if s not in ("", "-0") else "0").replace(".", ",")
    return str(x)


def _cabecera(path):
    """Primera fila de un CSV existente, o None si no se puede leer."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            return next(csv.reader(f, delimiter=";"), None)
    except Exception:
        return None


class RegistroResultados:
    """Escribe una fila por ejecución, en el momento, en un CSV que se abre con
    Excel (separador ';' y coma decimal). Las columnas están en el mismo orden que la
    hoja Resultados (o «Resultados - servidor»): se copian y pegan filas enteras.
    Como cada fila se escribe al terminar su run, si se interrumpe la ejecución
    (Ctrl+C) no se pierde lo ya medido."""
    def __init__(self, script, dataset, tarea, tipo, clusterizacion=False):
        self.script, self.dataset, self.tarea, self.tipo = script, dataset, tarea, tipo
        # clusterizacion se mantiene por compatibilidad: ya no cambia las columnas
        self.cols = COLUMNAS_SERVIDOR if EN_SERVIDOR else COLUMNAS_PORTATIL
        carpeta = os.path.join(RUTA_DATOS, "resultados_csv")
        os.makedirs(carpeta, exist_ok=True)
        base = os.path.splitext(os.path.basename(script))[0]
        # TFG_SUFIJO_CSV lo pone ejecutar_noche.py en modo prueba, para que esas filas
        # vayan a otro fichero y no se mezclen con los resultados de verdad
        sufijo = os.environ.get("TFG_SUFIJO_CSV", "")
        self.path = os.path.join(carpeta, f"resultados_{base}{sufijo}.csv")
        # Si ya existe un CSV con otras columnas (p. ej. uno de clusterización anterior
        # al 06/12/2026, con Silueta/DB/CH), no se añaden filas debajo de una cabecera
        # que no les corresponde: se escribe en un fichero nuevo.
        if os.path.exists(self.path) and _cabecera(self.path) != self.cols:
            sello = datetime.now().strftime("%Y%m%d_%H%M")
            nuevo_path = os.path.join(carpeta, f"resultados_{base}{sufijo}_{sello}.csv")
            print(f"  [AVISO] {self.path} tiene otras columnas; se escribe en {nuevo_path}")
            self.path = nuevo_path
        nuevo = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            if nuevo:
                csv.writer(f, delimiter=";").writerow(self.cols)
        print(f"Resultados por ejecución -> {self.path}")

    def anotar(self, modelo, run, res, prec_train=None, prec_test=None,
               hiperparametros=None, notas=None, cluster=None,
               rmse=None, mae=None, mape=None, r2=None, f1=None, auc=None):
        fila = {
            "Fecha": datetime.now().strftime("%d/%m/%Y %H:%M"),
            "Script": os.path.basename(self.script), "Dataset": self.dataset,
            "Tarea": self.tarea, "Tipo": self.tipo, "Modelo": modelo, "Run": run,
            "Tiempo (s)": res["tiempo"], "Prec. train": prec_train, "Prec. test": prec_test,
            "RMSE": rmse, "MAE": mae, "MAPE (%)": mape, "R2": r2,
            "CodeCarbon CO2 (g)": res["g_cc"], "CodeCarbon (kWh)": res["kwh_cc"],
            "Eco2AI CO2 (g)": res["g_e2"], "Eco2AI (kWh)": res["kwh_e2"],
            "Fórmula CO2 (g)": res["g_fo"], "Fórmula (kWh)": res["kwh_fo"],
            "Hiperparámetros": str(hiperparametros) if hiperparametros else "",
            "Notas": notas or "",
            "F1 test": f1, "AUC test": auc,
        }
        if cluster:
            fila.update(cluster)
        if EN_SERVIDOR:
            fila.update({"Nodo": NODO, "CPUs reservadas": cpus_reservadas(), "CPU": modelo_cpu()})
        with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f, delimiter=";").writerow([_num(fila.get(c)) for c in self.cols])


# =====================================================================
# UTILIDADES
# =====================================================================
def buscar_fichero(carpeta, nombres, descripcion):
    """Devuelve la primera ruta existente. Si no hay ninguna, PARA el script.

    Las versiones anteriores generaban un dataset aleatorio y seguían, con lo
    que se obtenían resultados con apariencia válida que no lo eran."""
    for n in nombres:
        p = os.path.join(carpeta, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"No se encuentra {descripcion}. Se ha buscado en:\n  "
        + "\n  ".join(os.path.join(carpeta, n) for n in nombres)
        + "\nRevisa RUTA_DATOS en medidores.py (o la variable de entorno TFG_RUTA_DATOS)."
    )


# Ventana mínima de medida en la modalidad base (22/11/2026). Ajustes de pocos
# milisegundos quedan por debajo de la resolución de los medidores (CodeCarbon da
# del orden de 1e-7 g y la fórmula va a saltos de un tic de CPU de Windows, 15,6 ms).
# Si un ajuste dura menos que esto, se repite dentro de la ventana hasta alcanzarla
# y tiempo y emisiones se dividen entre el número de ajustes.
#
# Servidor (26/12/2026): ventana mínima de 30 s en TODAS las mediciones (base, optimizadas y
# series temporales). En Linux, Eco2AI no acumula el tiempo de CPU: cada 10 s (y al pararse)
# toma una foto instantánea del uso de CPU con «top», y la foto final llega cuando el cálculo ya
# ha terminado. En la campaña del 14/12, con ventanas de menos de 10 s daba entre el 1 % y el 8 %
# de lo que da la fórmula; de 10 a 30 s, el 86 %, y por encima de 30 s, entre el 100 % y el 110 %.
# En el portátil (Windows) Eco2AI mide de otra forma y coincide con la fórmula en cualquier
# duración: allí todo sigue como estaba (1 s en la modalidad base y sin repetir en el resto).
# Se puede cambiar con la variable de entorno TFG_MIN_VENTANA_S (solo en el servidor).
MIN_VENTANA_SERVIDOR_S = float(os.environ.get("TFG_MIN_VENTANA_S", "30"))
MIN_VENTANA_BASE_S = MIN_VENTANA_SERVIDOR_S if EN_SERVIDOR else 1.0
# Búsquedas de Optuna y series temporales (base y optimizadas)
MIN_VENTANA_OPT_S = MIN_VENTANA_SERVIDOR_S if EN_SERVIDOR else 0.0
# Tope de repeticiones: con 30 s y ajustes de ~1 ms (árbol de decisión en Breast Cancer) hacen
# falta unas 30 000; el tope solo evita un bucle sin fin si algo devolviera al instante.
MAX_REPETICIONES = 200000 if EN_SERVIDOR else 2000


def seguir_repitiendo(t0, n, minimo=None):
    """True si, tras n ejecuciones empezadas en t0, aún no se ha cubierto la ventana mínima."""
    minimo = MIN_VENTANA_BASE_S if minimo is None else minimo
    return time.perf_counter() - t0 < minimo and n < MAX_REPETICIONES


def repetir_hasta_ventana(funcion, minimo=None):
    """Ejecuta funcion() al menos una vez y la repite hasta cubrir la ventana mínima
    (MIN_VENTANA_BASE_S si no se indica otra). Devuelve (nº de ejecuciones, resultado de la última)."""
    t0 = time.perf_counter()
    n, out = 0, None
    while True:
        out = funcion()
        n += 1
        if not seguir_repitiendo(t0, n, minimo):
            return n, out


def nota_repeticion(n, que="ajustes"):
    """Texto para la columna Notas cuando la medida cubre varias ejecuciones."""
    return f"medido sobre {n} {que} y dividido" if n > 1 else None


def dividir(res, n):
    """Pasa tiempo y emisiones de la ventana completa a valores por ajuste."""
    if n > 1:
        for k in ("tiempo", "kwh_cc", "g_cc", "kwh_e2", "g_e2", "kwh_fo", "g_fo"):
            res[k] = res[k] / n
    return res


def calentar(funcion=None, segundos=3.0):
    """Ejecución de calentamiento que se DESCARTA, como en la memoria de Yllana.

    En la campaña del 22/11/2026 el primer run de cada script salía anómalo: Eco2AI
    daba un 70-97 % menos y, en ajustes muy cortos, CodeCarbon hasta 224 veces más,
    por la carga inicial de librerías y la puesta en marcha de los propios medidores.
    Esta función arranca y para los tres medidores alrededor de `funcion` (o, si no
    se da ninguna, de unos segundos de cálculo con numpy) y no guarda nada."""
    import tempfile
    import numpy as np
    print(f"\n[CALENTAMIENTO] Ejecución preliminar descartada (medidores y librerías)...")
    t0 = time.perf_counter()
    med = Medidores("calentamiento", tempfile.mkdtemp(prefix="tfg_calent_"), 0).iniciar()
    try:
        if funcion is not None:
            funcion()
        else:
            a = np.random.default_rng(0).normal(size=(400, 400))
            while time.perf_counter() - t0 < segundos:
                a = np.tanh(a @ a.T / 400.0)
    except Exception as e:
        print(f"  [AVISO] El calentamiento falló ({type(e).__name__}: {e}); se continúa igualmente.")
    finally:
        med.detener()
    print(f"[CALENTAMIENTO] Hecho en {time.perf_counter() - t0:.1f} s (no se guarda).")


def media_sd(valores):
    v = [x for x in valores if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return float("nan"), float("nan")
    m = sum(v) / len(v)
    sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
    return m, sd
