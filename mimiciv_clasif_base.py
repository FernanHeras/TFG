"""
Clasificación MIMIC-IV: mortalidad hospitalaria en pacientes de UCI con AKI - MODELOS BASE.

Nuevo (11/12/2026). Sustituye a la clusterización de MIMIC-IV (mimiciv_cluster_*), que
sale del TFG: los papers de clustering con MIMIC-IV no permiten comparar métricas con
las de los otros conjuntos de clusterización.

Referencia: Gao, T., Nong, Z., Luo, Y., Mo, M., Chen, Z., Yang, Z. y Pan, L. (2024).
"Machine learning-based prediction of in-hospital mortality for critically ill patients
with sepsis-associated acute kidney injury". DOI 10.1080/0886022X.2024.2316267.
Predice la mortalidad hospitalaria de pacientes de UCI con AKI de MIMIC-IV y compara,
entre otros, árbol de decisión, SVM y random forest con AUC, exactitud, precisión y F1.

Cohorte (una fila por paciente; igual en los dos conjuntos de variables)
  1) Primera estancia en UCI de cada paciente (icu/icustays).
  2) Adultos (>= 18 años al ingresar en la UCI) con estancia >= MIN_HORAS_UCI horas,
     para que la ventana de las variables esté completa.
  3) El ingreso hospitalario de esa estancia tiene diagnóstico de AKI: CIE-9 584.x o
     CIE-10 N17.x (hosp/diagnoses_icd).
  4) Con los cuatro biomarcadores renales en la ventana (no se imputan).
  Variable objetivo: hospital_expire_flag (hosp/admissions): 1 = fallece en el ingreso.
  La mortalidad no se define con la creatinina, así que usarla como variable de entrada
  no hace que el modelo acierte por construcción (sí pasaría si se predijera la AKI).

Conjuntos de variables (variable de entorno TFG_MIMIC_VARIABLES; por defecto «ampliadas»)
  «renales» (11/12/2026, 10 variables): edad, sexo y media y máximo de creatinina, urea,
     potasio y sodio en las primeras VENTANA_HORAS horas de UCI. Con ellas los modelos casi
     nunca predecían un fallecimiento (campaña del servidor, 14/12: F1 ~0, AUC 0,54-0,62).
  «ampliadas» (19/12/2026): las anteriores más
     - 10 análisis más de las primeras 24 h (hosp/labevents): lactato, bicarbonato, anion gap,
       hemoglobina, leucocitos, plaquetas, glucosa, cloro, bilirrubina total e INR, con la
       media y el valor más desfavorable (máximo o mínimo según la prueba, PEOR_EXTRA).
     - Diuresis de las primeras 24 h (icu/outputevents; criterio de diuresis de KDIGO).
     - Ingreso urgente (hosp/admissions) y UCI quirúrgica (icu/icustays).
     - Comorbilidades crónicas del ingreso (hosp/diagnoses_icd): insuficiencia renal crónica,
       insuficiencia cardiaca, diabetes y hepatopatía. No se usa el código de sepsis: es un
       diagnóstico agudo que puede aparecer después de las primeras 24 h (fuga de información).
     - Indicadores de dato ausente para las variables que faltan en más del 5 % de pacientes.
     Los análisis nuevos y la diuresis que faltan NO excluyen al paciente: se imputan con la
     mediana del conjunto de entrenamiento (clasificacion_comun._preparar), sin mirar la prueba.

Limpieza y preprocesado
  - Mediciones sin valor numérico, duplicadas (mismo paciente, prueba, hora y valor) o
    fuera de RANGOS_VALIDOS: se descartan. REVISAR LOS RANGOS CON LA TUTORA.
  - Logaritmo en las variables muy asimétricas (LOG_VARIABLES; la diuresis, log(1 + ml)).
  - El informe de limpieza se imprime y se guarda en mimic_clasif_informe_limpieza[_ampliadas].txt.
  - La matriz limpia se guarda en mimic_clasif_cohorte_<código>.csv: la lectura de
    labevents (10-30 min) se hace una sola vez por configuración; el script optimizado y el
    servidor reutilizan ese fichero.
  Partición (20 % de prueba, estratificada), estandarización, modelos y Optuna: los de
  clasificacion_comun.py, comunes a todo el TFG. Métricas: exactitud, F1 y AUC.

Desequilibrio de clases (26/12/2026; variable de entorno TFG_MIMIC_PESOS, por defecto «si»)
  Mismos modelos e hiperparámetros base, con pesos por clase (class_weight="balanced" en DT, RF
  y SVM; pesos por muestra equivalentes en el MLP, ver clasificacion_comun.MLPEquilibrado).
  Sin ellos, con un 20 % de fallecidos, los modelos casi siempre predicen «sobrevive»
  (exp_mimic_desequilibrio.py, 19/12: con las variables ampliadas, F1 de 0,27-0,37 a 0,45-0,50).
  TFG_MIMIC_PESOS=no vuelve a los modelos sin pesos.

Requiere en la misma carpeta: medidores.py y clasificacion_comun.py
"""
import os
import json
import time
import hashlib
import numpy as np
import pandas as pd

import medidores as M
import clasificacion_comun as C

# --- CONFIGURACIÓN ---
MIMIC_DIR = os.path.join(M.RUTA_DATOS, "MIMIC-IV", "mimiciv", "physionet.org", "files", "mimiciv", "2.2")
VENTANA_HORAS = 24          # variables de las primeras 24 h de UCI
MIN_HORAS_UCI = 24          # estancias más cortas no tienen la ventana completa
EDAD_MINIMA = 18
CHUNK_SIZE = 2_000_000      # filas de labevents por bloque de lectura
RECONSTRUIR_CACHE = False   # True para forzar una nueva lectura de los datos
VARIABLES = os.environ.get("TFG_MIMIC_VARIABLES", "ampliadas").strip().lower()
PESOS_CLASE = os.environ.get("TFG_MIMIC_PESOS", "si").strip().lower() not in ("no", "0", "false")

# Biomarcadores renales (definen la cohorte: tienen que estar los cuatro)
ITEMS_RENALES = {50912: "creatinine", 51006: "bun", 50971: "potassium", 50983: "sodium"}
RANGOS_RENALES = {
    "creatinine": (0.1, 25.0),     # mg/dL
    "bun":        (1.0, 250.0),    # mg/dL
    "potassium":  (1.0, 10.0),     # mEq/L
    "sodium":     (100.0, 180.0),  # mEq/L
}
# Análisis añadidos el 19/12/2026 (itemid comprobados en hosp/d_labitems, todos de sangre)
ITEMS_EXTRA = {50813: "lactate", 50882: "bicarbonate", 50868: "anion_gap", 51222: "hemoglobin",
               51301: "wbc", 51300: "wbc", 51265: "platelets", 50931: "glucose", 50902: "chloride",
               50885: "bilirubin", 51237: "inr"}
RANGOS_EXTRA = {               # valores posibles (límites amplios); REVISAR CON LA TUTORA
    "lactate":     (0.1, 30.0),    # mmol/L
    "bicarbonate": (2.0, 60.0),    # mEq/L
    "anion_gap":   (1.0, 60.0),    # mEq/L
    "hemoglobin":  (2.0, 25.0),    # g/dL
    "wbc":         (0.1, 500.0),   # K/uL
    "platelets":   (1.0, 2000.0),  # K/uL
    "glucose":     (10.0, 2000.0), # mg/dL
    "chloride":    (50.0, 160.0),  # mEq/L
    "bilirubin":   (0.05, 80.0),   # mg/dL
    "inr":         (0.5, 20.0),
}
# Valor más desfavorable de cada análisis añadido (además de la media)
PEOR_EXTRA = {"lactate": "max", "bicarbonate": "min", "anion_gap": "max", "hemoglobin": "min",
              "wbc": "max", "platelets": "min", "glucose": "max", "chloride": "max",
              "bilirubin": "max", "inr": "max"}
# Diuresis (icu/outputevents, itemid comprobados en icu/d_items): suma de las salidas de orina;
# el volumen de irrigación que entra (227488) se resta del que sale (227489).
ITEMS_ORINA = [226557, 226558, 226559, 226560, 226561, 226563, 226564, 226565, 226567, 226584, 227489]
ITEM_IRRIGACION_ENTRA = 227488
MAX_ML_REGISTRO = 5000.0    # un único registro de más de 5 L se considera erróneo
# Comorbilidades crónicas (prefijos CIE sin punto)
COMORBILIDADES = {
    "insuf_renal_cronica": {9: ("585",), 10: ("N18",)},
    "insuf_cardiaca":      {9: ("428",), 10: ("I50",)},
    "diabetes":            {9: ("250",), 10: ("E08", "E09", "E10", "E11", "E13")},
    "hepatopatia":         {9: ("571",), 10: ("K70", "K74")},
}
UMBRAL_INDICADOR_AUSENTE = 0.05
LOG_RENALES = ["creatinine", "bun"]
LOG_EXTRA = ["lactate", "wbc", "glucose", "bilirubin", "inr"]
# Diagnóstico de AKI: prefijos de código CIE (sin punto, como en MIMIC-IV)
CIE_AKI = {9: ("584",), 10: ("N17",)}


def _ampliadas(variables=None):
    v = (variables or VARIABLES).strip().lower()
    if v not in ("renales", "ampliadas"):
        raise ValueError(f"TFG_MIMIC_VARIABLES debe ser «renales» o «ampliadas», no «{v}»")
    return v == "ampliadas"


def _items(variables=None):
    return {**ITEMS_RENALES, **ITEMS_EXTRA} if _ampliadas(variables) else dict(ITEMS_RENALES)


def _rangos(variables=None):
    return {**RANGOS_RENALES, **RANGOS_EXTRA} if _ampliadas(variables) else dict(RANGOS_RENALES)


def _config_hash(variables=None):
    # Con «renales» el diccionario es el mismo del 11/12: se reutiliza la caché ya calculada.
    conf = {"items": ITEMS_RENALES, "rangos": RANGOS_RENALES, "ventana": VENTANA_HORAS,
            "min_uci": MIN_HORAS_UCI, "edad": EDAD_MINIMA,
            "cie": {str(k): v for k, v in CIE_AKI.items()}, "v": 1}
    if _ampliadas(variables):
        conf.update({"items_extra": ITEMS_EXTRA, "rangos_extra": RANGOS_EXTRA, "peor": PEOR_EXTRA,
                     "orina": ITEMS_ORINA, "irrigacion": ITEM_IRRIGACION_ENTRA, "max_ml": MAX_ML_REGISTRO,
                     "comorb": {k: {str(a): b for a, b in v.items()} for k, v in COMORBILIDADES.items()},
                     "v": 2})
    return hashlib.md5(json.dumps(conf, sort_keys=True).encode()).hexdigest()[:8]


def _ruta_cache(variables=None):
    return os.path.join(M.RUTA_DATOS, f"mimic_clasif_cohorte_{_config_hash(variables)}.csv")


def _ruta_informe(variables=None):
    sufijo = "_ampliadas" if _ampliadas(variables) else ""
    return os.path.join(M.RUTA_DATOS, f"mimic_clasif_informe_limpieza{sufijo}.txt")


def _tabla(modulo, nombre):
    return M.buscar_fichero(os.path.join(MIMIC_DIR, modulo), [f"{nombre}.csv", f"{nombre}.csv.gz"],
                            f"{modulo}/{nombre} de MIMIC-IV")


def _con_prefijos(diag, codigo, prefijos_por_version):
    marca = np.zeros(len(diag), dtype=bool)
    for version, prefijos in prefijos_por_version.items():
        marca |= (diag["icd_version"] == version).to_numpy() & codigo.str.startswith(prefijos).to_numpy()
    return marca


def _cohorte(informe, ampliadas):
    """Primera estancia en UCI de adultos con AKI. Devuelve un DataFrame por paciente."""
    est = pd.read_csv(_tabla("icu", "icustays"),
                      usecols=["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "los"],
                      parse_dates=["intime"])
    informe.append(f"Estancias en UCI: {len(est):,} ({est['subject_id'].nunique():,} pacientes)")
    est = est.sort_values(["subject_id", "intime"]).drop_duplicates("subject_id", keep="first")
    informe.append(f"Primera estancia de cada paciente: {len(est):,}")

    est = est[est["los"] * 24 >= MIN_HORAS_UCI]
    informe.append(f"Con estancia >= {MIN_HORAS_UCI} h: {len(est):,}")

    pac = pd.read_csv(_tabla("hosp", "patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    est = est.merge(pac, on="subject_id", how="inner")
    est["edad"] = est["anchor_age"] + (est["intime"].dt.year - est["anchor_year"])
    est = est[est["edad"] >= EDAD_MINIMA]
    informe.append(f"Adultos (>= {EDAD_MINIMA} años): {len(est):,}")

    diag = pd.read_csv(_tabla("hosp", "diagnoses_icd"), usecols=["hadm_id", "icd_code", "icd_version"],
                       dtype={"icd_code": str})
    codigo = diag["icd_code"].str.strip().str.upper()
    hadm_aki = set(diag.loc[_con_prefijos(diag, codigo, CIE_AKI), "hadm_id"])
    est = est[est["hadm_id"].isin(hadm_aki)]
    informe.append(f"Con diagnóstico de AKI en ese ingreso (CIE-9 584.x / CIE-10 N17.x): {len(est):,}")

    adm = pd.read_csv(_tabla("hosp", "admissions"), usecols=["hadm_id", "admission_type", "hospital_expire_flag"])
    est = est.merge(adm, on="hadm_id", how="inner")
    est["sexo_m"] = (est["gender"].str.upper() == "M").astype(int)
    columnas = ["subject_id", "hadm_id", "stay_id", "intime", "edad", "sexo_m"]
    if ampliadas:
        tipo = est["admission_type"].fillna("").str.upper()
        est["ingreso_urgente"] = (tipo.str.contains("EMER") | tipo.str.contains("URGENT")).astype(int)
        uci = est["first_careunit"].fillna("")
        est["uci_quirurgica"] = uci.str.contains(r"Surgical|SICU|Cardiac Vascular", regex=True).astype(int)
        columnas += ["ingreso_urgente", "uci_quirurgica"]
        for nombre, prefijos in COMORBILIDADES.items():
            hadm = set(diag.loc[_con_prefijos(diag, codigo, prefijos), "hadm_id"])
            est[nombre] = est["hadm_id"].isin(hadm).astype(int)
            columnas.append(nombre)
    return est[columnas + ["hospital_expire_flag"]]


def _laboratorio(cohorte, informe, items, rangos):
    """Agregados de cada análisis en la ventana de cada paciente."""
    lab_file = _tabla("hosp", "labevents")
    print(f"[PASO 2] Lectura de {lab_file}")
    print("         (solo la primera vez; puede tardar 10-30 minutos. Se informa del avance.)")
    inicio = cohorte.set_index("subject_id")["intime"]
    sujetos = set(inicio.index)
    fin = inicio + pd.Timedelta(hours=VENTANA_HORAS)

    cont = {"filas": 0, "mediciones": 0}
    trozos, t0 = [], time.perf_counter()
    cols = ["subject_id", "itemid", "charttime", "valuenum"]
    for i, chunk in enumerate(pd.read_csv(lab_file, chunksize=CHUNK_SIZE, usecols=cols,
                                          dtype={"subject_id": "int64", "itemid": "int64",
                                                 "charttime": "object", "valuenum": "float64"})):
        cont["filas"] += len(chunk)
        c = chunk[chunk["itemid"].isin(items.keys()) & chunk["subject_id"].isin(sujetos)]
        if len(c):
            t = pd.to_datetime(c["charttime"])
            s = c["subject_id"]
            dentro = (t >= s.map(inicio)).to_numpy() & (t <= s.map(fin)).to_numpy()
            c = c[dentro]
            cont["mediciones"] += len(c)
            trozos.append(c)
        if (i + 1) % 10 == 0:
            print(f"  • {cont['filas']:>13,} filas leídas | {time.perf_counter() - t0:6.0f} s", flush=True)
    print(f"  • Lectura terminada: {cont['filas']:,} filas en {time.perf_counter() - t0:.0f} s")

    lab = pd.concat(trozos, ignore_index=True) if trozos else pd.DataFrame(columns=cols)
    n_pruebas = len(set(items.values()))
    informe.append(f"Mediciones de los {n_pruebas} análisis en las primeras {VENTANA_HORAS} h: {len(lab):,}")
    sin = lab["valuenum"].isna()
    informe.append(f"  - Sin valor numérico (descartadas): {int(sin.sum()):,}")
    lab = lab[~sin]
    dup = lab.duplicated(subset=["subject_id", "itemid", "charttime", "valuenum"])
    informe.append(f"  - Duplicadas (eliminadas): {int(dup.sum()):,}")
    lab = lab[~dup].assign(biomarker=lambda d: d["itemid"].map(items))
    lo = lab["biomarker"].map({b: r[0] for b, r in rangos.items()})
    hi = lab["biomarker"].map({b: r[1] for b, r in rangos.items()})
    malo = (lab["valuenum"] < lo) | (lab["valuenum"] > hi)
    for b, (a, z) in rangos.items():
        informe.append(f"  - Fuera de rango {b:<11} [{a}-{z}]: {int((malo & (lab['biomarker'] == b)).sum()):,}")
    lab = lab[~malo]

    g = lab.groupby(["subject_id", "biomarker"])["valuenum"]
    media, maximo, minimo = g.mean().unstack(), g.max().unstack(), g.min().unstack()
    partes = [media[[b for b in ITEMS_RENALES.values() if b in media]].add_suffix("_mean"),
              maximo[[b for b in ITEMS_RENALES.values() if b in maximo]].add_suffix("_max")]
    for b, peor in PEOR_EXTRA.items():
        if b in media:
            partes.append(media[[b]].add_suffix("_mean"))
            partes.append((maximo if peor == "max" else minimo)[[b]].add_suffix(f"_{peor}"))
    return pd.concat(partes, axis=1)


def _diuresis(cohorte, informe):
    """Orina total (ml) en las primeras VENTANA_HORAS horas de la estancia en UCI."""
    print("[PASO 2b] Diuresis de las primeras 24 h (icu/outputevents)")
    inicio = cohorte.set_index("stay_id")["intime"]
    fin = inicio + pd.Timedelta(hours=VENTANA_HORAS)
    o = pd.read_csv(_tabla("icu", "outputevents"), usecols=["stay_id", "charttime", "itemid", "value"],
                    dtype={"stay_id": "int64", "itemid": "int64", "value": "float64"})
    o = o[o["stay_id"].isin(inicio.index) & o["itemid"].isin(ITEMS_ORINA + [ITEM_IRRIGACION_ENTRA])]
    t = pd.to_datetime(o["charttime"])
    o = o[(t >= o["stay_id"].map(inicio)).to_numpy() & (t <= o["stay_id"].map(fin)).to_numpy()]
    n0 = len(o)
    o = o[o["value"].notna() & (o["value"] >= 0) & (o["value"] <= MAX_ML_REGISTRO)]
    informe.append(f"Registros de diuresis en las primeras {VENTANA_HORAS} h: {n0:,} "
                   f"(descartados sin valor, negativos o > {MAX_ML_REGISTRO:.0f} ml: {n0 - len(o):,})")
    signo = np.where(o["itemid"] == ITEM_IRRIGACION_ENTRA, -1.0, 1.0)
    total = (o["value"] * signo).groupby(o["stay_id"]).sum().clip(lower=0)
    return total.rename("diuresis_24h_ml")


def _construir(variables):
    ampliadas = _ampliadas(variables)
    items, rangos = _items(variables), _rangos(variables)
    informe = [f"INFORME DE LIMPIEZA - MIMIC-IV, clasificación de mortalidad, variables "
               f"{'ampliadas' if ampliadas else 'renales'} ({pd.Timestamp.now():%d/%m/%Y %H:%M})",
               f"Configuración: ventana {VENTANA_HORAS} h, estancia mínima {MIN_HORAS_UCI} h, "
               f"edad >= {EDAD_MINIMA}, rangos {rangos}"]
    print("[PASO 1] Cohorte: primera estancia en UCI de adultos con AKI")
    coh = _cohorte(informe, ampliadas)
    lab = _laboratorio(coh, informe, items, rangos)
    tabla = coh.set_index("subject_id").join(lab, how="left")
    renales = [f"{b}_{e}" for e in ("mean", "max") for b in ITEMS_RENALES.values()]
    for col in renales:
        if col not in tabla:
            tabla[col] = np.nan
    n_antes = len(tabla)
    tabla = tabla.dropna(subset=renales)
    informe.append(f"Pacientes de la cohorte: {n_antes:,}")
    informe.append(f"Con los cuatro biomarcadores renales en la ventana: {len(tabla):,}  <- los únicos que se usan")
    if len(tabla):
        informe.append(f"Mortalidad hospitalaria: {int(tabla['hospital_expire_flag'].sum()):,} "
                       f"({tabla['hospital_expire_flag'].mean():.1%})")
    columnas = ["edad", "sexo_m"] + renales
    if ampliadas:
        diur = _diuresis(coh, informe)
        tabla["diuresis_24h_ml"] = tabla["stay_id"].map(diur)
        extra = [f"{b}_{e}" for b, peor in PEOR_EXTRA.items() for e in ("mean", peor)]
        for col in extra:
            if col not in tabla:
                tabla[col] = np.nan
        clinicas = ["ingreso_urgente", "uci_quirurgica"] + list(COMORBILIDADES)
        columnas += extra + ["diuresis_24h_ml"] + clinicas
        informe.append("Pacientes con cada variable añadida (las que faltan se imputan con la mediana "
                       "del conjunto de entrenamiento):")
        for col in extra[::2] + ["diuresis_24h_ml"]:
            presente = tabla[col].notna().mean()
            informe.append(f"  - {col:<22} {presente:6.1%}")
        informe.append("Prevalencia de las variables clínicas: " +
                       ", ".join(f"{c} {tabla[c].mean():.1%}" for c in clinicas))
    tabla = tabla[columnas + ["hospital_expire_flag", "hadm_id", "stay_id"]]
    return tabla, informe


def cargar_mimic_mortalidad(variables=None):
    """Devuelve (X, y, nombres de las variables). variables: «renales» o «ampliadas»
    (por defecto, la variable de entorno TFG_MIMIC_VARIABLES, y si no está, «ampliadas»)."""
    ampliadas = _ampliadas(variables)
    etiqueta = "ampliadas" if ampliadas else "renales"
    print("\n" + "=" * 80)
    print(f" CARGA: MORTALIDAD HOSPITALARIA EN UCI CON AKI (MIMIC-IV v2.2) - variables {etiqueta}")
    print("=" * 80)
    cache, ruta_inf = _ruta_cache(variables), _ruta_informe(variables)
    if os.path.exists(cache) and not RECONSTRUIR_CACHE:
        print(f"[PASO 1] Cohorte limpia ya calculada, se reutiliza: {cache}")
        print("         (bórrala o pon RECONSTRUIR_CACHE = True para volver a leer los datos)")
        tabla = pd.read_csv(cache, index_col="subject_id")
        if os.path.exists(ruta_inf):
            print("\n" + open(ruta_inf, encoding="utf-8").read())
    else:
        tabla, informe = _construir(variables)
        tabla.to_csv(cache, index_label="subject_id")
        texto = "\n".join(informe)
        with open(ruta_inf, "w", encoding="utf-8") as f:
            f.write(texto + "\n")
        print("\n" + texto)
        print(f"\n  • Cohorte limpia guardada en: {cache}")
        print(f"  • Informe de limpieza guardado en: {ruta_inf}")
    if len(tabla) == 0:
        raise SystemExit("La cohorte ha quedado vacía: revisa el informe de limpieza.")

    y = tabla["hospital_expire_flag"].astype(int).to_numpy()
    Xdf = tabla.drop(columns=["hospital_expire_flag", "hadm_id", "stay_id"]).copy()
    logs = [c for c in Xdf.columns if c.rsplit("_", 1)[0] in LOG_RENALES + (LOG_EXTRA if ampliadas else [])]
    for col in logs:
        Xdf[col] = np.log(Xdf[col])
    if "diuresis_24h_ml" in Xdf:
        Xdf["diuresis_24h_ml"] = np.log1p(Xdf["diuresis_24h_ml"])
        logs.append("diuresis_24h_ml (log(1 + ml))")
    # Indicadores de dato ausente: uno por análisis (la media y el peor valor faltan a la vez) y
    # otro para la diuresis, solo si faltan en más del 5 % de los pacientes
    for col in [c for c in Xdf.columns if (c.endswith("_mean") or c == "diuresis_24h_ml")
                and Xdf[c].isna().mean() > UMBRAL_INDICADOR_AUSENTE]:
        Xdf[f"{col.removesuffix('_mean')}_falta"] = Xdf[col].isna().astype(int)
    print(f"[PASO 3] Logaritmo aplicado a: {', '.join(logs)}")
    faltan = int(Xdf.isna().any(axis=1).sum())
    print(f"  • {len(Xdf):,} pacientes × {Xdf.shape[1]} variables ({', '.join(Xdf.columns)})")
    if faltan:
        print(f"  • {faltan:,} pacientes con algún valor ausente: se imputan con la mediana del entrenamiento")
    print(f"  • Fallecidos: {int(y.sum()):,} ({y.mean():.1%}). La exactitud de predecir siempre "
          f"«sobrevive» sería {1 - y.mean():.1%}: por eso se dan también F1 y AUC.")
    return Xdf.to_numpy(dtype=np.float64), y, list(Xdf.columns)


if __name__ == "__main__":
    X, y, _ = cargar_mimic_mortalidad()
    print(f"[MODELOS] {'Con pesos por clase (class_weight=balanced)' if PESOS_CLASE else 'Sin pesos por clase'}")
    C.ejecutar_base(__file__, "MIMIC-IV", X, y,
                    modelos=C.modelos_equilibrados() if PESOS_CLASE else None)
