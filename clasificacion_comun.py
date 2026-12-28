"""
clasificacion_comun.py - Bucle común de los experimentos de clasificación tabular
(Digits, Breast Cancer y Adults), base y optimizado con Optuna.

Convertido el 22/11/2026 desde los notebooks digits.ipynb, breast_canc.ipynb y
adults.ipynb. Los MODELOS, los OBJETIVOS de Optuna, la partición (20 % de prueba,
random_state=42, estratificada) y el escalado son exactamente los de los notebooks.
Lo que cambia es solo la instrumentación, para que sea igual en todo el TFG:
  - medidores.py (Eco2AI cada 10 s, NaN si un medidor falla, CPU de procesos hijos)
  - N_RUNS = 15 en todos (N = 15, definido en medidores.py)
  - calentamiento descartado antes del primer run
  - en la modalidad base, ajustes de menos de 1 s se repiten dentro de la ventana
    hasta cubrirlo y se divide (medidores.MIN_VENTANA_BASE_S)
  - 8 decimales en pantalla y un CSV con las columnas de la hoja Resultados
  - opción TFG_MODELOS para ejecutar solo algunos modelos

Revisión 11/12/2026 - métricas
  Además de la exactitud (accuracy) en entrenamiento y prueba, se calculan sobre el
  conjunto de prueba, fuera de la ventana medida:
  - F1: de la clase positiva en los conjuntos binarios y media por clase (macro) en
    los de varias clases (Digits, Fashion-MNIST).
  - AUC (área bajo la curva ROC): solo en los binarios (Adults, Breast Cancer, vinos,
    MIMIC-IV). Se calcula con predict_proba o, en la SVM, con decision_function, que
    no cambia el entrenamiento. En los de varias clases la AUC exigiría
    SVC(probability=True), que añade una validación cruzada interna y cambiaría el
    consumo medido de la SVM: por eso allí queda vacía.
  Las usan los papers clínicos de referencia (p. ej. Gao et al., 2024), donde el
  desequilibrio de clases hace que la exactitud sola sea engañosa.

Revisión 26/12/2026
  - Servidor: la búsqueda de Optuna también se repite dentro de la ventana hasta cubrir
    medidores.MIN_VENTANA_OPT_S (30 s) y se divide; en el portátil no cambia (0 s).
  - Solo MIMIC-IV (clases desequilibradas, 20 % de fallecidos): modelos con pesos por clase
    (modelos_equilibrados) y Optuna maximizando el AUC de la validación cruzada
    (objetivos_equilibrados). El resto de conjuntos sigue exactamente igual.

Debe estar en la misma carpeta que medidores.py y los scripts que lo usan.
"""
import gc
import os
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight

import medidores as M


# =====================================================================
# MODELOS BASE (idénticos en digits.ipynb, breast_canc.ipynb y adults.ipynb)
# =====================================================================
def modelos_base():
    return {
        "DT": DecisionTreeClassifier(max_depth=5, criterion='entropy', min_samples_split=10, random_state=42),
        "RF": RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42),
        "SVM": SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42),
        "MLP": MLPClassifier(hidden_layer_sizes=(200,), solver='adam', max_iter=300, random_state=42,
                             early_stopping=True, validation_fraction=0.1),
    }


# =====================================================================
# OBJETIVOS DE OPTUNA (idénticos en digits.ipynb y breast_canc.ipynb;
# adults.ipynb tiene los suyos, que están en adults_opt.py)
# =====================================================================
def objective_dt(trial, X_tr, y_tr):
    max_depth = trial.suggest_int('max_depth', 2, 30)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    criterion = trial.suggest_categorical('criterion', ['gini', 'entropy'])
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, criterion=criterion, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_rf(trial, X_tr, y_tr):
    n_estimators = trial.suggest_int('n_estimators', 10, 250)
    max_depth = trial.suggest_int('max_depth', 5, 40)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 10)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, min_samples_split=min_samples_split, n_jobs=-1, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_svm(trial, X_tr, y_tr):
    c = trial.suggest_float('C', 0.1, 10.0, log=True)
    kernel = trial.suggest_categorical('kernel', ['rbf', 'linear'])
    gamma = trial.suggest_categorical('gamma', ['scale', 'auto'])
    model = SVC(C=c, kernel=kernel, gamma=gamma, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_mlp(trial, X_tr, y_tr):
    hidden_layer_size = trial.suggest_int('hidden_layer_size', 50, 400, step=50)
    lr_init = trial.suggest_float('learning_rate_init', 1e-4, 1e-1, log=True)
    alpha = trial.suggest_float('alpha', 1e-5, 1e-2, log=True)
    model = MLPClassifier(hidden_layer_sizes=(hidden_layer_size,), learning_rate_init=lr_init, alpha=alpha, solver='adam', max_iter=300, random_state=42, early_stopping=True)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


OBJETIVOS_ESTANDAR = {"DT": objective_dt, "RF": objective_rf, "SVM": objective_svm, "MLP": objective_mlp}


def instanciar_estandar(nombre, best_params):
    """Re-instancia el modelo óptimo a partir de los hiperparámetros encontrados"""
    if nombre == 'DT':
        return DecisionTreeClassifier(**best_params, random_state=42)
    elif nombre == 'RF':
        return RandomForestClassifier(**best_params, n_jobs=-1, random_state=42)
    elif nombre == 'SVM':
        return SVC(**best_params, random_state=42)
    elif nombre == 'MLP':
        params = best_params.copy()
        hidden_size = params.pop('hidden_layer_size')
        return MLPClassifier(hidden_layer_sizes=(hidden_size,), **params, solver='adam', max_iter=300, random_state=42, early_stopping=True)


# =====================================================================
# PESOS POR CLASE (26/12/2026, solo MIMIC-IV)
# =====================================================================
# Con un 20 % de fallecidos, los modelos que maximizan la exactitud casi siempre predicen
# «sobrevive» (campaña del 14/12: F1 ~0). class_weight="balanced" da a cada clase un peso
# inversamente proporcional a su frecuencia, n / (k · n_clase): un fallecido pesa unas 4 veces más.
# Prueba del 19/12 (exp_mimic_desequilibrio.py, variables ampliadas): F1 de 0,27-0,37 a 0,45-0,50.
class MLPEquilibrado(MLPClassifier):
    """MLP con los mismos pesos por clase que class_weight="balanced". MLPClassifier no tiene
    class_weight, pero desde scikit-learn 1.7 su fit admite sample_weight: se le pasan los pesos
    de cada muestra según su clase. Mismos hiperparámetros que MLPClassifier."""
    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight)


def _equilibrar(nombre, modelo):
    if nombre == "MLP":
        return MLPEquilibrado(**modelo.get_params())
    return modelo.set_params(class_weight="balanced")


def modelos_equilibrados():
    """Los modelos base de siempre (mismos hiperparámetros) con pesos por clase."""
    return {n: _equilibrar(n, m) for n, m in modelos_base().items()}


def objetivos_equilibrados(scoring="roc_auc"):
    """Mismos espacios de búsqueda, CV de 3 y modelos que OBJETIVOS_ESTANDAR, con pesos por clase
    y maximizando el AUC de la validación cruzada en lugar de la exactitud (con clases
    desequilibradas la exactitud premia predecir siempre la clase mayoritaria)."""
    def dt(trial, X_tr, y_tr):
        m = DecisionTreeClassifier(max_depth=trial.suggest_int('max_depth', 2, 30),
                                   min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
                                   criterion=trial.suggest_categorical('criterion', ['gini', 'entropy']),
                                   class_weight="balanced", random_state=42)
        return cross_val_score(m, X_tr, y_tr, cv=3, scoring=scoring).mean()

    def rf(trial, X_tr, y_tr):
        m = RandomForestClassifier(n_estimators=trial.suggest_int('n_estimators', 10, 250),
                                   max_depth=trial.suggest_int('max_depth', 5, 40),
                                   min_samples_split=trial.suggest_int('min_samples_split', 2, 10),
                                   class_weight="balanced", n_jobs=-1, random_state=42)
        return cross_val_score(m, X_tr, y_tr, cv=3, scoring=scoring).mean()

    def svm(trial, X_tr, y_tr):
        m = SVC(C=trial.suggest_float('C', 0.1, 10.0, log=True),
                kernel=trial.suggest_categorical('kernel', ['rbf', 'linear']),
                gamma=trial.suggest_categorical('gamma', ['scale', 'auto']),
                class_weight="balanced", random_state=42)
        return cross_val_score(m, X_tr, y_tr, cv=3, scoring=scoring).mean()

    def mlp(trial, X_tr, y_tr):
        m = MLPEquilibrado(hidden_layer_sizes=(trial.suggest_int('hidden_layer_size', 50, 400, step=50),),
                           learning_rate_init=trial.suggest_float('learning_rate_init', 1e-4, 1e-1, log=True),
                           alpha=trial.suggest_float('alpha', 1e-5, 1e-2, log=True),
                           solver='adam', max_iter=300, random_state=42, early_stopping=True)
        return cross_val_score(m, X_tr, y_tr, cv=3, scoring=scoring).mean()

    return {"DT": dt, "RF": rf, "SVM": svm, "MLP": mlp}


def instanciar_equilibrado(nombre, best_params):
    return _equilibrar(nombre, instanciar_estandar(nombre, best_params))


# =====================================================================
# MÉTRICAS SOBRE EL CONJUNTO DE PRUEBA (fuera de la ventana medida)
# =====================================================================
def metricas_test(modelo, X_te, y_te, pred_te=None):
    """Devuelve (exactitud, F1, AUC) en prueba. AUC = NaN si hay más de 2 clases."""
    if pred_te is None:
        pred_te = modelo.predict(X_te)
    acc = accuracy_score(y_te, pred_te)
    clases = np.unique(y_te)
    if len(clases) == 2:
        f1 = f1_score(y_te, pred_te, pos_label=clases[1])
        try:
            if hasattr(modelo, "predict_proba"):
                puntos = modelo.predict_proba(X_te)[:, list(modelo.classes_).index(clases[1])]
            else:                                   # SVC sin probabilidades
                puntos = modelo.decision_function(X_te)
            auc = roc_auc_score(y_te, puntos)
        except Exception as e:
            print(f"  [AVISO] No se pudo calcular la AUC: {type(e).__name__}: {e}")
            auc = float("nan")
    else:
        f1 = f1_score(y_te, pred_te, average="macro")
        auc = float("nan")
    return float(acc), float(f1), float(auc)


def texto_metricas(tr, te, f1, auc):
    t = f"Prec. Train: {tr:.4f} | Prec. Test: {te:.4f} | F1: {f1:.4f}"
    return t + (f" | AUC: {auc:.4f}" if auc == auc else "")


# =====================================================================
# BUCLES EXPERIMENTALES
# =====================================================================
def _preparar(X, y):
    """Misma partición y escalado que los notebooks: fija en todos los runs.

    19/12/2026: si hay valores que faltan (solo MIMIC-IV con las variables ampliadas), se
    imputan con la mediana del conjunto de ENTRENAMIENTO, antes de estandarizar, para que
    el conjunto de prueba no influya. En el resto de conjuntos no hay ninguno y no cambia nada."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    try:
        falta = bool(np.isnan(np.asarray(X_tr, dtype=float)).any() or np.isnan(np.asarray(X_te, dtype=float)).any())
    except (TypeError, ValueError):
        falta = False
    if falta:
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy="median")
        X_tr, X_te = imp.fit_transform(X_tr), imp.transform(X_te)
    sc = StandardScaler()
    return sc.fit_transform(X_tr), sc.transform(X_te), y_tr, y_te


def _resumen(tipo, nombre, dataset, hist, etiqueta_t):
    print(f"\n>>>> PROMEDIOS FINALES {tipo} {nombre} (N={M.N_RUNS}) - {dataset} <<<<")
    for etiqueta, k, fmt in (("Precisión train", "tr", ".4f"), ("Precisión test", "te", ".4f"),
                             ("F1 test", "f1", ".4f"), ("AUC test", "auc", ".4f"),
                             (etiqueta_t, "t", ".4f"), ("CO2 CodeCarbon (g)", "cc", ".8f"),
                             ("CO2 Eco2AI (g)", "e2", ".8f"), ("CO2 Fórmula (g)", "fo", ".8f")):
        mu, sd = M.media_sd(hist[k])
        if mu != mu and k == "auc":
            continue                     # AUC solo en los conjuntos binarios
        print(f"  • {etiqueta:<20} {mu:{fmt}} +/- {sd:{fmt}}")


HIST_CLAVES = ("tr", "te", "f1", "auc", "t", "cc", "e2", "fo")


def _guardar(hist, tr, te, f1, auc, res):
    for k, v in (("tr", tr), ("te", te), ("f1", f1), ("auc", auc), ("t", res["tiempo"]),
                 ("cc", res["g_cc"]), ("e2", res["g_e2"]), ("fo", res["g_fo"])):
        hist[k].append(v)


def ejecutar_base(script, dataset, X, y, modelos=None):
    modelos = modelos or modelos_base()
    X_tr, X_te, y_tr, y_te = _preparar(X, y)
    reg = M.RegistroResultados(script, dataset, "Clasificación", "Base")
    emis = os.path.join(M.RUTA_DATOS, f"emissions_logs_{dataset.replace(' ', '')}")

    print("\n" + "=" * 80)
    print(f" CLASIFICACIÓN {dataset.upper()} - BASE (N={M.N_RUNS} EJECUCIONES)")
    print("=" * 80)
    M.resumen_configuracion()
    print(f"Muestras entrenamiento: {X_tr.shape[0]} | prueba: {X_te.shape[0]} | características: {X_tr.shape[1]}")
    nombres = M.filtrar_modelos(modelos)
    M.calentar(lambda: clone(modelos[nombres[0]]).fit(X_tr, y_tr))

    for nombre in nombres:
        id_exp = f"{dataset.replace(' ', '')}_BASE_{nombre}"
        hist = {k: [] for k in HIST_CLAVES}
        print("\n" + "=" * 80)
        print(f" MODELO BASE: {nombre} - {dataset}")
        print("=" * 80)
        for r in range(M.N_RUNS):
            med = M.Medidores(id_exp, os.path.join(emis, f"{id_exp}_run_{r}"), r).iniciar()
            n_aj, m = M.repetir_hasta_ventana(lambda: clone(modelos[nombre]).fit(X_tr, y_tr))
            res = M.dividir(med.detener(), n_aj)
            tr = accuracy_score(y_tr, m.predict(X_tr))
            te, f1, auc = metricas_test(m, X_te, y_te)
            _guardar(hist, tr, te, f1, auc, res)
            print(f"  [RUN {r+1}/{M.N_RUNS}] -> Tiempo: {res['tiempo']:.4f}s | {texto_metricas(tr, te, f1, auc)}")
            print(M.linea_carbono(res))
            nota = f"medido sobre {n_aj} ajustes y dividido" if n_aj > 1 else None
            if nota:
                print(f"             Nota: {nota}")
            reg.anotar(nombre, r + 1, res, prec_train=tr, prec_test=te, notas=nota, f1=f1, auc=auc)
            gc.collect()
        _resumen("BASE", nombre, dataset, hist, "Tiempo (s)")
    print(f"\nFilas guardadas en: {reg.path}")


def ejecutar_optuna(script, dataset, X, y, objetivos=None, instanciar=None):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    objetivos = objetivos or OBJETIVOS_ESTANDAR
    instanciar = instanciar or instanciar_estandar
    X_tr, X_te, y_tr, y_te = _preparar(X, y)
    reg = M.RegistroResultados(script, dataset, "Clasificación", "Optimizado")
    emis = os.path.join(M.RUTA_DATOS, f"emissions_logs_{dataset.replace(' ', '')}_opt")

    print("\n" + "=" * 80)
    print(f" CLASIFICACIÓN {dataset.upper()} - OPTIMIZADO CON OPTUNA (N={M.N_RUNS} RUNS × {M.N_TRIALS} TRIALS)")
    print("=" * 80)
    M.resumen_configuracion()
    print(f"Muestras entrenamiento: {X_tr.shape[0]} | prueba: {X_te.shape[0]} | características: {X_tr.shape[1]}")
    nombres = M.filtrar_modelos(objetivos)

    def _calent():
        st = optuna.create_study(direction='maximize')
        st.optimize(lambda t: objetivos[nombres[0]](t, X_tr, y_tr), n_trials=1)
    M.calentar(_calent)

    for nombre in nombres:
        obj = objetivos[nombre]
        id_exp = f"{dataset.replace(' ', '')}_OPTUNA_{nombre}"
        hist = {k: [] for k in HIST_CLAVES}
        print("\n" + "=" * 80)
        print(f" OPTIMIZANDO {nombre} CON OPTUNA ({M.N_TRIALS} TRIALS POR RUN) - {dataset}")
        print("=" * 80)
        for r in range(M.N_RUNS):
            # --- ventana medida: solo la búsqueda (como en los notebooks) ---
            # En el servidor, una búsqueda de menos de MIN_VENTANA_OPT_S se repite entera (estudio
            # nuevo) dentro de la ventana y se divide; los parámetros son los de la última.
            def _buscar():
                st = optuna.create_study(direction='maximize')
                st.optimize(lambda t: obj(t, X_tr, y_tr), n_trials=M.N_TRIALS)
                return st
            med = M.Medidores(id_exp, os.path.join(emis, f"{id_exp}_run_{r}"), r).iniciar()
            n_aj, study = M.repetir_hasta_ventana(_buscar, M.MIN_VENTANA_OPT_S)
            res = M.dividir(med.detener(), n_aj)
            # --- fuera de la ventana: reentrenamiento y evaluación ---
            best = study.best_params
            m = instanciar(nombre, best).fit(X_tr, y_tr)
            tr = accuracy_score(y_tr, m.predict(X_tr))
            te, f1, auc = metricas_test(m, X_te, y_te)
            _guardar(hist, tr, te, f1, auc, res)
            print(f"  [RUN {r+1}/{M.N_RUNS}] -> Tiempo Búsqueda: {res['tiempo']:.4f}s | {texto_metricas(tr, te, f1, auc)}")
            print(M.linea_carbono(res))
            print(f"             Mejores Parámetros: {best}")
            nota = f"medido sobre {n_aj} búsquedas y dividido" if n_aj > 1 else None
            if nota:
                print(f"             Nota: {nota}")
            reg.anotar(nombre, r + 1, res, prec_train=tr, prec_test=te, hiperparametros=best,
                       notas=nota, f1=f1, auc=auc)
            gc.collect()
        _resumen("OPTUNA", nombre, dataset, hist, "Tiempo búsqueda (s)")
    print(f"\nFilas guardadas en: {reg.path}")
