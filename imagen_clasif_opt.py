"""
Clasificación de imágenes Fashion-MNIST - MODELOS OPTIMIZADOS CON OPTUNA.

Revisión 21/11/2026:
  - Optuna en lugar de RandomizedSearchCV, con los MISMOS espacios de búsqueda,
    validación cruzada y N_TRIALS que adults_optuna.py y el resto de scripts
    optimizados del TFG, para que las cifras sean comparables.
  - La búsqueda se hace DENTRO de la ventana medida en cada run. Antes se hacía
    una sola vez y FUERA de la medición, de modo que su consumo no se contaba.
  - El reentrenamiento con los mejores parámetros queda fuera de la ventana.
  - Medidores nuevos (CodeCarbon + Eco2AI + fórmula) en lugar de CarbonTracker e
    ImpactTracker. La fórmula cuenta la CPU de los procesos hijos (n_jobs=-1).
  - Ruta bajo RUTA_DATOS (antes C:\\Users\\Admin\\Desktop\\Fashion-MINST, con errata).
  - N_RUNS = 15 (N = 15), común a todo el TFG y definido en medidores.py.
  - Ya no modifica el modelo base en cada run (antes set_params sobre el mismo objeto).

Revisión 11/12/2026: además de la exactitud se calcula el F1 macro en prueba (10 clases;
la AUC queda vacía, ver clasificacion_comun.py).

Requiere en la misma carpeta: medidores.py, clasificacion_comun.py e imagen_clust_base.py
"""
import gc
import os
import optuna
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

import medidores as M
import clasificacion_comun as CC
from imagen_clust_base import cargar_fashion

optuna.logging.set_verbosity(optuna.logging.WARNING)
MAX_SAMPLES = 5000


# --- OBJETIVOS DE OPTUNA (idénticos a adults_optuna.py) ---
def objective_dt(trial, X_tr, y_tr):
    model = DecisionTreeClassifier(max_depth=trial.suggest_int("max_depth", 2, 30),
                                   min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
                                   criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]),
                                   random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_rf(trial, X_tr, y_tr):
    model = RandomForestClassifier(n_estimators=trial.suggest_int("n_estimators", 10, 250),
                                   max_depth=trial.suggest_int("max_depth", 5, 40),
                                   n_jobs=-1, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_svm(trial, X_tr, y_tr):
    model = SVC(C=trial.suggest_float("C", 0.1, 10.0, log=True),
                kernel=trial.suggest_categorical("kernel", ["rbf", "linear"]),
                gamma="scale", random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=2).mean()


def objective_mlp(trial, X_tr, y_tr):
    model = MLPClassifier(hidden_layer_sizes=(trial.suggest_int("hidden_layer_size", 50, 400, step=50),),
                          learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-1, log=True),
                          solver="adam", max_iter=300, random_state=42, early_stopping=True)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


OBJETIVOS = {"DT": objective_dt, "RF": objective_rf, "SVM": objective_svm, "MLP": objective_mlp}


def instanciar_mejor_modelo(nombre, best_params):
    if nombre == "DT":
        return DecisionTreeClassifier(**best_params, random_state=42)
    if nombre == "RF":
        return RandomForestClassifier(**best_params, n_jobs=-1, random_state=42)
    if nombre == "SVM":
        return SVC(**best_params, gamma="scale", random_state=42)
    if nombre == "MLP":
        p = dict(best_params)
        h = p.pop("hidden_layer_size")
        return MLPClassifier(hidden_layer_sizes=(h,), **p, solver="adam", max_iter=300,
                             random_state=42, early_stopping=True)


def ejecutar():
    X, y = cargar_fashion(MAX_SAMPLES)
    reg = M.RegistroResultados(__file__, "Fashion-MNIST", "Clasificación", "Optimizado")
    emis_dir = os.path.join(M.RUTA_DATOS, "emissions_logs_fashion_class_opt")

    print("\n" + "=" * 80)
    print(f" CLASIFICACIÓN FASHION-MNIST - OPTIMIZADO CON OPTUNA (N={M.N_RUNS} RUNS × {M.N_TRIALS} TRIALS)")
    print("=" * 80)
    M.resumen_configuracion()
    M.calentar()   # ejecución preliminar descartada (22/11/2026)

    for nombre in M.filtrar_modelos(OBJETIVOS):
        objetivo = OBJETIVOS[nombre]
        id_exp = f"Fashion_Class_Opt_{nombre}"
        hist = {k: [] for k in CC.HIST_CLAVES}
        print("\n" + "=" * 80)
        print(f" OPTIMIZANDO {nombre} CON OPTUNA ({M.N_TRIALS} TRIALS POR RUN) - Fashion-MNIST")
        print("=" * 80)

        for r in range(M.N_RUNS):
            seed = 42 + r
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
            sc = StandardScaler()
            X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)

            # --- ventana medida: solo la búsqueda ---
            # (servidor, 26/12/2026: si dura menos de MIN_VENTANA_OPT_S se repite y se divide)
            def _buscar():
                st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
                st.optimize(lambda t: objetivo(t, X_tr_s, y_tr), n_trials=M.N_TRIALS)
                return st
            med = M.Medidores(id_exp, os.path.join(emis_dir, f"{id_exp}_run_{r}"), r).iniciar()
            n_aj, study = M.repetir_hasta_ventana(_buscar, M.MIN_VENTANA_OPT_S)
            res = M.dividir(med.detener(), n_aj)

            # --- fuera de la ventana: reentrenamiento y evaluación ---
            best = study.best_params
            m = instanciar_mejor_modelo(nombre, best).fit(X_tr_s, y_tr)
            tr_acc = accuracy_score(y_tr, m.predict(X_tr_s))
            te_acc, f1, auc = CC.metricas_test(m, X_te_s, y_te)
            for k, v in (("tr", tr_acc), ("te", te_acc), ("f1", f1), ("auc", auc), ("t", res["tiempo"]),
                         ("cc", res["g_cc"]), ("e2", res["g_e2"]), ("fo", res["g_fo"])):
                hist[k].append(v)

            print(f"  [RUN {r+1}/{M.N_RUNS}] -> Tiempo Búsqueda: {res['tiempo']:.4f}s | {CC.texto_metricas(tr_acc, te_acc, f1, auc)}")
            print(M.linea_carbono(res))
            print(f"             Mejores Parámetros: {best}")
            nota = f"medido sobre {n_aj} búsquedas y dividido" if n_aj > 1 else None
            if nota:
                print(f"             Nota: {nota}")
            reg.anotar(nombre, r + 1, res, prec_train=tr_acc, prec_test=te_acc, hiperparametros=best,
                       notas=nota, f1=f1, auc=auc)
            gc.collect()

        print(f"\n>>>> PROMEDIOS FINALES OPTUNA {nombre} (N={M.N_RUNS}) - Fashion-MNIST <<<<")
        for etiqueta, k, fmt in (("Precisión train", "tr", ".4f"), ("Precisión test", "te", ".4f"),
                                 ("F1 test (macro)", "f1", ".4f"), ("Tiempo búsqueda (s)", "t", ".4f"), ("CO2 CodeCarbon (g)", "cc", ".8f"),
                                 ("CO2 Eco2AI (g)", "e2", ".8f"), ("CO2 Fórmula (g)", "fo", ".8f")):
            mu, sd = M.media_sd(hist[k])
            print(f"  • {etiqueta:<20} {mu:{fmt}} +/- {sd:{fmt}}")
    print(f"\nFilas guardadas en: {reg.path}")


if __name__ == "__main__":
    ejecutar()
