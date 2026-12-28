"""
Clasificación de imágenes Fashion-MNIST - MODELOS BASE.

Revisión 21/11/2026:
  - Medidores desde medidores.py (mismo código que antes, pero en un solo sitio y
    con la fórmula contando también la CPU de los procesos hijos: RF usa n_jobs=-1).
  - N_RUNS = 15 (N = 15), común a todo el TFG y definido en medidores.py.
  - Si no encuentra el CSV, se PARA. Antes generaba imágenes aleatorias y seguía.
  - Salida con 8 decimales y un CSV con las columnas de la hoja Resultados.

Revisión 11/12/2026: además de la exactitud se calcula el F1 macro en prueba (10 clases;
la AUC queda vacía, ver clasificacion_comun.py).

Requiere en la misma carpeta: medidores.py, clasificacion_comun.py e imagen_clust_base.py
"""
import gc
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

import medidores as M
import clasificacion_comun as CC
from imagen_clust_base import cargar_fashion

MAX_SAMPLES = 5000   # submuestra de las 60.000 imágenes, para tiempos asumibles en CPU local
MODELOS = ["DT", "RF", "SVM", "MLP"]


def obtener_modelo(nombre, seed):
    if nombre == "DT":
        return DecisionTreeClassifier(max_depth=5, min_samples_split=10, random_state=seed)
    if nombre == "RF":
        return RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=seed)
    if nombre == "SVM":
        return SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    if nombre == "MLP":
        return MLPClassifier(hidden_layer_sizes=(200,), max_iter=200, random_state=seed)


def ejecutar():
    X, y = cargar_fashion(MAX_SAMPLES)
    reg = M.RegistroResultados(__file__, "Fashion-MNIST", "Clasificación", "Base")
    emis_dir = os.path.join(M.RUTA_DATOS, "emissions_logs_fashion_class")

    print("\n" + "=" * 80)
    print(f" CLASIFICACIÓN FASHION-MNIST - BASE (N={M.N_RUNS} EJECUCIONES)")
    print("=" * 80)
    M.resumen_configuracion()
    M.calentar()   # ejecución preliminar descartada (22/11/2026)

    for nombre in M.filtrar_modelos(MODELOS):
        id_exp = f"Fashion_Class_{nombre}"
        hist = {k: [] for k in CC.HIST_CLAVES}
        print("\n" + "=" * 80)
        print(f" MODELO BASE: {nombre} - Fashion-MNIST")
        print("=" * 80)

        for r in range(M.N_RUNS):
            seed = 42 + r
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
            sc = StandardScaler()
            X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
            m = obtener_modelo(nombre, seed)

            med = M.Medidores(id_exp, os.path.join(emis_dir, f"{id_exp}_run_{r}"), r).iniciar()
            # ajustes de menos de 1 s se repiten dentro de la ventana y se divide (medidores.py)
            n_aj, m = M.repetir_hasta_ventana(lambda: obtener_modelo(nombre, seed).fit(X_tr_s, y_tr))
            res = M.dividir(med.detener(), n_aj)
            nota = f"medido sobre {n_aj} ajustes y dividido" if n_aj > 1 else None

            tr_acc = accuracy_score(y_tr, m.predict(X_tr_s))
            te_acc, f1, auc = CC.metricas_test(m, X_te_s, y_te)
            for k, v in (("tr", tr_acc), ("te", te_acc), ("f1", f1), ("auc", auc), ("t", res["tiempo"]),
                         ("cc", res["g_cc"]), ("e2", res["g_e2"]), ("fo", res["g_fo"])):
                hist[k].append(v)

            print(f"  [RUN {r+1}/{M.N_RUNS}] -> Tiempo: {res['tiempo']:.4f}s | {CC.texto_metricas(tr_acc, te_acc, f1, auc)}")
            print(M.linea_carbono(res))
            reg.anotar(nombre, r + 1, res, prec_train=tr_acc, prec_test=te_acc, notas=nota, f1=f1, auc=auc)
            gc.collect()

        print(f"\n>>>> PROMEDIOS FINALES BASE {nombre} (N={M.N_RUNS}) - Fashion-MNIST <<<<")
        for etiqueta, k, fmt in (("Precisión train", "tr", ".4f"), ("Precisión test", "te", ".4f"),
                                 ("F1 test (macro)", "f1", ".4f"), ("Tiempo (s)", "t", ".4f"), ("CO2 CodeCarbon (g)", "cc", ".8f"),
                                 ("CO2 Eco2AI (g)", "e2", ".8f"), ("CO2 Fórmula (g)", "fo", ".8f")):
            mu, sd = M.media_sd(hist[k])
            print(f"  • {etiqueta:<20} {mu:{fmt}} +/- {sd:{fmt}}")
    print(f"\nFilas guardadas en: {reg.path}")


if __name__ == "__main__":
    ejecutar()
