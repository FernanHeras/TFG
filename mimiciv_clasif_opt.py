"""
Clasificación MIMIC-IV: mortalidad hospitalaria en pacientes de UCI con AKI - MODELOS
OPTIMIZADOS CON OPTUNA.

Nuevo (11/12/2026). Misma cohorte, limpieza y variables que mimiciv_clasif_base.py (lee
la cohorte limpia que guarda ese script: si no existe, la construye). Espacios de búsqueda,
validación cruzada de 3 y N_TRIALS: los estándar de clasificacion_comun.py (los de Digits,
Breast Cancer y vinos), para que el coste de la búsqueda sea comparable. Solo se mide la
búsqueda; reentrenamiento y métricas (exactitud, F1 y AUC) quedan fuera de la ventana.

Revisión 26/12/2026: con pesos por clase (como mimiciv_clasif_base.py) y Optuna maximizando el
AUC de la validación cruzada (scoring="roc_auc") en lugar de la exactitud, que con un 20 % de
fallecidos premia predecir siempre «sobrevive». Es el único conjunto del TFG con este objetivo;
se comenta en la memoria. TFG_MIMIC_PESOS=no vuelve a la búsqueda estándar (exactitud, sin pesos).
Prueba del 19/12 (exp_mimic_desequilibrio.py): la mejora del AUC frente a los modelos base con
pesos es pequeña (+0,00-0,01) y la búsqueda cuesta mucho más: es justo lo que se quiere medir.

Requiere en la misma carpeta: medidores.py, clasificacion_comun.py y mimiciv_clasif_base.py
"""
import clasificacion_comun as C
from mimiciv_clasif_base import cargar_mimic_mortalidad, PESOS_CLASE

if __name__ == "__main__":
    X, y, _ = cargar_mimic_mortalidad()
    if PESOS_CLASE:
        print("[OPTUNA] Pesos por clase y objetivo: AUC de la validación cruzada (scoring=roc_auc)")
        C.ejecutar_optuna(__file__, "MIMIC-IV", X, y,
                          objetivos=C.objetivos_equilibrados("roc_auc"),
                          instanciar=C.instanciar_equilibrado)
    else:
        print("[OPTUNA] Sin pesos y objetivo: exactitud de la validación cruzada")
        C.ejecutar_optuna(__file__, "MIMIC-IV", X, y)
