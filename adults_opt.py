"""
Adults (Census Income) - MODELOS OPTIMIZADOS CON OPTUNA. Convertido el 22/11/2026
desde adults.ipynb (celda 1). Los objetivos de Optuna de Adults son algo distintos
de los de Digits y Breast Cancer (sin min_samples_split en RF, SVM con gamma='scale'
y validación cruzada de 2 particiones, MLP sin alpha), y se copian tal cual.
Requiere en la misma carpeta: medidores.py, clasificacion_comun.py y adults_base.py
"""
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

import clasificacion_comun as C
from adults_base import load_adult_dataset


# --- OBJETIVOS DE OPTUNA (copiados de adults.ipynb) ---
def objective_dt(trial, X_tr, y_tr):
    max_depth = trial.suggest_int('max_depth', 2, 30)
    min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
    criterion = trial.suggest_categorical('criterion', ['gini', 'entropy'])
    model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, criterion=criterion, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_rf(trial, X_tr, y_tr):
    n_estimators = trial.suggest_int('n_estimators', 10, 250)
    max_depth = trial.suggest_int('max_depth', 5, 40)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1, random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def objective_svm(trial, X_tr, y_tr):
    c = trial.suggest_float('C', 0.1, 10.0, log=True)
    kernel = trial.suggest_categorical('kernel', ['rbf', 'linear'])
    model = SVC(C=c, kernel=kernel, gamma='scale', random_state=42)
    return cross_val_score(model, X_tr, y_tr, cv=2).mean()


def objective_mlp(trial, X_tr, y_tr):
    hidden_layer_size = trial.suggest_int('hidden_layer_size', 50, 400, step=50)
    lr_init = trial.suggest_float('learning_rate_init', 1e-4, 1e-1, log=True)
    model = MLPClassifier(hidden_layer_sizes=(hidden_layer_size,), learning_rate_init=lr_init, solver='adam', max_iter=300, random_state=42, early_stopping=True)
    return cross_val_score(model, X_tr, y_tr, cv=3).mean()


def instanciar_mejor_modelo(nombre, best_params):
    if nombre == 'DT':
        return DecisionTreeClassifier(**best_params, random_state=42)
    elif nombre == 'RF':
        return RandomForestClassifier(**best_params, n_jobs=-1, random_state=42)
    elif nombre == 'SVM':
        return SVC(**best_params, gamma='scale', random_state=42)
    elif nombre == 'MLP':
        params = best_params.copy()
        hidden_size = params.pop('hidden_layer_size')
        return MLPClassifier(hidden_layer_sizes=(hidden_size,), **params, solver='adam', max_iter=300, random_state=42, early_stopping=True)


if __name__ == "__main__":
    X, y = load_adult_dataset()
    C.ejecutar_optuna(__file__, "Adults",
                      X, y, objetivos={"DT": objective_dt, "RF": objective_rf, "SVM": objective_svm, "MLP": objective_mlp},
                      instanciar=instanciar_mejor_modelo)
