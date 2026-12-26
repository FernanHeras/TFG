# Scripts del TFG: consumo energético y emisiones de CO₂ de modelos de aprendizaje automático

**Autor:** Fernando Heras · **Tutora:** María Dolores Rodríguez Moreno

Cada script entrena varios modelos sobre un conjunto de datos, con hiperparámetros fijos
(`_base.py`) o buscándolos con Optuna (`_opt.py`, 10 pruebas). Hace 10 ejecuciones por modelo y
mide el tiempo, la energía (kWh) y las emisiones (g de CO₂) con tres herramientas a la vez:
**CodeCarbon**, **Eco2AI** y una **fórmula** al estilo de Green Algorithms (TDP × uso de CPU + RAM).

## Scripts por conjunto de datos

| Tarea | Conjuntos de datos y scripts | Modelos | Métricas |
| --- | --- | --- | --- |
| Clasificación | Breast Cancer (`breast_cancer_*`), Digits (`digits_*`), Adults (`adults_*`), vino blanco y tinto (`vino_blanco_*`, `vino_tinto_*`), Fashion-MNIST (`imagen_clasif_*`), MIMIC-IV (`mimiciv_clasif_*`) | Árbol de decisión, Random Forest, SVM, MLP | Exactitud, F1 y AUC (solo binarios) |
| Clusterización | Fashion-MNIST (`imagen_clust_*`), MNIST (`mnist_clust_*`), USPS (`usps_clust_*`), sobre embeddings N2D | K-Means, DBSCAN, Agglomerative, GMM | NMI, ARI, ACC |
| Series temporales | Sunspots (`sunspots_*`), Mauna Loa (`maunaloa_*`), serie sintética (`sintetico_*`) | ARIMA, LSTM, Transformer, TFT, NeuralProphet | RMSE, MAE, MAPE, R² |

Ficheros comunes que usan los scripts anteriores:

- `medidores.py`: los tres medidores y el registro de resultados en CSV.
- `clasificacion_comun.py` y `clusterizacion_comun.py`: bucles comunes de cada tarea.
- `embeddings_n2d.py`: calcula los embeddings N2D (autoencoder + UMAP). Hay que ejecutarlo antes que los scripts de clusterización.
- `vinos_datos.py`: carga de los dos conjuntos de vino.

## Ejecución

Todos los ficheros tienen que estar en la misma carpeta. Los datos se buscan en `RUTA_DATOS`
(en `medidores.py`) o en la carpeta que indique la variable de entorno `TFG_RUTA_DATOS`. Los
resultados se guardan en `resultados_csv/`.

```
python breast_cancer_base.py
```

Librerías: Python 3.12 con scikit-learn 1.9.1, Optuna 5.0.0, CodeCarbon 3.3.1, Eco2AI 0.3.12 y
pandas 2.3.3 (Eco2AI no funciona con pandas 3). Las series temporales y N2D necesitan también
torch 2.14.1, statsmodels 0.15.0, NeuralProphet 0.4.2, pytorch-forecasting 1.8.0 y umap-learn 0.6.0.

## Datos (no incluidos)

- Breast Cancer y Digits vienen con scikit-learn; Sunspots y Mauna Loa, con statsmodels; MNIST se descarga de OpenML.
- Adults y Wine Quality: UCI Machine Learning Repository. Fashion-MNIST: Zalando Research (CSV). USPS: Hull (1994), en formato LIBSVM.
- **MIMIC-IV no se incluye ni puede publicarse** (acuerdo de uso de PhysioNet). Con acceso a MIMIC-IV 2.2, `mimiciv_clasif_base.py` construye la cohorte.

Referencias: DeepDPM (Ronen, Finder y Freifeld, CVPR 2022) y N2D (McConville et al., ICPR 2020)
para la clusterización; Gao et al. (2024), *Renal Failure* 46(1), 2316267, para MIMIC-IV.
