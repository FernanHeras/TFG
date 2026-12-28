# Scripts del TFG: consumo energético y emisiones de CO₂ de modelos de aprendizaje automático

**Autor:** Fernando Heras 

Cada script entrena varios modelos sobre un conjunto de datos, con hiperparámetros fijos
(`_base.py`) o buscándolos con Optuna (`_opt.py`, 15 pruebas). Hace 15 ejecuciones por modelo y
mide el tiempo, la energía (kWh) y las emisiones (g de CO₂) con tres herramientas a la vez:
**CodeCarbon**, **Eco2AI** y una **fórmula** al estilo de Green Algorithms (TDP × uso de CPU + RAM).

## Scripts por conjunto de datos

| Tarea | Conjuntos de datos y scripts | Modelos | Métricas |
| --- | --- | --- | --- |
| Clasificación | Breast Cancer (`breast_cancer_*`), Digits (`digits_*`), Adults (`adults_*`), vino blanco y tinto (`vino_blanco_*`, `vino_tinto_*`), Fashion-MNIST (`imagen_clasif_*`), MIMIC-IV (`mimiciv_clasif_*`) | Árbol de decisión, Random Forest, SVM, MLP | Exactitud (entrenamiento y prueba), F1 y AUC (solo para los que son binarios) en prueba |
| Clusterización | Fashion-MNIST (`imagen_clust_*`), MNIST (`mnist_clust_*`), USPS (`usps_clust_*`), sobre embeddings N2D | K-Means, DBSCAN, Agglomerative, GMM | NMI, ARI, ACC |
| Series temporales | Sunspots (`sunspots_*`), Mauna Loa (`maunaloa_*`), serie sintética (`sintetico_*`), hospital Guadalajara (pendiente) | ARIMA, LSTM, Transformer, TFT, NeuralProphet | RMSE, MAE, MAPE, R² |

Ficheros comunes que usan los scripts anteriores:

- `medidores.py`: los tres medidores y el registro de resultados en CSV.
- `clasificacion_comun.py` y `clusterizacion_comun.py`: bucles comunes de cada tarea.
- `embeddings_n2d.py`: calcula los embeddings N2D (autoencoder + UMAP). Hay que ejecutarlo antes que los scripts de clusterización. Se usa para los datasets de clusterización.
- `vinos_datos.py`: carga de los dos conjuntos de vino.

## Ejecución

Todos los ficheros tienen que estar en la misma carpeta. Los datos se buscan en `RUTA_DATOS`
(en `medidores.py`) o en la carpeta que indique la variable de entorno `TFG_RUTA_DATOS`. Los
resultados se guardan en `resultados_csv/`.

```
python breast_cancer_base.py
```

Librerías utilizadas: Python 3.12 con scikit-learn 1.9.1, Optuna 5.0.0, CodeCarbon 3.3.1, Eco2AI 0.3.12 y
pandas 2.3.3 (Eco2AI no funciona con pandas 3). Las series temporales y N2D necesitan también
torch 2.14.1, statsmodels 0.15.0, NeuralProphet 0.4.2, pytorch-forecasting 1.8.0 y umap-learn 0.6.0.

## Datos (no incluidos)

- Breast Cancer y Digits vienen con scikit-learn; Sunspots y Mauna Loa, con statsmodels; MNIST se descarga de OpenML.
- Adults y Wine Quality: UCI Machine Learning Repository. Fashion-MNIST: Zalando Research (CSV). USPS: Hull (1994), en formato LIBSVM.

## Referencias

**Clusterización**

- Ronen, M., Finder, S. E. y Freifeld, O. (2022). DeepDPM: Deep clustering with an unknown number of clusters. En *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 9851–9860. https://doi.org/10.1109/CVPR52688.2022.00963 — referencia principal: métodos (K-Means, GMM, DBSCAN), entrada N2D y métricas NMI, ARI y ACC en Fashion-MNIST, MNIST y USPS.
- McConville, R., Santos-Rodríguez, R., Piechocki, R. J. y Craddock, I. (2021). N2D: (Not too) deep clustering via clustering the local manifold of an autoencoded embedding. En *2020 25th International Conference on Pattern Recognition (ICPR)*, Milán. https://arxiv.org/abs/1908.05968 — embeddings N2D (autoencoder + UMAP).
- Yang, X., Deng, C., Zheng, F., Yan, J. y Liu, W. (2019). Deep spectral clustering using dual autoencoder network. En *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 4066–4075. https://doi.org/10.1109/CVPR.2019.00419 — compara, entre otros, K-Means y un método aglomerativo (AC-GDL) en Fashion-MNIST, con NMI y ACC.
- McInnes, L., Healy, J. y Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. https://arxiv.org/abs/1802.03426
- Hubert, L. y Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218. https://doi.org/10.1007/BF01908075 — índice ARI.

**MIMIC-IV**

- Gao, T., Nong, Z., Luo, Y., Mo, M., Chen, Z., Yang, Z. y Pan, L. (2024). Machine learning-based prediction of in-hospital mortality for critically ill patients with sepsis-associated acute kidney injury. *Renal Failure*, 46(1), 2316267. https://doi.org/10.1080/0886022X.2024.2316267 — referencia de la tarea: mortalidad hospitalaria en UCI con AKI.
- Johnson, A. E. W., Bulgarelli, L., Shen, L., Gayles, A., Shammout, A., Horng, S., Pollard, T. J., Hao, S., Moody, B., Gow, B., Lehman, L. H., Celi, L. A. y Mark, R. G. (2023). MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*, 10, 1. https://doi.org/10.1038/s41597-022-01899-x
- KDIGO Acute Kidney Injury Work Group (2012). KDIGO clinical practice guideline for acute kidney injury. *Kidney International Supplements*, 2(1), 1–138. — criterio de diuresis.

**Conjuntos de imágenes**

- LeCun, Y., Bottou, L., Bengio, Y. y Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324. https://doi.org/10.1109/5.726791 — MNIST.
- Xiao, H., Rasul, K. y Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. https://arxiv.org/abs/1708.07747
- Hull, J. J. (1994). A database for handwritten text recognition research. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 16(5), 550–554. https://doi.org/10.1109/34.291440 — USPS.
