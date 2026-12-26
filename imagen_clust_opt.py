"""
Clusterización de imágenes Fashion-MNIST - MODELOS OPTIMIZADOS CON OPTUNA.

Revisión 21/11/2026 (además de lo indicado en imagen_clust_base.py):
  - Búsqueda con Optuna (N_TRIALS pruebas, máxima silueta) DENTRO de la ventana
    medida en cada run. Antes: rejilla única, fuera de la medición.
  - Reajuste con los mejores parámetros fuera de la ventana.
  - El rango de eps de DBSCAN se calcula a partir de las distancias reales de los
    datos, en vez de una lista fija (10, 14, 18, 22) pensada a ojo.

Revisión 06/12/2026: se informan NMI, ARI y ACC (DeepDPM). La búsqueda sigue
maximizando la silueta, que no usa las etiquetas.

Requiere en la misma carpeta: medidores.py, clusterizacion_comun.py e imagen_clust_base.py

Por defecto usa los embeddings N2D de embeddings_n2d.py (ejecutarlo antes);
con TFG_ENTRADA=pixeles, los píxeles.
"""
import clusterizacion_comun as C
from imagen_clust_base import cargar_fashion, N_MUESTRAS, N_POOL, K_BASE, K_RANGO

if __name__ == "__main__":
    X_pool, y_pool = C.datos_imagen("Fashion-MNIST", cargar_fashion, N_POOL)
    C.ejecutar(__file__, "Fashion-MNIST", X_pool, N_MUESTRAS, optimizado=True,
               k_base=K_BASE, k_rango=K_RANGO, prefijo="Fashion_Cluster_Opt", y_pool=y_pool)
