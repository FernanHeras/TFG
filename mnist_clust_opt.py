"""
Clusterización de imágenes MNIST - MODELOS OPTIMIZADOS CON OPTUNA.

Nuevo (06/12/2026). Mismo diseño que imagen_clust_opt.py: búsqueda de Optuna
(N_TRIALS pruebas, máxima silueta, con las mismas restricciones) dentro de la
ventana medida; reajuste y métricas (NMI, ARI y ACC) fuera.

Requiere en la misma carpeta: medidores.py, clusterizacion_comun.py y mnist_clust_base.py

Por defecto usa los embeddings N2D de embeddings_n2d.py (ejecutarlo antes);
con TFG_ENTRADA=pixeles, los píxeles.
"""
import clusterizacion_comun as C
from mnist_clust_base import cargar_mnist, N_MUESTRAS, N_POOL, K_BASE, K_RANGO

if __name__ == "__main__":
    X_pool, y_pool = C.datos_imagen("MNIST", cargar_mnist, N_POOL)
    C.ejecutar(__file__, "MNIST", X_pool, N_MUESTRAS, optimizado=True,
               k_base=K_BASE, k_rango=K_RANGO, prefijo="MNIST_Cluster_Opt", y_pool=y_pool)
