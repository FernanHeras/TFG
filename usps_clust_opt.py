"""
Clusterización de imágenes USPS - MODELOS OPTIMIZADOS CON OPTUNA.

Nuevo (06/12/2026). Mismo diseño que imagen_clust_opt.py: búsqueda de Optuna
(N_TRIALS pruebas, máxima silueta, con las mismas restricciones) dentro de la
ventana medida; reajuste y métricas (NMI, ARI y ACC) fuera.

Requiere en la misma carpeta: medidores.py, clusterizacion_comun.py y usps_clust_base.py

Por defecto usa los embeddings N2D de embeddings_n2d.py (ejecutarlo antes);
con TFG_ENTRADA=pixeles, los píxeles.
"""
import clusterizacion_comun as C
from usps_clust_base import cargar_usps, N_MUESTRAS, N_POOL, K_BASE, K_RANGO

if __name__ == "__main__":
    X_pool, y_pool = C.datos_imagen("USPS", cargar_usps, N_POOL)
    C.ejecutar(__file__, "USPS", X_pool, N_MUESTRAS, optimizado=True,
               k_base=K_BASE, k_rango=K_RANGO, prefijo="USPS_Cluster_Opt", y_pool=y_pool)
