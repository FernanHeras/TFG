"""
embeddings_n2d.py - Preprocesado de las imágenes para clusterización: autoencoder + UMAP,
siguiendo N2D, el procedimiento que usa DeepDPM para extraer características.

Referencias
  - McConville, R., Santos-Rodriguez, R., Piechocki, R. J. y Craddock, I. "N2D: (Not Too)
    Deep Clustering via Clustering the Local Manifold of an Autoencoded Embedding".
    arXiv:1908.05968. Código: github.com/rymc/n2d
  - Ronen, Finder y Freifeld, DeepDPM (CVPR 2022), pág. 6: "For feature extraction, we
    performed the process suggested in [N2D]. All the methods used the same (and fixed)
    data embeddings as input".

Qué hace, para cada dataset (Fashion-MNIST, MNIST, USPS):
  1) Carga el dataset COMPLETO (train + test), como N2D: 70.000 / 70.000 / 9.298 imágenes.
  2) Entrena un autoencoder d-500-500-2000-10 (ReLU en las capas ocultas, embedding y salida
     lineales), Adam, error cuadrático medio, lotes de 256, 1000 épocas (valores de N2D).
  3) Pasa todas las imágenes por el codificador (10 números por imagen).
  4) Aplica UMAP: 10 dimensiones (= nº de clases), n_neighbors=20, min_dist=0, euclídea.
  5) Guarda el resultado en embeddings_n2d\\<dataset>_n2d.npz. Los scripts de clusterización
     lo leen de ahí; se hace UNA vez por dataset y lo comparten los cuatro modelos.

Medición: el entrenamiento del autoencoder y UMAP se miden por separado con los tres
medidores (CodeCarbon, Eco2AI y fórmula) y se guardan en resultados_csv\\
resultados_embeddings_n2d.csv. Es el coste del preprocesado, común a los cuatro modelos:
se informa aparte y NO se suma al de ningún modelo.

Uso (en TFG-FERNANDO, con .venv312 y el portátil enchufado; MNIST y Fashion-MNIST tardan
~2,5-4 h cada uno, USPS ~15 min):
    python embeddings_n2d.py                      todos los que falten
    python embeddings_n2d.py --datasets usps      solo uno
    python embeddings_n2d.py --forzar             rehace aunque ya existan
Si un dataset ya tiene su .npz, se salta: si se corta a media noche, al relanzar solo
hace los que falten.

Fashion-MNIST: para tener las 70.000 imágenes hace falta también fashion-mnist_test.csv
(mismo formato que el de train) en TFG-FERNANDO. Sin él se usan las 60.000 de train.
USPS: para las 9.298 imágenes hacen falta 'usps' y 'usps.t' (o .bz2), en TFG-FERNANDO o
en TFG-FERNANDO\\usps.

Necesita torch y umap-learn (pip install umap-learn).
Requiere en la misma carpeta: medidores.py, clusterizacion_comun.py,
imagen_clust_base.py, mnist_clust_base.py y usps_clust_base.py.
"""
import os
import json
import time
import argparse
from datetime import datetime

import numpy as np

import medidores as M
import clusterizacion_comun as C

# --- CONFIGURACIÓN (valores de N2D) ---
CAPAS_OCULTAS = [500, 500, 2000]
DIM_EMBEDDING = 10                    # = nº de clases en los tres datasets
EPOCAS = int(os.environ.get("TFG_N2D_EPOCAS", "1000"))
BATCH = 256
LR = 1e-3                             # Adam con sus valores por defecto (Keras, en N2D)
UMAP_PARAMS = {"n_components": DIM_EMBEDDING, "n_neighbors": 20, "min_dist": 0.0,
               "metric": "euclidean", "random_state": 0}
SEMILLA = 0
CADA_N_EPOCAS = 50                    # cada cuántas épocas se imprime el progreso

# En la prueba de ejecutar_noche.py (--prueba) se hacen 2 épocas y los ficheros llevan
# _PRUEBA, para no confundirlos con los de verdad.
if C.SUFIJO_N2D:
    EPOCAS = min(EPOCAS, 2)


def cargar_completo(nombre):
    """Dataset completo (train + test), píxeles en [0, 1]. Devuelve (etiqueta, X, y)."""
    if nombre == "fashion":
        from imagen_clust_base import cargar_fashion
        X, y = cargar_fashion(10 ** 9, incluir_test=True)
        return "Fashion-MNIST", X, y
    if nombre == "mnist":
        from mnist_clust_base import cargar_mnist
        X, y = cargar_mnist(10 ** 9)
        return "MNIST", X, y
    if nombre == "usps":
        from usps_clust_base import cargar_usps
        X, y = cargar_usps(10 ** 9)
        return "USPS", X, y
    raise ValueError(f"dataset desconocido: {nombre} (usa fashion, mnist o usps)")


def construir_autoencoder(torch, d):
    """d-500-500-2000-10 y su espejo. ReLU en las ocultas; embedding y salida lineales (N2D)."""
    nn = torch.nn
    capas = [d] + CAPAS_OCULTAS + [DIM_EMBEDDING]

    def bloque(dims):
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        return nn.Sequential(*mods[:-1])        # la última capa, sin activación

    return bloque(capas), bloque(capas[::-1])


def entrenar_autoencoder(torch, X):
    torch.manual_seed(SEMILLA)
    enc, dec = construir_autoencoder(torch, X.shape[1])
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=LR)
    perdida_f = torch.nn.MSELoss()
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    n = len(Xt)
    gen = torch.Generator().manual_seed(SEMILLA)
    t0 = time.perf_counter()
    for e in range(EPOCAS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            xb = Xt[perm[i:i + BATCH]]
            opt.zero_grad()
            perdida = perdida_f(dec(enc(xb)), xb)
            perdida.backward()
            opt.step()
        if (e + 1) % CADA_N_EPOCAS == 0 or e == 0 or e + 1 == EPOCAS:
            trans = time.perf_counter() - t0
            resto = trans / (e + 1) * (EPOCAS - e - 1)
            print(f"    época {e + 1}/{EPOCAS} | pérdida {perdida.item():.5f} | "
                  f"{trans / 60:.1f} min transcurridos | quedan ~{resto / 60:.0f} min", flush=True)
    with torch.no_grad():
        Z = enc(Xt).numpy()
    return enc, dec, Z, float(perdida.item())


def procesar(torch, umap, nombre, reg):
    etiqueta, X, y = cargar_completo(nombre)
    reg.dataset = etiqueta
    clave = C.CLAVES_N2D[etiqueta]
    destino = C.ruta_n2d(clave)
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    print(f"\n--- {etiqueta}: {X.shape[0]:,} imágenes × {X.shape[1]} píxeles ---")

    # 1) Autoencoder (medido)
    print(f"[1/2] Autoencoder d-{'-'.join(map(str, CAPAS_OCULTAS))}-{DIM_EMBEDDING}, "
          f"{EPOCAS} épocas, lotes de {BATCH}")
    run_dir = os.path.join(M.RUTA_DATOS, "emissions_logs_N2D", f"{clave}_autoencoder")
    med = M.Medidores(f"N2D_{clave}_AE", run_dir, 0).iniciar()
    enc, dec, Z, perdida = entrenar_autoencoder(torch, X)
    res_ae = med.detener()
    print(f"    Autoencoder terminado en {res_ae['tiempo'] / 60:.1f} min | pérdida final {perdida:.5f}")
    print(M.linea_carbono(res_ae))
    torch.save({"encoder": enc.state_dict(), "decoder": dec.state_dict()},
               destino.replace(".npz", "_autoencoder.pt"))
    reg.anotar("Autoencoder", 1, res_ae,
               hiperparametros={"capas": CAPAS_OCULTAS + [DIM_EMBEDDING], "epocas": EPOCAS,
                                "batch": BATCH, "lr": LR, "optimizador": "Adam", "perdida": "MSE"},
               notas=f"{X.shape[0]} imágenes; pérdida final {perdida:.5f}")

    # 2) UMAP (medido)
    print(f"[2/2] UMAP {UMAP_PARAMS}")
    run_dir = os.path.join(M.RUTA_DATOS, "emissions_logs_N2D", f"{clave}_umap")
    # (servidor, 26/12/2026: si dura menos de MIN_VENTANA_OPT_S se repite y se divide)
    med = M.Medidores(f"N2D_{clave}_UMAP", run_dir, 0).iniciar()
    n_um, U = M.repetir_hasta_ventana(lambda: umap.UMAP(**UMAP_PARAMS).fit_transform(Z), M.MIN_VENTANA_OPT_S)
    res_um = M.dividir(med.detener(), n_um)
    print(f"    UMAP terminado en {res_um['tiempo']:.1f} s" + (f" (medido sobre {n_um} ajustes y dividido)" if n_um > 1 else ""))
    print(M.linea_carbono(res_um))
    reg.anotar("UMAP", 1, res_um, hiperparametros=UMAP_PARAMS,
               notas=f"{X.shape[0]} puntos de {DIM_EMBEDDING} dimensiones"
                     + (f"; medido sobre {n_um} ajustes y dividido" if n_um > 1 else ""))

    meta = {"dataset": etiqueta, "n": int(X.shape[0]), "d_entrada": int(X.shape[1]),
            "capas": CAPAS_OCULTAS + [DIM_EMBEDDING], "epocas": EPOCAS, "batch": BATCH, "lr": LR,
            "umap": UMAP_PARAMS, "perdida_final": perdida, "fecha": datetime.now().isoformat(timespec="minutes"),
            "segundos_autoencoder": res_ae["tiempo"], "segundos_umap": res_um["tiempo"]}
    np.savez_compressed(destino, U=U.astype(np.float32), y=np.asarray(y, dtype=int),
                        meta=json.dumps(meta, ensure_ascii=False))
    print(f"    Guardado: {destino}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="usps,fashion,mnist",
                    help="lista separada por comas: fashion, mnist, usps")
    ap.add_argument("--forzar", action="store_true", help="rehacer aunque ya exista el .npz")
    args = ap.parse_args()

    try:
        import torch
        import umap
    except Exception as e:
        raise SystemExit(f"Falta una librería ({type(e).__name__}: {e}). "
                         "Necesita torch y umap-learn en .venv312 (pip install umap-learn).")

    print("=" * 80)
    print(" PREPROCESADO N2D: AUTOENCODER + UMAP (una vez por dataset)")
    print("=" * 80)
    M.resumen_configuracion()
    print(f"torch {torch.__version__} | hilos: {torch.get_num_threads()} | épocas: {EPOCAS}"
          + ("  (MODO PRUEBA)" if C.SUFIJO_N2D else ""))

    pendientes = []
    for nombre in [s.strip().lower() for s in args.datasets.split(",") if s.strip()]:
        etiqueta = {"fashion": "Fashion-MNIST", "mnist": "MNIST", "usps": "USPS"}.get(nombre)
        if etiqueta is None:
            raise SystemExit(f"Dataset desconocido: {nombre} (usa fashion, mnist o usps)")
        destino = C.ruta_n2d(C.CLAVES_N2D[etiqueta])
        if os.path.exists(destino) and not args.forzar:
            print(f"  {etiqueta}: ya existe {destino}, se salta (usa --forzar para rehacerlo)")
        else:
            pendientes.append(nombre)
    if not pendientes:
        print("Nada que hacer.")
        return

    reg = M.RegistroResultados(__file__, "Imágenes", "Preprocesado", "N2D")
    M.calentar()
    t0 = time.perf_counter()
    for nombre in pendientes:
        procesar(torch, umap, nombre, reg)
    print(f"\nPreprocesado terminado en {(time.perf_counter() - t0) / 3600:.2f} h. Costes en: {reg.path}")


if __name__ == "__main__":
    main()
