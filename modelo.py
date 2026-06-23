"""
=============================================================
  INFERENCE v7_1 — Genera submission con columna ID
  Carga los modelos y metadata ya entrenados (v7) y
  produce submission_v7_1.csv con formato: ID,attackType
=============================================================
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURACIÓN — ajusta estas rutas
# ─────────────────────────────────────────────
TEST_PATH   = r"c:\Users\jegat\Desktop\trabajos\MTI_test.csv"
MODEL_DIR   = r"c:\Users\jegat\Desktop\trabajos\IA Kaggle\models_v7"
OUTPUT_DIR  = r"c:\Users\jegat\Desktop\trabajos\IA Kaggle"
META_PATH   = os.path.join(MODEL_DIR, "meta_v7.pkl")
SUBMISSION  = os.path.join(OUTPUT_DIR, "submission_v7_1.csv")
N_FOLDS     = 5

# ─────────────────────────────────────────────
# HELPERS (mismos que pipeline_v7.py)
# ─────────────────────────────────────────────
def parse_bytes(val):
    if pd.isna(val): return np.nan
    if isinstance(val, (int, float)): return float(val)
    val = str(val).strip().upper()
    for s, m in [('T',1e12),('G',1e9),('M',1e6),('K',1e3)]:
        if val.endswith(s):
            try: return float(val[:-1].strip()) * m
            except: return np.nan
    try: return float(val)
    except: return np.nan

def parse_ip(series):
    def _parse(ip):
        ip = str(ip).strip()
        parts = ip.split('.')
        if len(parts) == 4:
            try: return int(parts[0]), int(parts[3])
            except: return -1, -1
        return -1, -1
    oct1, oct4 = zip(*series.map(_parse))
    return list(oct1), list(oct4)

def apply_thresholds(probs, thresholds):
    p = probs.copy()
    for i, t in enumerate(thresholds):
        p[:, i] *= (1 / t)
    return p.argmax(axis=1)

def feature_engineering_test(df, encoders):
    """Aplica el mismo feature engineering que en el pipeline, usando encoders ya ajustados."""
    d = df.copy()

    # Bytes
    d["Bytes_num"] = d["Bytes"].apply(parse_bytes)

    # Derivadas
    d["bytes_per_packet"] = d["Bytes_num"] / (d["Packets"] + 1)

    eps = 1e-6
    d["pkts_per_sec"]      = d["Packets"]   / (d["Duration"] + eps)
    d["bytes_per_sec"]     = d["Bytes_num"] / (d["Duration"] + eps)
    d["log_pkts_per_sec"]  = np.log1p(d["pkts_per_sec"])
    d["log_bytes_per_sec"] = np.log1p(d["bytes_per_sec"])
    d["log_bytes"]         = np.log1p(d["Bytes_num"].clip(lower=0))
    d["log_packets"]       = np.log1p(d["Packets"].clip(lower=0))

    # Flags booleanas
    d["is_zero_duration"]  = (d["Duration"] == 0).astype("int8")
    d["is_single_packet"]  = (d["Packets"] == 1).astype("int8")
    d["dst_pt_is_zero"]    = (d["Dst Pt"] == 0).astype("int8")
    d["same_port"]         = (d["Src Pt"] == d["Dst Pt"]).astype("int8")
    d["is_icmp_size"]      = ((d["bytes_per_packet"] >= 20) & (d["bytes_per_packet"] <= 100)).astype("int8")
    d["port_diff"]         = (d["Dst Pt"] - d["Src Pt"]).clip(-65535, 65535)
    d["is_low_dstpt"]      = (d["Dst Pt"] < 1024).astype("int8")
    d["is_low_srcpt"]      = (d["Src Pt"] < 1024).astype("int8")
    d["tos_valid"]         = ((d["Tos"] >= 0) & (d["Tos"] <= 64)).astype("int8")

    known_ports = {21, 22, 23, 25, 53, 80, 110, 143, 443, 445, 3389, 8080}
    d["dst_pt_known"] = d["Dst Pt"].isin(known_ports).astype("int8")

    # IPs
    for col_base, col_in in [("src_ip", "Src IP Addr"), ("dst_ip", "Dst IP Addr")]:
        o1, o4 = parse_ip(d[col_in])
        d[col_base + "_oct1"] = o1
        d[col_base + "_oct4"] = o4

    # Encoders categóricos (transform sin fit)
    cat_cols = ["Proto", "Flags", "Src IP Addr", "Dst IP Addr"]
    for col in cat_cols:
        if col not in d.columns or col not in encoders:
            continue
        le = encoders[col]
        known = set(le.classes_)
        d[col] = d[col].astype(str).fillna("UNK").apply(
            lambda x: x if x in known else le.classes_[0]
        )
        d[col] = le.transform(d[col])

    return d

# ─────────────────────────────────────────────
# PASO 1: Cargar metadata y modelos
# ─────────────────────────────────────────────
print("=" * 65)
print("  INFERENCE v7_1 — con columna ID")
print("=" * 65)

print(f"\n  Cargando metadata desde: {META_PATH}")
with open(META_PATH, "rb") as f:
    meta = pickle.load(f)

encoders       = meta["encoders"]
le_target      = meta["le_target"]
FEATURES       = meta["features"]
best_thresholds = meta["thresholds"]

print(f"  Clases: {list(le_target.classes_)}")
print(f"  Features: {len(FEATURES)}")
print(f"  Thresholds: {[f'{t:.2f}' for t in best_thresholds]}")

print(f"\n  Cargando {N_FOLDS} modelos...")
models = []
for fold in range(1, N_FOLDS + 1):
    mpath = os.path.join(MODEL_DIR, f"model_fold{fold}.pkl")
    with open(mpath, "rb") as f:
        model = pickle.load(f)
    models.append(model)
    print(f"    Fold {fold} cargado ✓")

# ─────────────────────────────────────────────
# PASO 2: Cargar test y extraer IDs
# ─────────────────────────────────────────────
print(f"\n  Cargando test: {TEST_PATH}")

dtype_hints = {
    "Duration": "float32",
    "Src Pt":   "int32",
    "Dst Pt":   "float32",
    "Packets":  "int32",
    "Tos":      "int16",
}
test = pd.read_csv(TEST_PATH, low_memory=False, dtype=dtype_hints)
print(f"  Test shape: {test.shape}")
print(f"  Columnas: {list(test.columns[:8])}...")

# Extraer o construir IDs
if "ID" in test.columns:
    ids = test["ID"].values
    print(f"  ✓ Columna ID encontrada en test")
else:
    ids = np.arange(len(test))
    print(f"  ⚠ Columna ID no encontrada — usando índice 0..{len(test)-1}")

# ─────────────────────────────────────────────
# PASO 3: Feature Engineering
# ─────────────────────────────────────────────
print("\n  Aplicando feature engineering...")
test_fe = feature_engineering_test(test, encoders)

# Verificar features disponibles
missing = [f for f in FEATURES if f not in test_fe.columns]
if missing:
    print(f"  ⚠ Features faltantes: {missing}")
    FEATURES = [f for f in FEATURES if f in test_fe.columns]

X_test = test_fe[FEATURES].values
print(f"  X_test shape: {X_test.shape}")

# ─────────────────────────────────────────────
# PASO 4: Inferencia (promedio de folds)
# ─────────────────────────────────────────────
print("\n  Ejecutando inferencia...")
test_preds = np.zeros((len(X_test), 5))
for fold, model in enumerate(models, 1):
    probs = model.predict(X_test)
    test_preds += probs / N_FOLDS
    print(f"    Fold {fold} ✓")

# ─────────────────────────────────────────────
# PASO 5: Aplicar thresholds y decodificar
# ─────────────────────────────────────────────
test_pred_tuned = apply_thresholds(test_preds, best_thresholds)
test_labels     = le_target.inverse_transform(test_pred_tuned)

# ─────────────────────────────────────────────
# PASO 6: Guardar submission CON ID
# ─────────────────────────────────────────────
submission = pd.DataFrame({
    "ID":         ids,
    "attackType": test_labels
})
submission.to_csv(SUBMISSION, index=False)

print(f"\n  ✓ Submission guardada: {SUBMISSION}")
print(f"  Shape: {submission.shape}")
print(f"\n  Primeras filas:")
print(submission.head(10).to_string(index=False))

print(f"\n  Distribución en TEST:")
print(pd.Series(test_labels).value_counts().to_string())

print("\n" + "=" * 65)
print("  LISTO — submission_v7_1.csv con ID,attackType")
print("=" * 65)