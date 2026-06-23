
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

"""
=============================================================
  EDA VISUAL - Detección de Intrusos (IDS)
  Genera:
    - Box plots por clase para cada feature
    - Heatmap de correlaciones
    - Distribución del target
    - Valores imposibles / checks de calidad
    - Medianas por clase (separabilidad)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────
TRAIN_PATH  = r"c:\Users\jegat\Desktop\trabajos\MTI_train.csv"
TEST_PATH   = r"c:\Users\jegat\Desktop\trabajos\MTI_test.csv"
OUTPUT_DIR  = r"c:\Users\jegat\Desktop\trabajos\eda_plots"
SAMPLE_ROWS = None

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    '---':        '#378ADD',
    'dos':        '#D85A30',
    'portScan':   '#1D9E75',
    'pingScan':   '#BA7517',
    'bruteForce': '#D4537E',
}
CLASS_ORDER = ['---', 'dos', 'portScan', 'pingScan', 'bruteForce']

plt.rcParams.update({
    'figure.dpi': 150,
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'axes.labelsize': 11,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
})

# ─────────────────────────────────────────────
# HELPERS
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

def save(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  Guardado: {path}")

# ─────────────────────────────────────────────
# CARGA
# ─────────────────────────────────────────────
print("=" * 65)
print("  CARGANDO DATOS...")
print("=" * 65)

dtype_hints = {
    "Duration": "float32", "Src Pt": "int32",
    "Dst Pt": "float32", "Packets": "int32",
    "Flows": "int32", "Tos": "int8",
}
train = pd.read_csv(TRAIN_PATH, nrows=SAMPLE_ROWS, low_memory=False, dtype=dtype_hints)
test  = pd.read_csv(TEST_PATH,  nrows=SAMPLE_ROWS, low_memory=False, dtype=dtype_hints)

print(f"  Train: {train.shape[0]:,} filas x {train.shape[1]} columnas")
print(f"  Test:  {test.shape[0]:,} filas x {test.shape[1]} columnas")

# Feature engineering básico
train["Bytes_num"]     = train["Bytes"].apply(parse_bytes)
train["bytes_per_pkt"] = train["Bytes_num"] / (train["Packets"] + 1)
train["pkts_per_sec"]  = train["Packets"]   / (train["Duration"] + 1e-6)
train["bytes_per_sec"] = train["Bytes_num"] / (train["Duration"] + 1e-6)

# Clip para que los plots no exploten
P999 = train["pkts_per_sec"].quantile(0.999)
train["pkts_per_sec_clip"]  = train["pkts_per_sec"].clip(upper=P999)
train["bytes_per_sec_clip"] = train["bytes_per_sec"].clip(upper=train["bytes_per_sec"].quantile(0.999))

# Asegurar orden de clases
existing = [c for c in CLASS_ORDER if c in train["attackType"].unique()]

# ═══════════════════════════════════════════════════════════════
# FIGURA 1 — DISTRIBUCIÓN DEL TARGET
# ═══════════════════════════════════════════════════════════════
print("\n[1/7] Distribución del target...")

vc  = train["attackType"].value_counts()
pct = vc / vc.sum() * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Distribución del target — attackType", fontsize=14, fontweight='bold', y=1.01)

# Barras
colors = [PALETTE.get(c, '#888') for c in vc.index]
bars = axes[0].barh(vc.index, vc.values, color=colors, edgecolor='white', linewidth=0.5)
axes[0].set_xlabel("Cantidad de filas")
axes[0].set_title("Conteo por clase")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
for bar, val, p in zip(bars, vc.values, pct):
    axes[0].text(bar.get_width() + vc.max()*0.01, bar.get_y() + bar.get_height()/2,
                 f'{val:,}  ({p:.2f}%)', va='center', fontsize=9)

# Pie (escala log para ver clases raras)
axes[1].set_title("Proporción (nota: clases raras casi invisibles en pie)")
wedges, texts, autotexts = axes[1].pie(
    vc.values, labels=vc.index, colors=colors,
    autopct='%1.2f%%', startangle=90,
    wedgeprops={'edgecolor': 'white', 'linewidth': 1}
)
for at in autotexts:
    at.set_fontsize(8)

plt.tight_layout()
save(fig, "01_distribucion_target.png")

# ═══════════════════════════════════════════════════════════════
# FIGURA 2 — BOX PLOTS POR CLASE (múltiples features)
# ═══════════════════════════════════════════════════════════════
print("[2/7] Box plots por clase...")

BOX_FEATURES = [
    ("Duration",        "Duration (seg)",        False),
    ("Packets",         "Packets",                True),
    ("Bytes_num",       "Bytes (bytes)",          True),
    ("bytes_per_pkt",   "Bytes por paquete",      True),
    ("pkts_per_sec_clip", "pkts/seg (clip P99.9)", True),
    ("bytes_per_sec_clip","bytes/seg (clip P99.9)", True),
    ("Dst Pt",          "Dst Port",               False),
    ("Tos",             "Tos",                    False),
]

available_box = [(col, label, use_log) for col, label, use_log in BOX_FEATURES if col in train.columns]
n_feats = len(available_box)
ncols = 2
nrows = (n_feats + 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 4))
axes = axes.flatten()
fig.suptitle("Box plots por clase — todas las features numéricas", fontsize=14, fontweight='bold')

for idx, (col, label, use_log) in enumerate(available_box):
    ax = axes[idx]
    data_by_class = []
    labels_cls = []
    colors_cls = []

    for cls in existing:
        sub = train.loc[train["attackType"] == cls, col].dropna()
        if use_log:
            sub = np.log1p(sub.clip(lower=0))
        data_by_class.append(sub.values)
        labels_cls.append(cls)
        colors_cls.append(PALETTE.get(cls, '#888'))

    bp = ax.boxplot(
        data_by_class,
        patch_artist=True,
        notch=False,
        vert=True,
        widths=0.55,
        showfliers=True,
        flierprops=dict(marker='.', markersize=1.5, alpha=0.2, linestyle='none'),
        medianprops=dict(color='white', linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.5),
        boxprops=dict(linewidth=1.2),
    )

    for patch, color in zip(bp['boxes'], colors_cls):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticklabels(labels_cls, rotation=20, ha='right')
    ax.set_title(label)
    if use_log:
        ax.set_ylabel("log1p(valor)")
        ax.text(0.02, 0.97, "escala log", transform=ax.transAxes,
                fontsize=8, color='gray', va='top')
    else:
        ax.set_ylabel("valor")

# Ocultar axes vacíos
for j in range(len(available_box), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
save(fig, "02_boxplots_por_clase.png")

# ═══════════════════════════════════════════════════════════════
# FIGURA 3 — BOX PLOTS OUTLIERS EXTREMOS (pkts_per_sec sin clip)
# ═══════════════════════════════════════════════════════════════
print("[3/7] Box plots outliers extremos (pkts/sec sin clip)...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("pkts/seg — comparación con y sin clipping (P99.9)", fontsize=13, fontweight='bold')

for ax, col, title in [
    (axes[0], "pkts_per_sec",      "SIN clip (valores artificialmente altos)"),
    (axes[1], "pkts_per_sec_clip", "CON clip al P99.9"),
]:
    data_by_class = []
    colors_cls = []
    labels_cls = []
    for cls in existing:
        sub = train.loc[train["attackType"] == cls, col].dropna()
        data_by_class.append(np.log1p(sub.clip(lower=0)).values)
        colors_cls.append(PALETTE.get(cls, '#888'))
        labels_cls.append(cls)

    bp = ax.boxplot(
        data_by_class, patch_artist=True, notch=False, widths=0.55,
        showfliers=True,
        flierprops=dict(marker='.', markersize=1.5, alpha=0.15, linestyle='none'),
        medianprops=dict(color='white', linewidth=2),
    )
    for patch, color in zip(bp['boxes'], colors_cls):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_xticklabels(labels_cls, rotation=20, ha='right')
    ax.set_title(title)
    ax.set_ylabel("log1p(pkts/seg)")

plt.tight_layout()
save(fig, "03_boxplot_pkts_per_sec_clip_vs_noclip.png")

# ═══════════════════════════════════════════════════════════════
# FIGURA 4 — HEATMAP DE CORRELACIONES
# ═══════════════════════════════════════════════════════════════
print("[4/7] Heatmap de correlaciones...")

HEAT_COLS = [c for c in ["Duration", "Packets", "Bytes_num", "bytes_per_pkt",
                          "pkts_per_sec_clip", "bytes_per_sec_clip", "Dst Pt", "Src Pt", "Tos", "Flows"]
             if c in train.columns]

corr = train[HEAT_COLS].corr()

fig, ax = plt.subplots(figsize=(12, 10))
fig.suptitle("Heatmap de correlaciones — features numéricas", fontsize=14, fontweight='bold')

norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
im = ax.imshow(corr.values, cmap='RdBu_r', norm=norm, aspect='auto')

ax.set_xticks(range(len(HEAT_COLS)))
ax.set_yticks(range(len(HEAT_COLS)))
labels_short = [c.replace("_clip","").replace("bytes_per_sec","byt/sec").replace("pkts_per_sec","pkt/sec")
                .replace("bytes_per_pkt","byt/pkt").replace("Bytes_num","Bytes") for c in HEAT_COLS]
ax.set_xticklabels(labels_short, rotation=40, ha='right', fontsize=10)
ax.set_yticklabels(labels_short, fontsize=10)

for i in range(len(HEAT_COLS)):
    for j in range(len(HEAT_COLS)):
        val = corr.values[i, j]
        color = 'white' if abs(val) > 0.5 else 'black'
        ax.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=8, color=color)

plt.colorbar(im, ax=ax, label='Correlación de Pearson', shrink=0.8)
ax.set_title("Valores en [-1, 1] — rojo=positivo, azul=negativo", fontsize=11, pad=8)

plt.tight_layout()
save(fig, "04_heatmap_correlaciones.png")

# ═══════════════════════════════════════════════════════════════
# FIGURA 5 — MEDIANAS POR CLASE (separabilidad)
# ═══════════════════════════════════════════════════════════════
print("[5/7] Medianas por clase...")

SEP_FEATS = [c for c in ["Duration", "Packets", "Bytes_num", "bytes_per_pkt",
                          "pkts_per_sec_clip", "Dst Pt"] if c in train.columns]

medians = train.groupby("attackType")[SEP_FEATS].median()
medians = medians.reindex([c for c in existing if c in medians.index])

n = len(SEP_FEATS)
ncols = 3
nrows = (n + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 4))
axes = axes.flatten()
fig.suptitle("Mediana por clase — separabilidad de features", fontsize=14, fontweight='bold')

for idx, feat in enumerate(SEP_FEATS):
    ax = axes[idx]
    vals = medians[feat]
    colors_bar = [PALETTE.get(c, '#888') for c in vals.index]
    bars = ax.bar(vals.index, vals.values, color=colors_bar, edgecolor='white', linewidth=0.5)
    ax.set_title(feat)
    ax.set_xticklabels(vals.index, rotation=25, ha='right')
    ax.set_ylabel("Mediana")
    for bar, val in zip(bars, vals.values):
        fmt = f'{val:.2f}' if val < 1e3 else f'{val/1e3:.1f}K' if val < 1e6 else f'{val/1e6:.1f}M'
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                fmt, ha='center', va='bottom', fontsize=8)

for j in range(len(SEP_FEATS), len(axes)):
    axes[j].set_visible(False)

legend_patches = [mpatches.Patch(color=PALETTE[c], label=c) for c in existing if c in PALETTE]
fig.legend(handles=legend_patches, loc='lower right', ncol=len(existing), fontsize=9,
           frameon=True, bbox_to_anchor=(0.99, 0.01))

plt.tight_layout()
save(fig, "05_medianas_por_clase.png")

# ═══════════════════════════════════════════════════════════════
# FIGURA 6 — CHECKS DE CALIDAD / VALORES IMPOSIBLES
# ═══════════════════════════════════════════════════════════════
print("[6/7] Checks de calidad...")

checks = {
    "Duration < 0":           (train["Duration"] < 0).sum(),
    "Packets <= 0":           (train["Packets"] <= 0).sum(),
    "Bytes <= 0":             (train["Bytes_num"] <= 0).sum(),
    "Bytes > 1 GB":           (train["Bytes_num"] > 1e9).sum(),
    "pkts/sec > 1M":          (train["pkts_per_sec"] > 1e6).sum(),
    "bytes/sec > 1G":         (train["bytes_per_sec"] > 1e9).sum(),
    "Src Pt == 0":            (train["Src Pt"] == 0).sum(),
    "Dst Pt == 0":            (train["Dst Pt"] == 0).sum(),
    "Tos > 128":              (train["Tos"] > 128).sum(),
    "Duration > 3600s (1h)":  (train["Duration"] > 3600).sum(),
    "Duration == 0":          (train["Duration"] == 0).sum(),
}

labels_c = list(checks.keys())
counts   = [checks[k] for k in labels_c]
pcts_c   = [v / len(train) * 100 for v in counts]

THRESH = 1.0
bar_colors = ['#D85A30' if p > THRESH else '#BA7517' if p > 0.1 else '#1D9E75' for p in pcts_c]

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Checks de calidad de datos — valores imposibles o sospechosos", fontsize=14, fontweight='bold')

bars = axes[0].barh(labels_c, counts, color=bar_colors, edgecolor='white')
axes[0].set_xlabel("Filas afectadas")
axes[0].set_title("Conteo absoluto")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x/1e3:.0f}K'))
for bar, cnt in zip(bars, counts):
    axes[0].text(bar.get_width() + max(counts)*0.01, bar.get_y() + bar.get_height()/2,
                 f'{cnt:,}', va='center', fontsize=9)

bars2 = axes[1].barh(labels_c, pcts_c, color=bar_colors, edgecolor='white')
axes[1].set_xlabel("% del total")
axes[1].set_title("Porcentaje")
axes[1].axvline(THRESH, color='#D85A30', linestyle='--', linewidth=1.2, label=f'Umbral {THRESH}%')
axes[1].legend(fontsize=9)
for bar, p in zip(bars2, pcts_c):
    axes[1].text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                 f'{p:.2f}%', va='center', fontsize=9)

from matplotlib.patches import Patch
legend_els = [Patch(color='#D85A30', label=f'> {THRESH}% — REVISAR'),
              Patch(color='#BA7517', label='0.1–1% — Vigilar'),
              Patch(color='#1D9E75', label='< 0.1% — OK')]
axes[1].legend(handles=legend_els, loc='lower right', fontsize=9)

plt.tight_layout()
save(fig, "06_checks_calidad.png")

# ═══════════════════════════════════════════════════════════════
# FIGURA 7 — DISTRIBUCIONES HISTOGRAMA POR CLASE
# ═══════════════════════════════════════════════════════════════
print("[7/7] Histogramas por clase...")

HIST_FEATS = [
    ("Duration",      "Duration (seg)",          True),
    ("Packets",       "Packets (log1p)",          True),
    ("Bytes_num",     "Bytes (log1p)",            True),
    ("bytes_per_pkt", "Bytes/paquete (log1p)",    True),
    ("pkts_per_sec_clip","pkts/seg clipeado (log1p)", True),
    ("Dst Pt",        "Dst Port",                 False),
]
available_hist = [(c, l, ul) for c, l, ul in HIST_FEATS if c in train.columns]

n_h = len(available_hist)
fig, axes = plt.subplots((n_h+1)//2, 2, figsize=(16, (n_h+1)//2 * 4))
axes = axes.flatten()
fig.suptitle("Distribución por clase — histogramas superpuestos", fontsize=14, fontweight='bold')

SAMPLE_HIST = 100_000
train_s = train.sample(min(SAMPLE_HIST, len(train)), random_state=42)

for idx, (col, label, use_log) in enumerate(available_hist):
    ax = axes[idx]
    for cls in existing:
        sub = train_s.loc[train_s["attackType"] == cls, col].dropna()
        if use_log:
            sub = np.log1p(sub.clip(lower=0))
        if len(sub) == 0:
            continue
        ax.hist(sub, bins=60, alpha=0.45, color=PALETTE.get(cls, '#888'),
                label=cls, density=True, edgecolor='none')

    ax.set_title(label)
    ax.set_ylabel("Densidad")
    if use_log:
        ax.set_xlabel("log1p(valor)")
    ax.legend(fontsize=8, ncol=2)

for j in range(len(available_hist), len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
save(fig, "07_histogramas_por_clase.png")

# ═══════════════════════════════════════════════════════════════
# RESUMEN TEXTUAL
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  RESUMEN ESTADÍSTICO")
print("=" * 65)

print("\n  Distribución del target:")
vc = train["attackType"].value_counts()
for cls, cnt in vc.items():
    print(f"    {cls:<15} {cnt:>10,}  ({cnt/len(train)*100:.3f}%)")

print("\n  Medianas por clase (features clave):")
feats_print = [c for c in ["Duration","Packets","Bytes_num","bytes_per_pkt","pkts_per_sec_clip","Dst Pt"] if c in train.columns]
med = train.groupby("attackType")[feats_print].median()
med = med.reindex([c for c in existing if c in med.index])
print(med.round(2).to_string())

print("\n  Porcentaje filas con Duration == 0:")
dur0 = (train["Duration"] == 0).mean() * 100
print(f"    {dur0:.1f}% del total — estas filas generan pkts/sec artificialmente altos")

print(f"\n  P99.9 de pkts_per_sec (umbral clip recomendado): {P999:,.0f}")

print("\n" + "=" * 65)
print(f"  PLOTS GUARDADOS EN: {OUTPUT_DIR}")
print("  Archivos generados:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"    {f}")
print("=" * 65)