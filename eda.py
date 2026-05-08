"""
eda.py — Exploratory Data Analysis for OASIS IMU feature dataset.

Loads every CSV produced by collect_session.py from DATA_FOLDER,
then generates a battery of plots saved into OUTPUT_FOLDER.
Each figure is presentation-ready (dark background, labelled, captioned).

Usage:
    python eda.py

Adjust the two constants below to match your paths.
"""

# ── User config ───────────────────────────────────────────────────────────────
DATA_FOLDER = "./data"  # folder containing *.csv files
OUTPUT_FOLDER = "./eda_plots"  # will be created if it doesn't exist
# ─────────────────────────────────────────────────────────────────────────────

import os
import warnings
import itertools
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ── Feature block metadata (must match features.py) ───────────────────────────
N_SEG = 10
N_FEATS = 88
FEAT_DIM = 88

BLOCK_DEFS = {
    "Seg-RMS accel": (list(range(0, 30, 3)), "Per-segment magnitude RMS"),
    "Seg-P2P accel": (list(range(1, 30, 3)), "Per-segment peak-to-peak"),
    "Seg-SC accel": (list(range(2, 30, 3)), "Per-segment spectral centroid"),
    "Seg-RMS gyro": (list(range(30, 60, 3)), "Per-segment gyro RMS"),
    "Seg-P2P gyro": (list(range(31, 60, 3)), "Per-segment gyro P2P"),
    "Seg-SC gyro": (list(range(32, 60, 3)), "Per-segment gyro SC"),
    "Accel eigenvalues": (list(range(60, 65)), "Covariance eigenvalues (accel)"),
    "Gyro eigenvalues": (list(range(65, 70)), "Covariance eigenvalues (gyro)"),
    "Accel spectral": (list(range(70, 74)), "Global spectral (accel)"),
    "Gyro spectral": (list(range(74, 78)), "Global spectral (gyro)"),
    "Cross-correlation": (list(range(78, 80)), "Accel×Gyro xcorr"),
    "Accel moments": (list(range(80, 84)), "Statistical moments (accel)"),
    "Gyro moments": (list(range(84, 88)), "Statistical moments (gyro)"),
}

FEATURE_NAMES = [
    *[f"seg{s}_accel_{m}" for s in range(N_SEG) for m in ["rms", "p2p", "sc"]],
    *[f"cov_accel_lam{i}" for i in range(3)],
    "cov_accel_lam01_ratio",
    "cov_accel_lam12_ratio",
    *[f"cov_gyro_lam{i}" for i in range(3)],
    "cov_gyro_lam01_ratio",
    "cov_gyro_lam12_ratio",
    "accel_sc",
    "accel_pf",
    "accel_se",
    "accel_rolloff",
    "gyro_sc",
    "gyro_pf",
    "gyro_se",
    "gyro_rolloff",
    "xcorr_peak",
    "xcorr_lag",
    "accel_mean",
    "accel_std",
    "accel_skew",
    "accel_kurt",
    "gyro_mean",
    "gyro_std",
    "gyro_skew",
    "gyro_kurt",
]

# ── Aesthetics ─────────────────────────────────────────────────────────────────
BG = "#0e0e0e"
BG2 = "#161616"
GRID_C = "#2a2a2a"
TEXT_C = "#c8c8c8"
TEXT_D = "#666666"

PALETTE = [
    "#ff6b6b",
    "#06d6a0",
    "#4895ef",
    "#ffd166",
    "#b892ff",
    "#f72585",
    "#43aa8b",
    "#f9844a",
]


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": BG2,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT_C,
            "axes.titlecolor": TEXT_C,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": GRID_C,
            "grid.linewidth": 0.5,
            "xtick.color": TEXT_D,
            "ytick.color": TEXT_D,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": TEXT_C,
            "legend.facecolor": BG2,
            "legend.edgecolor": GRID_C,
            "legend.fontsize": 8,
            "font.family": "monospace",
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.facecolor": BG,
            "savefig.bbox": "tight",
            "lines.linewidth": 1.4,
        }
    )


def _class_colors(classes):
    return {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(classes)}


def _save(fig, name):
    path = os.path.join(OUTPUT_FOLDER, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved → {name}")


def _section(title):
    w = 60
    print(f"\n{'─'*w}\n  {title}\n{'─'*w}")


# ── Data loading ───────────────────────────────────────────────────────────────


def load_data(folder: str):
    frames = []
    csv_files = sorted([f for f in os.listdir(folder) if f.endswith(".csv")])
    if not csv_files:
        sys.exit(f"[error] No CSV files found in {folder}")

    for fname in csv_files:
        df = pd.read_csv(os.path.join(folder, fname))
        if "label" not in df.columns:
            print(f"  [skip] {fname} — no 'label' column")
            continue
        df["_source"] = os.path.splitext(fname)[0]
        frames.append(df)
        print(
            f"  loaded {fname:40s} → {len(df)} rows, "
            f"classes: {sorted(df['label'].unique().tolist())}"
        )

    df = pd.concat(frames, ignore_index=True)
    feat_cols = [c for c in df.columns if c not in ("label", "_source")]
    return df, feat_cols


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Dataset Overview
# ═══════════════════════════════════════════════════════════════════════════════


def fig_overview(df, feat_cols, classes, cc):
    _section("Fig 1 — Dataset Overview")
    sources = df["_source"].unique()
    fig = plt.figure(figsize=(16, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # 1a — global class balance
    ax = fig.add_subplot(gs[0, 0])
    counts = df["label"].value_counts().reindex(classes)
    bars = ax.bar(
        classes, counts.values, color=[cc[c] for c in classes], width=0.55, zorder=2
    )
    for bar, v in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(v),
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT_C,
        )
    ax.set_title("class distribution (all users)")
    ax.set_ylabel("samples")
    ax.set_xlabel("class")

    # 1b — per-source class distribution
    ax = fig.add_subplot(gs[0, 1])
    src_class = (
        df.groupby(["_source", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=classes, fill_value=0)
    )
    bottom = np.zeros(len(src_class))
    for cls in classes:
        ax.bar(
            range(len(src_class)),
            src_class[cls].values,
            bottom=bottom,
            label=cls,
            color=cc[cls],
            width=0.6,
            zorder=2,
        )
        bottom += src_class[cls].values
    ax.set_xticks(range(len(src_class)))
    ax.set_xticklabels(src_class.index, rotation=30, ha="right", fontsize=7)
    ax.set_title("per-session class balance")
    ax.set_ylabel("samples")
    ax.legend(loc="upper right")

    # 1c — feature block breakdown (annotated bar)
    ax = fig.add_subplot(gs[0, 2])
    block_names = list(BLOCK_DEFS.keys())
    block_sizes = [len(v[0]) for v in BLOCK_DEFS.values()]
    block_colors = plt.cm.tab20(np.linspace(0, 1, len(block_names)))
    ax.barh(block_names, block_sizes, color=block_colors, zorder=2)
    for i, (n, s) in enumerate(zip(block_names, block_sizes)):
        ax.text(s + 0.1, i, str(s), va="center", fontsize=7, color=TEXT_C)
    ax.set_xlabel("number of features")
    ax.set_title(f"feature blocks  (total = {sum(block_sizes)})")
    ax.invert_yaxis()

    # 1d — per-class feature mean profiles (normalised) heatmap
    ax = fig.add_subplot(gs[1, :])
    scaler = StandardScaler()
    Xn = scaler.fit_transform(df[feat_cols].values)
    Xn_df = pd.DataFrame(Xn, columns=feat_cols)
    Xn_df["label"] = df["label"].values
    class_means = Xn_df.groupby("label")[feat_cols].mean().reindex(classes)
    im = ax.imshow(
        class_means.values,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-2,
        vmax=2,
        interpolation="nearest",
    )
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel(f"feature index  [0 – {len(feat_cols)-1}]")
    ax.set_title(
        "per-class mean feature profile  (z-scored)  —  "
        "columns that differ across rows = discriminative features"
    )
    plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label="z-score")

    # Block boundary lines
    ptr = 0
    for bname, (bidx, _) in BLOCK_DEFS.items():
        if ptr > 0:
            ax.axvline(ptr - 0.5, color=GRID_C, linewidth=0.8, linestyle="--")
        ptr += len(bidx)

    fig.suptitle("OASIS — Dataset Overview", fontsize=14, y=1.00, color=TEXT_C)
    _save(fig, "01_overview.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Dimensionality Reduction
# ═══════════════════════════════════════════════════════════════════════════════


def fig_dimred(df, feat_cols, classes, cc, le, y):
    _section("Fig 2 — Dimensionality Reduction")
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feat_cols].values)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "OASIS — Dimensionality Reduction  "
        "(clustering = classes are linearly / non-linearly separable)",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    # 2a — PCA scree
    pca_full = PCA(n_components=min(len(feat_cols), len(df))).fit(X)
    ax = axes[0][0]
    cumvar = np.cumsum(pca_full.explained_variance_ratio_) * 100
    ax.plot(range(1, len(cumvar) + 1), cumvar, color=PALETTE[2], zorder=2)
    ax.axhline(85, color=PALETTE[0], linestyle="--", linewidth=0.9, label="85%")
    ax.axhline(95, color=PALETTE[3], linestyle="--", linewidth=0.9, label="95%")
    n85 = int(np.searchsorted(cumvar, 85)) + 1
    n95 = int(np.searchsorted(cumvar, 95)) + 1
    ax.axvline(n85, color=PALETTE[0], linestyle=":", linewidth=0.8)
    ax.axvline(n95, color=PALETTE[3], linestyle=":", linewidth=0.8)
    ax.text(n85 + 0.3, 20, f"PC{n85}", color=PALETTE[0], fontsize=7)
    ax.text(n95 + 0.3, 10, f"PC{n95}", color=PALETTE[3], fontsize=7)
    ax.set_xlabel("principal components")
    ax.set_ylabel("cumulative variance explained (%)")
    ax.set_title("PCA scree — variance explained")
    ax.legend()
    ax.set_xlim(1, min(40, len(cumvar)))

    # 2b — PCA 2D
    pca2 = PCA(n_components=2).fit_transform(X)
    ax = axes[0][1]
    for cls in classes:
        mask = df["label"].values == cls
        ax.scatter(
            pca2[mask, 0],
            pca2[mask, 1],
            c=cc[cls],
            label=cls,
            alpha=0.75,
            s=28,
            edgecolors="none",
        )
    # Confidence ellipses
    for cls in classes:
        mask = df["label"].values == cls
        pts = pca2[mask]
        if len(pts) < 3:
            continue
        cov = np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
        w, h = 2 * np.sqrt(vals)
        ell = mpatches.Ellipse(
            pts.mean(0),
            w * 2.5,
            h * 2.5,
            angle=angle,
            color=cc[cls],
            alpha=0.12,
            zorder=0,
        )
        ax.add_patch(ell)
    ax.set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA 2D  —  ellipses = 2.5σ confidence regions")
    ax.legend(markerscale=1.5)

    # 2c — t-SNE
    ax = axes[1][0]
    perp = min(30, max(5, len(df) // 5))
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=42,
        learning_rate="auto",
        init="pca",
        max_iter=1000,
    )
    Z = tsne.fit_transform(X)
    for cls in classes:
        mask = df["label"].values == cls
        ax.scatter(
            Z[mask, 0],
            Z[mask, 1],
            c=cc[cls],
            label=cls,
            alpha=0.8,
            s=28,
            edgecolors="none",
        )
    ax.set_xlabel("t-SNE dim 1")
    ax.set_ylabel("t-SNE dim 2")
    ax.set_title(
        f"t-SNE  (perplexity={perp})  —  " "non-linear structure / cluster quality"
    )
    ax.legend(markerscale=1.5)

    # 2d — LDA (if ≥2 classes, ≤n_classes-1 discriminant directions)
    ax = axes[1][1]
    n_comp = min(len(classes) - 1, 2)
    if n_comp >= 1:
        lda = LDA(n_components=n_comp)
        L = lda.fit_transform(X, y)
        if n_comp == 1:
            for cls in classes:
                mask = le.transform([cls])[0] == y
                ax.scatter(
                    L[mask, 0],
                    np.zeros(mask.sum()) + np.random.uniform(-0.2, 0.2, mask.sum()),
                    c=cc[cls],
                    label=cls,
                    alpha=0.75,
                    s=28,
                    edgecolors="none",
                )
            ax.set_xlabel("LD1")
            ax.set_yticks([])
        else:
            for cls in classes:
                mask = le.transform([cls])[0] == y
                ax.scatter(
                    L[mask, 0],
                    L[mask, 1],
                    c=cc[cls],
                    label=cls,
                    alpha=0.75,
                    s=28,
                    edgecolors="none",
                )
            ax.set_xlabel("LD1")
            ax.set_ylabel("LD2")
        ax.set_title(
            "LDA  —  maximally discriminant projection\n"
            "(if separated here, a linear classifier suffices)"
        )
        ax.legend(markerscale=1.5)
    else:
        ax.text(
            0.5,
            0.5,
            "LDA needs ≥ 2 classes",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color=TEXT_D,
        )

    plt.tight_layout()
    _save(fig, "02_dimred.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Feature Discriminability
# ═══════════════════════════════════════════════════════════════════════════════


def fig_discriminability(df, feat_cols, classes, cc, y):
    _section("Fig 3 — Feature Discriminability")

    X = df[feat_cols].values

    # ANOVA F-statistic per feature
    f_stats, p_vals = [], []
    groups = [X[df["label"].values == c] for c in classes]
    for fi in range(X.shape[1]):
        g = [grp[:, fi] for grp in groups]
        try:
            f, p = stats.f_oneway(*g)
        except Exception:
            f, p = 0.0, 1.0
        f_stats.append(f if np.isfinite(f) else 0.0)
        p_vals.append(p)

    f_stats = np.array(f_stats)
    p_vals = np.array(p_vals)
    order = np.argsort(f_stats)[::-1]
    top20 = order[:20]

    fig = plt.figure(figsize=(16, 13))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.38)
    fig.suptitle(
        "OASIS — Feature Discriminability  "
        "(higher F-statistic = more useful for classification)",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    # 3a — Top-20 F-statistic
    ax = fig.add_subplot(gs[0, :])
    names = [FEATURE_NAMES[i] if i < len(FEATURE_NAMES) else f"f{i}" for i in top20]
    f_top = f_stats[top20]
    # Colour by block
    bar_colors = []
    for fidx in top20:
        col = PALETTE[3]
        for bi, (bname, (bidxs, _)) in enumerate(BLOCK_DEFS.items()):
            if fidx in bidxs:
                col = PALETTE[bi % len(PALETTE)]
                break
        bar_colors.append(col)
    bars = ax.barh(range(len(top20)), f_top[::-1], color=bar_colors[::-1], zorder=2)
    ax.set_yticks(range(len(top20)))
    ax.set_yticklabels(names[::-1], fontsize=7.5)
    ax.set_xlabel("ANOVA F-statistic  (one-way, across classes)")
    ax.set_title("top-20 most discriminative features")

    # Legend: block colours
    patch_handles = []
    seen_blocks = set()
    for fidx, col in zip(top20, bar_colors):
        for bi, (bname, (bidxs, _)) in enumerate(BLOCK_DEFS.items()):
            if fidx in bidxs and bname not in seen_blocks:
                seen_blocks.add(bname)
                patch_handles.append(mpatches.Patch(color=col, label=bname))
    ax.legend(handles=patch_handles, loc="lower right", fontsize=7)

    # 3b — p-value histogram (shows how many features are significant)
    ax = fig.add_subplot(gs[1, 0])
    ax.hist(p_vals, bins=30, color=PALETTE[2], zorder=2, edgecolor="none")
    ax.axvline(0.05, color=PALETTE[0], linestyle="--", linewidth=1.2, label="p=0.05")
    sig = (p_vals < 0.05).sum()
    ax.text(
        0.97,
        0.97,
        f"{sig}/{len(p_vals)} significant\n(p < 0.05)",
        ha="right",
        va="top",
        transform=ax.transAxes,
        fontsize=8,
        color=TEXT_C,
    )
    ax.set_xlabel("p-value")
    ax.set_ylabel("feature count")
    ax.set_title(
        "ANOVA p-value distribution\n(left-skewed = many discriminative features)"
    )
    ax.legend()

    # 3c — Feature correlation heatmap (full, low-res)
    ax = fig.add_subplot(gs[1, 1])
    scaler = StandardScaler()
    Xn = scaler.fit_transform(X)
    corr_mat = np.corrcoef(Xn.T)
    im = ax.imshow(
        corr_mat, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"
    )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    # Block boundaries
    ptr = 0
    for bname, (bidxs, _) in BLOCK_DEFS.items():
        ax.axvline(ptr - 0.5, color=GRID_C, linewidth=0.6, linestyle="--")
        ax.axhline(ptr - 0.5, color=GRID_C, linewidth=0.6, linestyle="--")
        ptr += len(bidxs)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        "feature correlation matrix\n"
        "(block-diagonal = features within blocks correlated)"
    )

    # 3d — Box plots of top-6 features
    for pi, fidx in enumerate(top20[:6]):
        ax = fig.add_subplot(gs[2, pi // 3] if pi < 6 else None)
        if pi % 3 == 0 and pi < 6:
            ax = fig.add_subplot(gs[2, pi // 3])
        fname = FEATURE_NAMES[fidx] if fidx < len(FEATURE_NAMES) else f"f{fidx}"
        data = [X[df["label"].values == c, fidx] for c in classes]
        bp = ax.violinplot(
            data, positions=range(len(classes)), showmedians=True, showextrema=False
        )
        for i, (body, cls) in enumerate(zip(bp["bodies"], classes)):
            body.set_facecolor(cc[cls])
            body.set_alpha(0.7)
        bp["cmedians"].set_color(TEXT_C)
        bp["cmedians"].set_linewidth(1.5)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, fontsize=8)
        ax.set_title(fname, fontsize=8)

    _save(fig, "03_discriminability.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Temporal Energy Profiles
# ═══════════════════════════════════════════════════════════════════════════════


def fig_temporal(df, feat_cols, classes, cc):
    _section("Fig 4 — Temporal Energy Profiles")

    # Indices of per-segment RMS (accel and gyro)
    rms_accel = list(range(0, 30, 3))  # seg0..9, accel mag RMS
    rms_gyro = list(range(30, 60, 3))  # seg0..9, gyro  mag RMS
    sc_accel = list(range(2, 30, 3))  # spectral centroid
    sc_gyro = list(range(32, 60, 3))

    X = df[feat_cols].values

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "OASIS — Temporal Energy Profiles  "
        "(different interaction classes = different temporal fingerprints)",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    segs = np.arange(N_SEG)

    for row, col, fidxs, title in [
        (0, 0, rms_accel, "mean accel RMS  per segment"),
        (0, 1, rms_gyro, "mean gyro  RMS  per segment"),
        (1, 0, sc_accel, "mean accel spectral centroid per segment"),
        (1, 1, sc_gyro, "mean gyro  spectral centroid per segment"),
    ]:
        ax = axes[row][col]
        for cls in classes:
            mask = df["label"].values == cls
            vals = X[mask][:, fidxs]  # (n_cls, N_SEG)
            mean = vals.mean(0)
            std = vals.std(0)
            ax.plot(
                segs, mean, color=cc[cls], label=cls, marker="o", markersize=4, zorder=3
            )
            ax.fill_between(
                segs, mean - std, mean + std, color=cc[cls], alpha=0.13, zorder=2
            )
        ax.set_xticks(segs)
        ax.set_xticklabels([f"s{i}" for i in segs], fontsize=7)
        ax.set_xlabel("temporal segment")
        ax.set_ylabel("feature value")
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    _save(fig, "04_temporal_profiles.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Covariance Eigenvalue Analysis
# ═══════════════════════════════════════════════════════════════════════════════


def fig_eigenvalues(df, feat_cols, classes, cc):
    _section("Fig 5 — Covariance Eigenvalues")

    X = df[feat_cols].values
    # Block 2: indices 60-69
    # accel: lam0,lam1,lam2,ratio01,ratio12  → 60,61,62,63,64
    # gyro:  lam0,lam1,lam2,ratio01,ratio12  → 65,66,67,68,69
    eig_info = [
        (60, "accel λ₁", "largest eigenvalue — dominant motion direction"),
        (61, "accel λ₂", "2nd eigenvalue"),
        (62, "accel λ₃", "smallest eigenvalue"),
        (63, "accel λ₁/λ₂", "ratio >1 → 1-D motion (tap); ≈1 → isotropic"),
        (64, "accel λ₂/λ₃", ""),
        (65, "gyro λ₁", "gyro dominant rotation axis"),
        (66, "gyro λ₂", ""),
        (67, "gyro λ₃", ""),
        (68, "gyro λ₁/λ₂", ""),
        (69, "gyro λ₂/λ₃", ""),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(
        "OASIS — Covariance Eigenvalue Distributions  "
        "(orientation-invariant — same values regardless of wrist angle)",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    for ax, (fidx, fname, caption) in zip(axes.flat, eig_info):
        data = [X[df["label"].values == c, fidx] for c in classes]
        parts = ax.violinplot(
            data,
            positions=range(len(classes)),
            showmedians=True,
            showextrema=False,
            widths=0.7,
        )
        for body, cls in zip(parts["bodies"], classes):
            body.set_facecolor(cc[cls])
            body.set_alpha(0.75)
        parts["cmedians"].set_color(TEXT_C)
        parts["cmedians"].set_linewidth(1.5)
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, fontsize=8)
        ax.set_title(fname, fontsize=9)
        if caption:
            ax.set_xlabel(caption, fontsize=7, color=TEXT_D)

    plt.tight_layout()
    _save(fig, "05_eigenvalues.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Spectral Feature Distributions
# ═══════════════════════════════════════════════════════════════════════════════


def fig_spectral(df, feat_cols, classes, cc):
    _section("Fig 6 — Spectral Features")

    X = df[feat_cols].values
    spec = [
        (70, "accel spectral centroid", "Hz — frequency centre of mass"),
        (71, "accel peak frequency", "Hz — dominant frequency"),
        (72, "accel spectral entropy", "high = diffuse spectrum"),
        (73, "accel 85% rolloff", "Hz — bandwidth proxy"),
        (74, "gyro spectral centroid", ""),
        (75, "gyro peak frequency", ""),
        (76, "gyro spectral entropy", ""),
        (77, "gyro 85% rolloff", ""),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle(
        "OASIS — Spectral Feature Distributions  "
        "(frequency content differs by interaction type)",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    for ax, (fidx, fname, caption) in zip(axes.flat, spec):
        for ci, cls in enumerate(classes):
            vals = X[df["label"].values == cls, fidx]
            # KDE
            if vals.std() > 1e-9 and len(vals) > 3:
                kde_x = np.linspace(vals.min(), vals.max(), 200)
                kde = stats.gaussian_kde(vals, bw_method=0.4)
                ax.fill_between(kde_x, kde(kde_x), alpha=0.25, color=cc[cls])
                ax.plot(kde_x, kde(kde_x), color=cc[cls], linewidth=1.4, label=cls)
            else:
                ax.axvline(vals.mean(), color=cc[cls], label=cls, linewidth=2)
        ax.set_title(fname, fontsize=9)
        ax.set_xlabel(caption, fontsize=7, color=TEXT_D)
        ax.set_ylabel("density")
        ax.legend(fontsize=7)

    plt.tight_layout()
    _save(fig, "06_spectral.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 7 — Cross-correlation + Statistical Moments
# ═══════════════════════════════════════════════════════════════════════════════


def fig_moments(df, feat_cols, classes, cc):
    _section("Fig 7 — Cross-correlation + Moments")

    X = df[feat_cols].values
    moment_info = [
        (78, "xcorr peak", "peak accel×gyro cross-corr"),
        (79, "xcorr lag", "lag at peak (samples)"),
        (80, "accel mean", "mean accel magnitude [g]"),
        (81, "accel std", "std accel magnitude"),
        (82, "accel skew", "asymmetry of impulse"),
        (83, "accel kurtosis", "peakedness (sharp tap = high)"),
        (84, "gyro mean", "mean gyro magnitude [°/s]"),
        (85, "gyro std", ""),
        (86, "gyro skew", ""),
        (87, "gyro kurtosis", ""),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle(
        "OASIS — Cross-correlation and Statistical Moments",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    for ax, (fidx, fname, caption) in zip(axes.flat, moment_info):
        data = [X[df["label"].values == c, fidx] for c in classes]
        bp = ax.boxplot(
            data,
            patch_artist=True,
            notch=False,
            medianprops=dict(color=TEXT_C, linewidth=1.5),
            whiskerprops=dict(color=GRID_C),
            capprops=dict(color=GRID_C),
            flierprops=dict(
                marker=".", markersize=2, markerfacecolor=TEXT_D, linestyle="none"
            ),
            zorder=2,
        )
        for patch, cls in zip(bp["boxes"], classes):
            patch.set_facecolor(cc[cls])
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(classes) + 1))
        ax.set_xticklabels(classes, fontsize=8)
        ax.set_title(fname, fontsize=9)
        ax.set_xlabel(caption, fontsize=7, color=TEXT_D)

    plt.tight_layout()
    _save(fig, "07_moments.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 8 — Inter vs Intra-class Distance Analysis
# ═══════════════════════════════════════════════════════════════════════════════


def fig_distances(df, feat_cols, classes, cc, y):
    _section("Fig 8 — Inter vs Intra-class Distances")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feat_cols].values)

    # Compute pairwise L2 distances on full feature space
    D = cdist(X, X, metric="euclidean")

    intra, inter = [], []
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            (intra if y[i] == y[j] else inter).append(D[i, j])
    intra = np.array(intra[:5000])  # cap for speed
    inter = np.array(inter[:5000])

    # Silhouette
    n_sil = min(500, len(X))
    idx = np.random.choice(len(X), n_sil, replace=False)
    sil_s = silhouette_samples(X[idx], y[idx])
    sil_m = silhouette_score(X[idx], y[idx])

    fig = plt.figure(figsize=(16, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle(
        "OASIS — Class Separability in Feature Space  "
        "(well-separated = model can learn reliable decision boundaries)",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    # 8a — Intra vs inter distance distributions
    ax = fig.add_subplot(gs[0, :2])
    kde_x = np.linspace(0, max(inter.max(), intra.max()), 400)
    for vals, label, col in [
        (intra, "intra-class  (same interaction)", PALETTE[2]),
        (inter, "inter-class  (different interaction)", PALETTE[0]),
    ]:
        kde = stats.gaussian_kde(vals, bw_method=0.15)
        ax.fill_between(kde_x, kde(kde_x), alpha=0.25, color=col)
        ax.plot(kde_x, kde(kde_x), color=col, linewidth=1.8, label=label)
    ax.axvline(intra.mean(), color=PALETTE[2], linestyle="--", linewidth=1, alpha=0.7)
    ax.axvline(inter.mean(), color=PALETTE[0], linestyle="--", linewidth=1, alpha=0.7)
    overlap_ratio = (intra > inter.min()).mean()
    ax.set_xlabel("L2 distance in feature space (z-scored)")
    ax.set_ylabel("density")
    ax.set_title(
        "intra- vs inter-class pairwise distances\n"
        "(gap between peaks = separability margin)"
    )
    ax.legend()

    # 8b — Silhouette per class
    ax = fig.add_subplot(gs[0, 2])
    le_tmp = LabelEncoder().fit(df["label"].values)
    for ci, cls in enumerate(classes):
        mask = le_tmp.transform(df["label"].values)[idx] == ci
        sil_cls = sil_s[mask]
        if len(sil_cls) == 0:
            continue
        sil_cls_sorted = np.sort(sil_cls)
        ax.barh(
            range(len(sil_cls_sorted)),
            sil_cls_sorted,
            height=1.0,
            color=cc[cls],
            alpha=0.7,
            label=cls,
        )
    ax.axvline(0, color=GRID_C, linewidth=1)
    ax.axvline(
        sil_m, color=TEXT_C, linestyle="--", linewidth=1, label=f"mean = {sil_m:.3f}"
    )
    ax.set_xlabel("silhouette coefficient")
    ax.set_title("per-sample silhouette  (> 0 = correctly placed)")
    ax.set_yticks([])
    ax.legend(fontsize=7)

    # 8c — centroid distance matrix
    ax = fig.add_subplot(gs[1, 0])
    centroids = np.array([X[df["label"].values == c].mean(0) for c in classes])
    cdist_mat = cdist(centroids, centroids, metric="euclidean")
    im = ax.imshow(cdist_mat, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, fontsize=8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(
                j,
                i,
                f"{cdist_mat[i,j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cdist_mat[i, j] > cdist_mat.max() / 2 else BG,
            )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("centroid–centroid L2 distances\n(larger = easier to separate)")

    # 8d — within-class spread (std per class)
    ax = fig.add_subplot(gs[1, 1])
    for ci, cls in enumerate(classes):
        mask = df["label"].values == cls
        stds = X[mask].std(0)
        ax.plot(stds, color=cc[cls], alpha=0.8, linewidth=1.1, label=cls)
    ax.set_xlabel("feature index")
    ax.set_ylabel("standard deviation (within class)")
    ax.set_title("within-class feature spread\n(low std = tightly clustered class)")
    ax.legend()

    # 8e — separation ratio per feature: between-class / within-class variance
    ax = fig.add_subplot(gs[1, 2])
    grand_mean = X.mean(0)
    between_var = np.array(
        [
            np.sum(
                [
                    (df["label"].values == c).sum()
                    * (X[df["label"].values == c].mean(0)[fi] - grand_mean[fi]) ** 2
                    for c in classes
                ]
            )
            for fi in range(X.shape[1])
        ]
    ) / len(X)
    within_var = np.array(
        [
            np.sum(
                [
                    X[df["label"].values == c, fi].var()
                    * (df["label"].values == c).sum()
                    for c in classes
                ]
            )
            for fi in range(X.shape[1])
        ]
    ) / len(X)
    sep_ratio = between_var / (within_var + 1e-9)
    top_k = np.argsort(sep_ratio)[::-1][:20]
    ax.bar(range(20), sep_ratio[top_k], color=PALETTE[1], zorder=2)
    ax.set_xticks(range(20))
    ax.set_xticklabels([str(i) for i in top_k], fontsize=7, rotation=45)
    ax.set_xlabel("feature index")
    ax.set_ylabel("between / within variance ratio")
    ax.set_title("top-20 features by Fisher criterion\n(higher = more discriminative)")

    _save(fig, "08_distances.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 9 — User / Session Variability
# ═══════════════════════════════════════════════════════════════════════════════


def fig_user_variability(df, feat_cols, classes, cc):
    _section("Fig 9 — User / Session Variability")

    sources = df["_source"].unique()
    if len(sources) < 2:
        print("  [skip] Only one session — skipping user variability figure.")
        return

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feat_cols].values)
    pca2 = PCA(n_components=2).fit_transform(X)

    src_colors = plt.cm.tab20(np.linspace(0, 1, len(sources)))
    src_cmap = {s: src_colors[i] for i, s in enumerate(sources)}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "OASIS — Session / User Variability  "
        "(spread within each shape = same class, different user → challenge for cross-user deployment)",
        fontsize=12,
        y=1.01,
        color=TEXT_C,
    )

    # 9a — PCA coloured by SESSION (shape = class)
    ax = axes[0]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for ci, cls in enumerate(classes):
        for si, src in enumerate(sources):
            mask = (df["label"].values == cls) & (df["_source"].values == src)
            if not mask.any():
                continue
            ax.scatter(
                pca2[mask, 0],
                pca2[mask, 1],
                color=src_cmap[src],
                marker=markers[ci % len(markers)],
                s=30,
                alpha=0.8,
                edgecolors="none",
            )
    # Legend: shapes = classes
    class_handles = [
        Line2D(
            [0],
            [0],
            marker=markers[i % len(markers)],
            color=TEXT_C,
            linestyle="none",
            markersize=7,
            label=cls,
        )
        for i, cls in enumerate(classes)
    ]
    src_handles = [mpatches.Patch(color=src_cmap[s], label=s) for s in sources]
    ax.legend(handles=class_handles + src_handles, fontsize=7, ncol=2, loc="best")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA — colour = session\nshape = class")

    # 9b — per-session per-class centroid in PCA space
    ax = axes[1]
    for cls in classes:
        pts_x, pts_y = [], []
        for src in sources:
            mask = (df["label"].values == cls) & (df["_source"].values == src)
            if mask.sum() < 2:
                continue
            cx, cy = pca2[mask, 0].mean(), pca2[mask, 1].mean()
            ax.scatter(
                cx,
                cy,
                color=cc[cls],
                marker=markers[sources.tolist().index(src) % len(markers)],
                s=80,
                zorder=3,
                edgecolors=TEXT_C,
                linewidths=0.5,
            )
            pts_x.append(cx)
            pts_y.append(cy)
        if len(pts_x) > 1:
            ax.plot(
                pts_x,
                pts_y,
                color=cc[cls],
                linewidth=0.8,
                alpha=0.4,
                linestyle="--",
                zorder=2,
            )
    class_handles2 = [mpatches.Patch(color=cc[c], label=c) for c in classes]
    ax.legend(handles=class_handles2, fontsize=8)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(
        "per-session class centroids\n"
        "(spread along dashed line = cross-user variance)"
    )

    # 9c — between-session centroid distance per class
    ax = axes[2]
    all_combos = list(itertools.combinations(sources, 2))
    for cls in classes:
        pair_dists = []
        for s1, s2 in all_combos:
            m1 = (df["label"].values == cls) & (df["_source"].values == s1)
            m2 = (df["label"].values == cls) & (df["_source"].values == s2)
            if m1.sum() < 1 or m2.sum() < 1:
                continue
            c1 = X[m1].mean(0)
            c2 = X[m2].mean(0)
            pair_dists.append(np.linalg.norm(c1 - c2))
        if pair_dists:
            ax.bar(
                [cls],
                [np.mean(pair_dists)],
                color=cc[cls],
                width=0.4,
                zorder=2,
                yerr=np.std(pair_dists),
                error_kw=dict(ecolor=TEXT_D, capsize=3),
            )
    ax.set_xlabel("class")
    ax.set_ylabel("mean L2 distance between session centroids")
    ax.set_title(
        "cross-session centroid drift per class\n"
        "(low = class is user-agnostic; high = needs per-user adaptation)"
    )

    plt.tight_layout()
    _save(fig, "09_user_variability.png")


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 10 — Pairwise Feature Scatter (top features)
# ═══════════════════════════════════════════════════════════════════════════════


def fig_pairplot(df, feat_cols, classes, cc, y):
    _section("Fig 10 — Pairplot of top features")

    X = df[feat_cols].values
    # Pick top 5 features by F-statistic
    f_stats = []
    groups = [X[df["label"].values == c] for c in classes]
    for fi in range(X.shape[1]):
        g = [grp[:, fi] for grp in groups]
        try:
            f, _ = stats.f_oneway(*g)
        except Exception:
            f = 0.0
        f_stats.append(f if np.isfinite(f) else 0.0)
    top5 = np.argsort(f_stats)[::-1][:5]
    names = [FEATURE_NAMES[i] if i < len(FEATURE_NAMES) else f"f{i}" for i in top5]

    N = len(top5)
    fig, axes = plt.subplots(N, N, figsize=(14, 14))
    fig.suptitle(
        "OASIS — Pairplot of Top-5 Discriminative Features",
        fontsize=13,
        y=1.01,
        color=TEXT_C,
    )

    for r in range(N):
        for c in range(N):
            ax = axes[r][c]
            ax.set_facecolor(BG2)
            if r == c:
                # Diagonal: KDE per class
                xi = X[:, top5[r]]
                for cls in classes:
                    vals = xi[df["label"].values == cls]
                    if vals.std() > 1e-9 and len(vals) > 3:
                        kde_x = np.linspace(xi.min(), xi.max(), 200)
                        kde = stats.gaussian_kde(vals, bw_method=0.5)
                        ax.fill_between(kde_x, kde(kde_x), alpha=0.3, color=cc[cls])
                        ax.plot(kde_x, kde(kde_x), color=cc[cls], linewidth=1.2)
            elif r > c:
                # Lower triangle: scatter
                for cls in classes:
                    mask = df["label"].values == cls
                    ax.scatter(
                        X[mask, top5[c]],
                        X[mask, top5[r]],
                        c=cc[cls],
                        s=15,
                        alpha=0.6,
                        edgecolors="none",
                    )
            else:
                # Upper triangle: Pearson r
                ri, ci_ = top5[r], top5[c]
                r_val, p_val = stats.pearsonr(X[:, ri], X[:, ci_])
                color = PALETTE[0] if abs(r_val) > 0.5 else TEXT_D
                ax.text(
                    0.5,
                    0.5,
                    f"r = {r_val:.2f}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=10,
                    color=color,
                )
                ax.set_xticks([])
                ax.set_yticks([])

            if c == 0:
                ax.set_ylabel(names[r], fontsize=7)
            if r == N - 1:
                ax.set_xlabel(names[c], fontsize=7)
            ax.tick_params(labelsize=6)

    # Legend
    handles = [mpatches.Patch(color=cc[c], label=c) for c in classes]
    fig.legend(handles=handles, loc="upper right", fontsize=9)

    plt.tight_layout()
    _save(fig, "10_pairplot.png")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    _style()
    np.random.seed(42)

    print(f"\nOASIS — EDA\n{'═'*60}")
    print(f"Data folder   : {os.path.abspath(DATA_FOLDER)}")
    print(f"Output folder : {os.path.abspath(OUTPUT_FOLDER)}\n")

    # ── Load ──────────────────────────────────────────────────────────────────
    df, feat_cols = load_data(DATA_FOLDER)

    if df.empty:
        sys.exit("[error] No valid data loaded.")

    if len(feat_cols) != FEAT_DIM:
        print(
            f"[warning] Expected {FEAT_DIM} feature columns, "
            f"found {len(feat_cols)}. Feature names may be misaligned."
        )

    classes = sorted(df["label"].unique().tolist())
    cc = _class_colors(classes)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].values)

    # ── Summary stats ─────────────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  Total samples : {len(df)}")
    print(f"  Classes       : {classes}")
    print(f"  Sessions      : {sorted(df['_source'].unique().tolist())}")
    print(f"  Feature dim   : {len(feat_cols)}")
    print()
    for cls in classes:
        n = (df["label"] == cls).sum()
        print(f"  {cls:20s}  {n:4d} samples  " f"({n/len(df)*100:.1f}%)")
    print(f"{'─'*60}\n")

    # ── Figures ───────────────────────────────────────────────────────────────
    fig_overview(df, feat_cols, classes, cc)
    fig_dimred(df, feat_cols, classes, cc, le, y)
    fig_discriminability(df, feat_cols, classes, cc, y)
    fig_temporal(df, feat_cols, classes, cc)
    fig_eigenvalues(df, feat_cols, classes, cc)
    fig_spectral(df, feat_cols, classes, cc)
    fig_moments(df, feat_cols, classes, cc)
    fig_distances(df, feat_cols, classes, cc, y)
    fig_user_variability(df, feat_cols, classes, cc)
    fig_pairplot(df, feat_cols, classes, cc, y)

    print(f"\n{'═'*60}")
    print(f"  All figures saved to: {os.path.abspath(OUTPUT_FOLDER)}")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
