"""
One-hot encoding for PCA (sklearn.decomposition.PCA does the PCA), plus the
plotting used to compare known vs. Naive-Bayes-predicted high_impact_status.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def one_hot(part, F):
    """Dense one-hot matrix. Columns are (feature, value) pairs from F;
    values not in F (unseen in training) become all-zero for that feature."""
    cols = {}
    for f, vals in F.items():
        for v in vals:
            cols[(f, v)] = len(cols)
    X = np.zeros((part.n, len(cols)))
    for i, ex in enumerate(part.data):
        for f in F:
            j = cols.get((f, ex.features.get(f, '')))
            if j is not None:
                X[i, j] = 1.0
    return X


COLORS = {0: "#4575b4", 1: "#d73027"}
NAMES = {0: "not high impact", 1: "high impact"}


def _scatter(ax, Z, labels, title, wrong=None, alpha=0.6):
    for k in (0, 1):
        idx = [i for i, l in enumerate(labels) if l == k]
        ax.scatter(Z[idx, 0], Z[idx, 1], s=14, alpha=alpha, c=COLORS[k], label=NAMES[k])
    if wrong is not None and len(wrong):
        ax.scatter(Z[wrong, 0], Z[wrong, 1], s=60, facecolors="none",
                   edgecolors="black", linewidths=1, label="misclassified")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7)


def make_figure(pca, Z_train, y_train, Z_test, y_test, pred_test, Z_missing, pred_missing, path):
    wrong = [i for i, (t, p) in enumerate(zip(y_test, pred_test)) if t != p]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharex=True, sharey=True)

    _scatter(axes[0], Z_test, y_test, f"Test set: KNOWN labels (n={len(y_test)})")
    _scatter(axes[1], Z_test, pred_test,
             f"Test set: NAIVE BAYES predictions\n(circled = wrong, {len(wrong)}/{len(y_test)})",
             wrong=wrong)

    axes[2].scatter(Z_train[:, 0], Z_train[:, 1], s=8, c="lightgrey", label="train (known)")
    if len(pred_missing):
        for k in (0, 1):
            idx = [i for i, l in enumerate(pred_missing) if l == k]
            axes[2].scatter(Z_missing[idx, 0], Z_missing[idx, 1], s=22, c=COLORS[k],
                            alpha=0.8, label=f"missing -> {NAMES[k]}")
    axes[2].set_title(f"Missing set: PREDICTED labels (n={len(pred_missing)})", fontsize=10)
    axes[2].legend(fontsize=7)

    for ax in axes:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    fig.suptitle("PCA of one-hot encoded use-case features, colored by high_impact_status")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


################################################################################
# Coloring the same PCA projection by other features
################################################################################

def eta_squared(z, values):
    """Share of the variance of coordinate z explained by grouping on `values`
    (between-group sum of squares / total sum of squares; 0..1)."""
    z = np.asarray(z)
    total = ((z - z.mean()) ** 2).sum()
    if total == 0:
        return 0.0
    groups = {}
    for zi, v in zip(z, values):
        groups.setdefault(v, []).append(zi)
    between = sum(len(g) * (np.mean(g) - z.mean()) ** 2 for g in groups.values())
    return float(between / total)


def feature_drivers(Z, examples, features):
    """eta^2 of PC1 and PC2 for each feature, sorted by combined strength.
    Returns list of (feature, eta2_pc1, eta2_pc2)."""
    rows = []
    for f in features:
        vals = [ex.features.get(f, '') for ex in examples]
        rows.append((f, eta_squared(Z[:, 0], vals), eta_squared(Z[:, 1], vals)))
    return sorted(rows, key=lambda r: -(r[1] + r[2]))


def drivers_figure(rows, path, top=15):
    rows = rows[:top][::-1]
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(rows) + 1.5))
    ax.barh(y + 0.2, [r[1] for r in rows], height=0.4, label="PC1", color="#1b9e77")
    ax.barh(y - 0.2, [r[2] for r in rows], height=0.4, label="PC2", color="#7570b3")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlabel("share of PC variance explained by the feature (eta squared)")
    ax.set_title("Which features separate points along PC1 / PC2?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, format='pdf')
    plt.close(fig)


def feature_figure(Z, examples, feature, path, max_categories=12):
    """
    Left: the PCA projection (all train/test/missing points) colored by the
    value of `feature` (top categories by count, the rest grey 'other').
    Right: for the same categories, how many rows there are and what fraction
    of the rows with a known label are high impact.
    Z and examples must be aligned (same order).
    """
    vals = [ex.features.get(feature, '') or '(blank)' for ex in examples]
    counts = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    top = sorted(counts, key=lambda v: -counts[v])[:max_categories]
    cmap = plt.get_cmap("tab20")
    color = {v: cmap(i) for i, v in enumerate(top)}

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.5, 1]})
    other = [i for i, v in enumerate(vals) if v not in color]
    if other:
        ax.scatter(Z[other, 0], Z[other, 1], s=10, c="lightgrey", alpha=0.5,
                   label=f"other ({len(set(vals[i] for i in other))} values)")
    for v in top:
        idx = [i for i, x in enumerate(vals) if x == v]
        ax.scatter(Z[idx, 0], Z[idx, 1], s=16, alpha=0.7, color=color[v],
                   label=f"{v[:35]} (n={counts[v]})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(f"PCA colored by {feature}")
    ax.legend(fontsize=7)

    # right panel: high-impact rate per category (known labels only)
    rate, n_known = [], []
    for v in top:
        labs = [ex.label for ex, x in zip(examples, vals) if x == v and ex.label in (0, 1)]
        n_known.append(len(labs))
        rate.append(sum(labs) / len(labs) if labs else 0.0)
    overall = [ex.label for ex in examples if ex.label in (0, 1)]
    y = np.arange(len(top))[::-1]
    bx.barh(y, rate, color=[color[v] for v in top])
    bx.axvline(sum(overall) / len(overall), color="black", ls="--", lw=1, label="overall rate")
    bx.set_yticks(y)
    bx.set_yticklabels([f"{v[:30]} (n={k})" for v, k in zip(top, n_known)], fontsize=7)
    bx.set_xlim(0, 1)
    bx.set_xlabel("fraction high impact (rows with known label)")
    bx.set_title("High-impact rate by value")
    bx.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, format='pdf')
    plt.close(fig)