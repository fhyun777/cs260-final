"""
Hand-rolled PCA (via SVD) on one-hot encoded categorical features, plus the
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


class PCA:
    def fit(self, X, n_components=2):
        self.mean = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.components = Vt[:n_components]
        var = S ** 2 / (len(X) - 1)
        self.explained = var[:n_components] / var.sum()
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T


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
        ax.set_xlabel(f"PC1 ({pca.explained[0]:.1%} var)")
    axes[0].set_ylabel(f"PC2 ({pca.explained[1]:.1%} var)")
    fig.suptitle("PCA of one-hot encoded use-case features, colored by high_impact_status")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
