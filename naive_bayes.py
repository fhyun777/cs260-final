"""
Naive Bayes classifier for categorical features, plus evaluation helpers.

Works on util.Partition / util.Example objects. All features are treated as
categorical (numeric text lengths are binned into quartiles in main.py).
"""

import math
from collections import defaultdict


class NaiveBayes:

    def __init__(self, alpha=1.0):
        """alpha is the Laplace smoothing constant."""
        self.alpha = alpha

    def fit(self, part):
        self.K = part.K
        self.features = list(part.F.keys())
        # vocab size per feature (+1 slot for values never seen in training)
        self.V = {f: len(part.F[f]) + 1 for f in self.features}

        class_counts = [0] * self.K
        # counts[f][k][v] = number of class-k examples with feature f == v
        counts = {f: [defaultdict(int) for _ in range(self.K)] for f in self.features}
        for ex in part.data:
            class_counts[ex.label] += 1
            for f in self.features:
                counts[f][ex.label][ex.features.get(f, '')] += 1

        n = sum(class_counts)
        self.class_counts = class_counts
        self.counts = counts
        self.log_prior = [math.log((c + self.alpha) / (n + self.alpha * self.K))
                          for c in class_counts]
        return self

    def log_likelihood(self, f, k, v):
        return math.log((self.counts[f][k].get(v, 0) + self.alpha) /
                        (self.class_counts[k] + self.alpha * self.V[f]))

    def predict_proba(self, example, only=None):
        """Posterior over classes. `only` restricts to a subset of features."""
        feats = only if only is not None else self.features
        logp = list(self.log_prior)
        for k in range(self.K):
            for f in feats:
                logp[k] += self.log_likelihood(f, k, example.features.get(f, ''))
        m = max(logp)
        exps = [math.exp(l - m) for l in logp]
        z = sum(exps)
        return [e / z for e in exps]

    def predict(self, example, only=None):
        p = self.predict_proba(example, only)
        return max(range(self.K), key=lambda k: p[k])

    def predict_all(self, part, only=None):
        """Returns (labels, P(class 1) for each example)."""
        probs = [self.predict_proba(ex, only) for ex in part.data]
        return [max(range(self.K), key=lambda k: p[k]) for p in probs], [p[1] for p in probs]


################################################################################
# Evaluation
################################################################################

def confusion_matrix(y_true, y_pred, K=2):
    """cm[true][pred]"""
    cm = [[0] * K for _ in range(K)]
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm


def metrics(y_true, y_pred, scores=None):
    """Accuracy, precision/recall/F1 for class 1 (high impact), and AUC."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {'n': n, 'accuracy': (tp + tn) / n if n else 0.0,
           'majority_baseline': max(tn + fp, fn + tp) / n if n else 0.0,
           'precision': prec, 'recall': rec, 'f1': f1, 'cm': cm}
    if scores is not None:
        out['auc'] = auc(y_true, scores)
    return out


def auc(y_true, scores):
    """ROC AUC via the rank-sum (Mann-Whitney U) formulation, ties averaged."""
    pos = [s for s, y in zip(scores, y_true) if y == 1]
    neg = [s for s, y in zip(scores, y_true) if y == 0]
    if not pos or not neg:
        return float('nan')
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum_pos = sum(r for r, y in zip(ranks, y_true) if y == 1)
    return (rank_sum_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def mutual_information(part, feature):
    """I(feature; label) in bits, estimated from a Partition (unsmoothed)."""
    n = part.n
    joint = defaultdict(int)
    pv = defaultdict(int)
    pk = defaultdict(int)
    for ex in part.data:
        v = ex.features.get(feature, '')
        joint[(v, ex.label)] += 1
        pv[v] += 1
        pk[ex.label] += 1
    mi = 0.0
    for (v, k), c in joint.items():
        mi += (c / n) * math.log2((c / n) / ((pv[v] / n) * (pk[k] / n)))
    return mi


def value_log_odds(nb, feature, top=5):
    """
    For one feature, log P(v | high) - log P(v | not high) for each value v
    (smoothed). Returns the values most indicative of each class.
    """
    rows = []
    for v in set(v for k in range(nb.K) for v in nb.counts[feature][k]):
        lo = nb.log_likelihood(feature, 1, v) - nb.log_likelihood(feature, 0, v)
        n = nb.counts[feature][0].get(v, 0) + nb.counts[feature][1].get(v, 0)
        rows.append((lo, v, n))
    rows.sort(reverse=True)
    hi = [r for r in rows if r[0] > 0][:top]
    lo = [r for r in rows if r[0] <= 0][::-1][:top]
    return hi, lo
