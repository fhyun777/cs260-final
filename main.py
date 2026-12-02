"""
Predicting `high_impact_status` in the 2025 Federal AI Use Case Inventory
(Lurie et al., 2026; version 20260612_115712) with a from-scratch Naive Bayes
classifier, visualized with a from-scratch PCA.

Question: Which attributes of an AI use case best predict whether it is
high impact?

Authors: REDACTED
Class:   REDACTED
Date:    12/1/26

Usage: python main.py [path/to/inventory.csv]
"""
import argparse
import bisect
import csv
import sys

import numpy as np

import util
from naive_bayes import NaiveBayes, metrics, mutual_information, value_log_odds
from pca_viz import PCA, one_hot, make_figure

DATA_FILE = "data/ai_inventory_2025_20260612_115712.csv"
FIGURE_FILE = "pca_high_impact.png"

# Free-text columns converted to length quartiles (our main hypothesis)
LENGTH_COLUMNS = ('purpose_and_benefits', 'expected_benefits', 'system_outputs')

# Columns that are never used as features:
#  - effective duplicates of canonical_agency
#  - LEAKY: only filled in when a use case is (presumed) high impact, so they
#    encode the label rather than predict it
EXCLUDE_COLUMNS = {
    'canonical_abbreviation', 'agency', 'source_file',
    'hi_impact_justification', 'rights_safety_impact_type',
}

# The minimum-risk-practice columns (pre-deployment testing, impact assessment,
# independent review, monitoring, training, failsafe, appeal, user feedback) are
# required of high-impact use cases under OMB guidance, so they may also leak the
# label. Set True to drop them and see how much accuracy depends on them.
DROP_PRACTICE_COLUMNS = False
PRACTICE_COLUMNS = {
    'pre_deployment_testing_conducted', 'ai_impact_assessment_completed',
    'independent_review_conducted', 'ongoing_monitoring_established',
    'operator_training_established', 'failsafe_in_place',
    'appeal_process_available', 'user_feedback_steps',
}

MIN_VALUES, MAX_VALUES = 2, 50   # <=1 value: no info; >50 values: free-form


def main():
    args = parse_args()

    (train_part, test_part, missing_part) = read_data(DATA_FILE, args.ratio)
    print(f"train n={train_part.n}  test n={test_part.n}  missing n={missing_part.n}")
    print(f"p (raw columns minus label) = {len(train_part.F)}")

    # ---- feature extraction (all cutoffs/vocab learned from TRAIN only) ----
    quartiles = compute_quartiles(train_part)
    train_b = bin_lengths(train_part, quartiles)
    keep = select_features(train_b)
    print(f"\n{len(keep)} features kept: {keep}")
    train = restrict(train_b, keep, None)
    test = restrict(bin_lengths(test_part, quartiles), keep, train.F)
    missing = restrict(bin_lengths(missing_part, quartiles), keep, train.F)

    # ---- Naive Bayes ----
    nb = NaiveBayes(alpha=1.0).fit(train)
    y_test = [ex.label for ex in test.data]
    pred_test, score_test = nb.predict_all(test)
    m = metrics(y_test, pred_test, score_test)
    print("\n=== Naive Bayes on held-out test set (all features) ===")
    print_metrics(m)

    pred_train, _ = nb.predict_all(train)
    print("train accuracy:", round(metrics([e.label for e in train.data], pred_train)['accuracy'], 3))

    # ---- Which attributes matter? ----
    print("\n=== Mutual information with label (bits, train set) ===")
    mi = sorted(((mutual_information(train, f), f) for f in keep), reverse=True)
    for val, f in mi:
        print(f"  {val:.4f}  {f}")

    print("\n=== Single-feature / feature-group Naive Bayes (test set) ===")
    print(f"  {'feature(s)':45s} {'acc':>6s} {'F1':>6s} {'AUC':>6s}")
    groups = {f: [f] for f in keep}
    groups['[all length columns]'] = [f for f in LENGTH_COLUMNS if f in keep]
    groups['[all but length columns]'] = [f for f in keep if f not in LENGTH_COLUMNS]
    groups['[all features]'] = keep
    results = []
    for name, feats in groups.items():
        if not feats:
            continue
        p, s = nb.predict_all(test, only=feats)
        r = metrics(y_test, p, s)
        results.append((r['auc'], name, r))
    for _, name, r in sorted(results, key=lambda t: -t[0]):
        print(f"  {name:45s} {r['accuracy']:6.3f} {r['f1']:6.3f} {r['auc']:6.3f}")
    print(f"  (majority-class baseline accuracy: {m['majority_baseline']:.3f})")

    for f in LENGTH_COLUMNS + ('use_case_topic_area',):
        if f in keep:
            print(f"\n=== {f}: values most indicative of each class (log-odds high vs not) ===")
            hi, lo = value_log_odds(nb, f, top=5)
            print("  toward HIGH impact:")
            for lo_, v, n in hi:
                print(f"    {lo_:+.2f}  {v!r}  (n={n})")
            print("  toward NOT high impact:")
            for lo_, v, n in lo:
                print(f"    {lo_:+.2f}  {v!r}  (n={n})")

    # ---- Predict the missing set ----
    pred_missing, score_missing = nb.predict_all(missing)
    n_hi = sum(pred_missing)
    print(f"\nMissing set: predicted {n_hi} high impact / "
          f"{len(pred_missing) - n_hi} not high impact")

    # ---- PCA visualization ----
    X_train = one_hot(train, train.F)
    pca = PCA().fit(X_train, 2)
    make_figure(pca,
                pca.transform(X_train), [e.label for e in train.data],
                pca.transform(one_hot(test, train.F)), y_test, pred_test,
                pca.transform(one_hot(missing, train.F)), pred_missing,
                FIGURE_FILE)
    print(f"\nPCA explained variance (PC1, PC2): {pca.explained[0]:.1%}, {pca.explained[1]:.1%}")
    print(f"Saved figure to {FIGURE_FILE}")

def parse_args():
    """Parse command line arguments (train and test csv files)."""
    parser = argparse.ArgumentParser(prog="Emma's and Fern's final project")

    parser.add_argument('-r', '--ratio', type=int, default=10,
                        help='ratio of train to test data'
                             '(e.g. 10 means one in ten lines is in the test partition)')

    return parser.parse_args()


################################################################################
# HELPER METHODS
################################################################################

def read_data(filename, ratio):
    """
    Read the data into Partition format.

    Sort data into a training set, a test set, and a missing set. The missing set
     is data where `high_impact_status` is missing. The other two sets have the
     `high_impact_status` field included. The test set is obtained from taking
     and separating out every 10th row from the training set.

    Return a tuple (train Partition, test Partition, missing Partition)
    """
    CLASSES = {'not_high_impact': 0, 'presumed_high_impact_not_high_impact': 0, 'high_impact': 1}

    train_data = []    # list of Examples
    test_data = []     # ditto
    missing_data = []  # ditto

    with open(filename, 'r', newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh, delimiter=',')
        # Initialize F with sets to automatically deal with repeats
        F = {field: set() for field in reader.fieldnames if field != 'high_impact_status'}

        for index, row in enumerate(reader):
            # get label and also remove it because it's not a feature
            status = (row.pop('high_impact_status') or '').strip()
            if status:
                if status not in CLASSES:
                    raise ValueError(f"Unknown high_impact_status {status!r} in row {index}")
                label = CLASSES[status]
                # takes every nth row and puts it in test instead of train
                if index % ratio != 0:
                    train_data.append(util.Example(row, label))
                else:
                    test_data.append(util.Example(row, label))
            else:
                missing_data.append(util.Example(row, ''))

            # Record feature values in F
            for feature_name, value in row.items():
                F[feature_name].add(value)

    # Convert sets back to lists
    F = {name: list(values_set) for name, values_set in F.items()}

    train = util.Partition(train_data, F, 2)
    test = util.Partition(test_data, F, 2)
    missing = util.Partition(missing_data, F, 2)
    return (train, test, missing)


def compute_quartiles(train: util.Partition):
    """Quartile cutoffs (q1, q2, q3) of text length for each LENGTH_COLUMN,
    computed on the training set only so no test information leaks in."""
    cuts = {}
    for col in LENGTH_COLUMNS:
        lengths = [len((ex.features.get(col) or '').strip()) for ex in train.data]
        cuts[col] = tuple(np.percentile(lengths, [25, 50, 75])) if lengths else (0, 0, 0)
    return cuts


def bin_lengths(partition: util.Partition, quartiles):
    """New Partition where each LENGTH_COLUMN is replaced by its length quartile
    ('Q1' shortest ... 'Q4' longest). Missing text -> 'empty'."""
    new_data = []
    for ex in partition.data:
        feats = dict(ex.features)
        for col in LENGTH_COLUMNS:
            if col not in feats:
                continue
            text = (feats[col] or '').strip()
            if not text:
                feats[col] = 'empty'
            else:
                feats[col] = f"Q{bisect.bisect_right(quartiles[col], len(text)) + 1}"
        new_data.append(util.Example(feats, ex.label))
    return util.Partition(new_data, {}, partition.K)


def select_features(train: util.Partition):
    """Names of the columns to use, judged from the (binned) training data."""
    names = list(train.data[0].features.keys())
    excluded = set(EXCLUDE_COLUMNS)
    if DROP_PRACTICE_COLUMNS:
        excluded |= PRACTICE_COLUMNS
    keep = []
    for name in names:
        if name in excluded:
            continue
        n_values = len({ex.features.get(name, '') for ex in train.data})
        # <= 1 means the feature has no info, > 50 means it's freeform
        if MIN_VALUES <= n_values <= MAX_VALUES:
            keep.append(name)
    return keep


def restrict(partition: util.Partition, keep, F):
    """New Partition with only the `keep` features. If F is None it is built
    from this partition (use for train); otherwise the given F (train's
    vocabulary) is reused so test/missing share train's value lists."""
    data = [util.Example({f: ex.features.get(f, '') for f in keep}, ex.label)
            for ex in partition.data]
    if F is None:
        F = {f: sorted({ex.features[f] for ex in data}) for f in keep}
    return util.Partition(data, F, partition.K)


def print_metrics(m):
    cm = m['cm']
    print(f"  accuracy {m['accuracy']:.3f}  (majority baseline {m['majority_baseline']:.3f})")
    print(f"  precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
          f"F1 {m['f1']:.3f}  AUC {m['auc']:.3f}   [class 1 = high impact]")
    print("  confusion matrix (rows=true, cols=pred):")
    print(f"               pred 0   pred 1")
    print(f"    true 0   {cm[0][0]:7d}  {cm[0][1]:7d}")
    print(f"    true 1   {cm[1][0]:7d}  {cm[1][1]:7d}")


if __name__ == '__main__':
    main()
