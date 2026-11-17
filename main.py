"""
TODO: description

Authors: Fern Hyun and Emma Fauser
Class:   CS260
Date:    11/17/26
"""

import csv
import numpy
import util


def main():
    (train_part, test_part) = read_data("data/ai_inventory_2025_20260612_115712.csv")
    print("n:", train_part.n)
    print("p:", len(train_part.F))
    print("features:", train_part.F.keys())
    print("K:", train_part.K)


################################################################################
# HELPER METHODS
################################################################################

def read_data(filename):
    """
    Read the data into Partition format.
    
    Sort data into a training set (high_impact_status present) 
    and a test set (high_impact_status missing).

    Return a tuple (train Partition, test Partition)
    """
    CLASSES = ['not_high_impact', 'presumed_high_impact_not_high_impact', 'high_impact']

    reader = csv.DictReader(open(filename, 'r'), delimiter=',')
    train_data = [] # list of Examples
    test_data = [] # ditto
    # Initialize F with sets to automatically deal with repeats
    F = {field: set() for field in reader.fieldnames}

    for row in reader:
        # get label and also remove it because it's not a feature
        status = row.pop('high_impact_status')
        if status:
            label = CLASSES.index(status)
            train_data.append(util.Example(row, label))
        else:
            test_data.append(util.Example(row, ''))

        # Record feature values in F
        for feature_name, value in row.items():
            F[feature_name].add(value)

    # Convert sets back to lists
    F = {name: list(values_set) for name, values_set in F.items()}

    train = util.Partition(train_data, F, len(CLASSES))
    test = util.Partition(test_data, F, len(CLASSES))
    return (train, test)


if __name__ == '__main__':
    main()
