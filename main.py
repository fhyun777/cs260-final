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
    (train_part, test_part, missing_part) = read_data("data/ai_inventory_2025_20260612_115712.csv")
    print("train partition n:", train_part.n)
    print("test partition n:", test_part.n)
    print("missing partition n:", missing_part.n)
    print("p:", len(train_part.F))
    print("features:", train_part.F.keys())
    print("K:", train_part.K)
    print("first row:", train_part.data[0])
    print("last row:", train_part.data[-1])


################################################################################
# HELPER METHODS
################################################################################

def read_data(filename):
    """
    Read the data into Partition format.
    
    Sort data into a training set, a test set, and a missing set. The missing set
     is data where `high_impact_status` is missing. The other two sets have the
     `high_impact_status` field included. The test set is obtained from taking
     and separating out every 10th row from the training set.

    Return a tuple (train Partition, test Partition, missing Partition)
    """
    CLASSES = {'not_high_impact': 0, 'presumed_high_impact_not_high_impact': 0, 'high_impact': 1}

    reader = csv.DictReader(open(filename, 'r'), delimiter=',')
    train_data = [] # list of Examples
    test_data = [] # ditto
    missing_data = [] # ditto
    # Initialize F with sets to automatically deal with repeats
    F = {field: set() for field in reader.fieldnames}

    for index, row in enumerate(reader):
        # get label and also remove it because it's not a feature
        status = row.pop('high_impact_status')
        if status:
            label = CLASSES[status]
            # takes every 10th row and puts it in test instead of train
            if index % 10 != 0:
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


if __name__ == '__main__':
    main()
