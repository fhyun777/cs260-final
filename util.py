"""
Partition class (holds feature information, feature values, and label for a 
dataset). 

Author: Sara Mathieson
Date: 8/26/2021

Adapted from the Lab 5 starter code.
"""


class Example:

    def __init__(self, features, label):
        """Helper class (like a struct) that stores info about each example."""
        # dictionary. key=feature name: value=feature value for this example
        self.features: dict = features
        self.label = label # in {0, 1, 2, ..., K-1}

    def __str__(self) -> str:
        return str((self.features, "impact classification:", self.label))

class Partition:

    def __init__(self, data, F, K):
        """Holds info about a dataset"""
        # list of Examples
        self.data: list[Example] = data
        self.n = len(self.data)

        # dictionary. key=feature name: value=list of possible values
        self.F: dict = F

        # number of classes
        self.K = K
