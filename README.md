# draft title: Predicting Impact of Federal AI Use

**by Emma Fauser and Fern Hyun**

---

“Which attributes of an AI use case can best predict whether it is high impact?”

Our hypothesis is that the length of the free text fields, especially of the
purpose_and_benefits column, are the most important. We additionally believe that the
use_case_topic_area enum may be important - for example, we believe that a case used
for Law Enforcement is more likely to be high impact than something for Administrative
Functions.

## The Dataset

We will be using the Federal AI Use Case Inventory for 2025 (version 20260612_115712), from
Lurie et al. (2026), which contains federal agencies’ disclosures of their AI usage.
https://drive.google.com/file/d/1N1C-CZz187c0h9IypM7X3g5d-D0XVgrp/view?usp=sharing
n=3624
p=45

## Algorithms

We plan to use a Naive Bayes algorithm to predict missing members of high_impact_status
based on the surrounding columns, then use PCA for visualization. We will write our own
software to do this, based on the lab implementations of the algorithm.

## Evaluation, Interpretation, Visualization

We will evaluate and visualize our results by using PCA to show clusters in
high_impact_status, specifically we can compare the clusters in the predicted values to the
known values to evaluate the predictive capability of Naive Bayes on the dataset.

## References

Emma Lurie, Emma Fauser, Qing He, Danaé Metaxa, and Sorelle A. Friedler. Triangulating Across U.S. Federal AI Transparency Regimes. In Proceedings of the Ninth AAAI/ACM Conference on AI, Ethics, and Society (AIES), 2026. https://doi.org/10.1609/aies.v9i3.43265

Office of Management and Budget. 2025. Memorandum M-25-21: Accelerating Federal Use of AI through Innovation, Governance, and Public Trust. Memorandum M-25-21, Executive Office of the President, Washington, DC. https://www.whitehouse.gov/wp-content/uploads/2025/02/M-25-21-Accelerating-Federal-Use-of-AI-through-Innovation-Governance-and-Public-Trust.pdf
