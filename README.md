# Predicting Impact of Federal AI Use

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

## Use of Technology

We elected to use Claude Sonnet 5.5 to create the initial skeleton of a significant portion of our code,
then modifying it as we needed. We found that it significantly reduced the amount of time we spent writing code;
where the Naive Bayes and PCA labs took around ~10 hours each, generating the initial skeleton took only about an hour.
Though there were many adjustments we had to make, we ended up keeping the bulk of this code for the final set of code.

We found it was useful to spend more of our time on methodology and analysis than on the "grunt work" of coding itself.
Especially since both of us have very busy schedules during and leading up to finals, the key advantage is simply time.
It was very useful to come in already with the knowledge of what methods and options were available to us, rather than
having an AI tell us how we can do it - it implemented our methods as we requested it to, allowing us to get the exact
analyses we wanted.

The ethical and educational implications of being able to generate such a huge quantity of code so quickly are not lost
on us. We are still towards the start of our undergraduate computer science education, and part of the whole point of
the way we learn content is in order to struggle with it and challenge our abilities - that is how we learn. We don't
feel like we are losing out on a whole ton educationally by using AI in this project, however, in consideration of the
fact that we have already spent considerable time working through our other labs *without* AI assistance. It makes sense
to be deliberate about choosing when and where AI makes sense: Emma still stands by the decision she helped make as a
member of Haverford's AI Working Group (on default AI policies for students), to prohibit AI by defauly except in cases
where the instructor sees fit. This seems an appropriate place where AI can be helpful, as we found.

## References

Lurie, Fauser, He, et al. "Triangulating Across U.S. Federal AI Transparency Regimes." In *Proceedings of the Ninth AAAI/ACM Conference on AI, Ethics, and Society (AIES)*, 2026. https://doi.org/10.1609/aies.v9i3.43265

Office of Management and Budget. "Memorandum M-25-21: Accelerating Federal Use of AI through Innovation, Governance, and Public Trust." 2025. https://www.whitehouse.gov/wp-content/uploads/2025/02/M-25-21-Accelerating-Federal-Use-of-AI-through-Innovation-Governance-and-Public-Trust.pdf
