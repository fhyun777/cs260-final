# The Lab Notebook

*(In which we log who did what when)*

---

## Emma & Fern 11/18/26 - 1.5 hr

Discussed data filtering and featurization. Decided on these modifications:
- binarize `high_impact_status`
- split out missing `high_impact_status` into its own partition
- have the test data come from every 10th training row, rather than from missing rows; this allows us to do better evaluations later on.

## Fern 11/17/26 - 1 hr

Basic setup: 
- made this github repo
- made the README and this file
- put the data into /data
- grabbed the Partition class from labs into /util.py

Also, in main, read in the data and print diagnostics to make sure things are working right.
